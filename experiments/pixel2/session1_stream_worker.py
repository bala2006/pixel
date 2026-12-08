"""Bounded-workload online text distillation; pilot and long share this worker."""
import argparse,datetime,hashlib,json,os,time,struct,random,shutil,subprocess
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
from huggingface_hub import HfApi
from .model import Pixel2
from .losses import text_loss,nested_loss
from .data import digest
from . import persistent_checkpoint as checkpoint
from .process_watchdog import run_bounded
from .checkpoint_metrics import publish_metrics
from .metric_segments import verify_segment,resume_segment,CATALOG,CSV
from .remote_checkpoint import retrieve
from .checkpoint_transition import validate_transition,migrate_generations,recover_production
from torch.nn import functional as F
NAMES=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']
REVS=['9921cd4d82c0e3986887aa4b376f9446729ef8a3','40cb2ad3b3044d5a41eee083a6103c8b523afa45']
DATA='HuggingFaceFW/fineweb-edu';REV='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
CFG={'batch':16,'seq':128,'chunk':4,'topk':256,'lr':0.0002,'temperature':2,'weights':[.8,.2],'seed':42,'fast_head':True,'checkpoint_seconds':900,'split':'document_sha256 mod 100: train>=15, validation<10, test=10..14; exact document/row dedup','eval_rows':64}
SCHEDULE={'kind':'warmup-stable-decay','horizon_tokens':250_000_000,'warmup_tokens':2_500_000,'decay_start_tokens':225_000_000,'minimum_lr_ratio':0.1,'basis':'persisted global optimizer token count'}
DATASET_SLUG='sekhar826/pixel-2-session1-checkpoints'
def lr_multiplier(tokens):
    warm=SCHEDULE['warmup_tokens'];decay=SCHEDULE['decay_start_tokens'];horizon=SCHEDULE['horizon_tokens'];floor=SCHEDULE['minimum_lr_ratio']
    if tokens<warm:return max(0.001,tokens/max(1,warm))
    if tokens<decay:return 1.0
    progress=min(1.0,max(0.0,(tokens-decay)/max(1,horizon-decay)))
    return floor+(1.0-floor)*(1.0-progress)
def emit(e):
    if dist.get_rank()==0:print(json.dumps(e,allow_nan=False),flush=True)
class Stream:
    def __init__(self,tok,dev=False,state=None,split=None):
        self.tok=tok;self.dev=dev;self.split=split or ('validation' if dev else 'train')
        if self.split not in ('train','validation','test'):raise ValueError('Invalid dataset split')
        self.ds=load_dataset(DATA,'sample-10BT',split='train',streaming=True,revision=REV)
        self.docs=set();self.rows=set();self.pending=[]
        if state:
            self.docs=set(state['docs']);self.rows=set(state['rows']);self.pending=state['pending'];self.ds.load_state_dict(state['ds'])
        self.it=iter(self.ds)
    def state(self):
        return {'docs':sorted(self.docs),'rows':sorted(self.rows),'pending':self.pending,'ds':self.ds.state_dict()}
    def take(self,n):
        rows=[]
        while len(rows)<n:
            if not self.pending:
                doc=next(self.it)['text'];h=hashlib.sha256(doc.encode()).hexdigest()
                bucket=int(h,16)%100
                accepted=(self.split=='train' and bucket>=15) or (self.split=='validation' and bucket<10) or (self.split=='test' and 10<=bucket<15)
                if not accepted or h in self.docs:continue
                self.docs.add(h);ids=self.tok.encode(doc,add_special_tokens=False)+[self.tok.eos_token_id]
                self.pending=[ids[i:i+129] for i in range(0,len(ids)-128,129)]
                continue
            ids=self.pending.pop(0);h=hashlib.sha256(struct.pack('<129I',*ids)).hexdigest()
            if h in self.rows:continue
            self.rows.add(h);rows.append(ids)
        return torch.tensor(rows,dtype=torch.long)
def ident(init,tok,dataset_license):
    vocab=json.dumps(tok.get_vocab(),sort_keys=True,separators=(',',':')).encode()
    return {'config':CFG,'schedule':SCHEDULE,'initial_sha':digest(init),'data':DATA,'data_revision':REV,'dataset_license':dataset_license,'tokenizer_revision':REVS[0],'tokenizer_sha256':hashlib.sha256(vocab).hexdigest(),'teacher_revisions':dict(zip(NAMES,REVS)),'source_revision':os.environ.get('PIXEL_SOURCE_REVISION','unknown'),'runner_sha256':os.environ.get('PIXEL_RUNNER_SHA256','unknown'),'source':{p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'world':2}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--init',required=True);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=0);p.add_argument('--seconds',type=int,default=180);p.add_argument('--resume',action='store_true');p.add_argument('--control',action='store_true');p.add_argument('--long',action='store_true');p.add_argument('--publish-test',action='store_true');p.add_argument('--gate');p.add_argument('--preproduction',action='store_true');p.add_argument('--transition-source');p.add_argument('--reviewed-revision');p.add_argument('--recovery-source')
    a=p.parse_args();wall=time.monotonic()
    if a.long and (a.control or a.steps or not a.gate or not a.resume or not 1<=a.seconds<=27600):raise ValueError('Long mode requires gated resume')
    if not a.long and (not 1<=a.steps<=1000 or not 1<=a.seconds<=300):raise ValueError('Pilot bounds')
    if a.preproduction and (a.long or a.control or a.resume or not a.publish_test):raise ValueError('Preproduction requires fresh publication test')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);d=torch.device('cuda',rank)
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=600 if a.long else 300))
    try:
        assert dist.get_world_size()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
        torch.manual_seed(42);tok=AutoTokenizer.from_pretrained(NAMES[0],revision=REVS[0])
        assert tok.get_vocab()==AutoTokenizer.from_pretrained(NAMES[1],revision=REVS[1]).get_vocab()
        ds_info=HfApi().dataset_info(DATA,revision=REV);card=getattr(ds_info,'cardData',None) or {}
        dataset_license=str(card.get('license','')).lower()
        if dataset_license not in ('odc-by','cc-by-4.0'):raise RuntimeError(f'Unapproved or missing FineWeb-Edu license: {dataset_license!r}')
        identity=ident(a.init,tok,dataset_license);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ckpt_root=out/'generations'
        if a.long:
            gate=json.loads(Path(a.gate).read_text())
            if a.recovery_source:
                if not a.reviewed_revision:raise ValueError('Explicit reviewed source revision required')
                if rank==0:
                    mapping=recover_production(a.recovery_source,ckpt_root,gate,identity,a.reviewed_revision)
                    emit({'stage':'production_recovery_verified','mapping':mapping,'step':mapping[-1]['step']})
                dist.barrier()
                migration=json.loads((ckpt_root/'migration.json').read_text())
                restored,verified=checkpoint.load_latest(ckpt_root)
                if migration['generations'][-1]['old_sha256']!=gate['checkpoint_sha'] or verified['sha256']!=migration['generations'][-1]['new_sha256'] or restored['step']!=gate['step']:raise ValueError('Recovered checkpoint mismatch')
                del restored
            elif a.transition_source:
                if not a.reviewed_revision:raise ValueError('Explicit reviewed source revision required')
                validate_transition(gate,identity,a.reviewed_revision)
                if rank==0:
                    mapping=migrate_generations(a.transition_source,ckpt_root,gate,identity,a.reviewed_revision)
                    emit({'stage':'checkpoint_migration_verified','mapping':mapping,'telemetry_gpu_verified':False})
                dist.barrier()
                migration=json.loads((ckpt_root/'migration.json').read_text())
                _,verified=checkpoint.load_latest(ckpt_root)
                if migration['generations'][-1]['old_sha256']!=gate['checkpoint_sha'] or verified['sha256']!=migration['generations'][-1]['new_sha256']:raise ValueError('Migrated checkpoint mismatch')
                del _
            else:
                if gate.get('status')!='passed' or gate.get('identity')!=identity or any(gate.get(k) is not True for k in ('quality_pass','resume_pass','remote_verified','metrics_verified','incremental_metrics_pass','process_exit_pass')):raise ValueError('Gate mismatch: exact production source and incremental telemetry evidence required')
                _,verified=checkpoint.load_latest(ckpt_root)
                if verified['sha256']!=gate['checkpoint_sha']:raise ValueError('Gate checkpoint mismatch')
                del _
        teachers=[AutoModelForCausalLM.from_pretrained(n,revision=r,torch_dtype=torch.float16).eval().to(d) for n,r in zip(NAMES,REVS)]
        model=Pixel2().to(d);model.fast_head=CFG['fast_head']
        if not a.control:
            init=torch.load(a.init,map_location='cpu',weights_only=True)
            model.load_state_dict(init.get('model',init),strict=True);del init
        opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],fused=True)
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lambda update:lr_multiplier(update*4096))
        scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
        step=0;state=None;parent_checkpoint=None;last_saved_step=-1;last_metrics={};history=[];metric_catalog=[];routes={'flash':[[0]*10 for _ in model.blocks],'pro':[[0]*15 for _ in model.blocks]}
        if a.resume:
            s,entry=checkpoint.load_latest(ckpt_root)
            if s['identity']!=identity:raise ValueError('Resume identity mismatch')
            model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler']);scaler.load_state_dict(s['scaler']);step=s['step'];state=s['dataset_cursor'];state['pending']=s['pending_data']
            rs=s['rank_states'][rank];torch.set_rng_state(rs['cpu']);torch.cuda.set_rng_state(rs['cuda'],d);random.setstate(rs['python']);parent_checkpoint=entry['sha256'];history=s.get('training_history',[]);metric_catalog=s.get('metric_catalog',[]);routes=s.get('route_counts',routes)
            if a.long:
                try: history,metric_catalog=resume_segment(ckpt_root,entry,history,metric_catalog)
                except (OSError,ValueError,KeyError,TypeError) as exc:emit({'stage':'telemetry_resume_warning','error':str(exc),'retained_rows':len(history)})
            recovered=[None]*2;dist.all_gather_object(recovered,entry['sha256'])
            if recovered[0]!=recovered[1]:raise RuntimeError('Rank recovery identity divergence')
            if rank==0:checkpoint.repair_local_manifest(ckpt_root,entry)
            dist.barrier()
            del s
        stream=Stream(tok,state=state)
        dv=Stream(tok,split='validation').take(CFG['eval_rows'])[rank*(CFG['eval_rows']//2):(rank+1)*(CFG['eval_rows']//2)]
        test_rows=Stream(tok,split='test').take(CFG['eval_rows'])[rank*(CFG['eval_rows']//2):(rank+1)*(CFG['eval_rows']//2)]
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
        @torch.no_grad()
        def teacher(x):
            z=None
            for t,w in zip(teachers,CFG['weights']):
                p=(t(input_ids=x,use_cache=False).logits.float()/2).softmax(-1)
                z=p*w if z is None else z.add(p,alpha=w)
            return z
        @torch.no_grad()
        def eval_model(rows):
            model.eval();metrics=torch.zeros(2,6,device=d)
            for row in rows.split(1):
                x=row[:,:128].to(d);y=row[:,1:].to(d);q=teacher(x);arg=q.argmax(-1)
                with torch.autocast('cuda',dtype=torch.float16):outputs=model(x)
                for k,(z,_) in enumerate(outputs):
                    lp=F.log_softmax(z.float()/2,-1);pr=z.argmax(-1)
                    metrics[k]+=torch.stack([(q*(q.clamp_min(1e-20).log()-lp)).sum(),F.cross_entropy(z.float().flatten(0,1),y.flatten(),reduction='sum'),(pr==arg).sum(),(pr==y).sum(),(arg==y).sum(),torch.tensor(y.numel(),device=d)])
            dist.all_reduce(metrics);metrics=metrics.cpu();model.train()
            return {n:dict(zip(['full_kl','ce','agreement','accuracy','teacher_accuracy'],(m[:5]/m[5]).tolist())) for n,m in zip(['flash','pro'],metrics)}
        # Check output-head numerical effect using actual inherited weights and same input.
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            x=dv[:1,:128].to(d);model.fast_head=False;ref=model.one(x,True)[0];model.fast_head=True;fast=model.one(x,True)[0]
            delta=(fast-ref).abs().max();kl=(ref.float().softmax(-1)*(ref.float().log_softmax(-1)-fast.float().log_softmax(-1))).sum(-1).mean()
            stat=torch.stack([delta,kl]);dist.all_reduce(stat,op=dist.ReduceOp.MAX)
            emit({'stage':'head_equivalence','max_abs':float(stat[0]),'kl':float(stat[1])})
            if not torch.isfinite(stat).all() or stat[1]>0.001:raise RuntimeError('FP16 head quality gate')
            del ref,fast
        last_metrics={'validation':eval_model(dv),'test':eval_model(test_rows)}
        emit({'stage':'start','step':step,'control':a.control,'identity':identity,'validation':last_metrics['validation'],'test':last_metrics['test']})
        unverified_publications=0
        def persist(publish=False,final=False):
            nonlocal parent_checkpoint,last_saved_step,metric_catalog,unverified_publications
            cursor=stream.state();pending=cursor.pop('pending')
            sig=hashlib.sha256(json.dumps({'cursor':cursor,'pending':pending},sort_keys=True,default=str).encode()).hexdigest()
            sigs=[None]*2;dist.all_gather_object(sigs,sig)
            if sigs[0]!=sigs[1]:raise RuntimeError('Stream cursor divergence')
            local={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(d),'python':random.getstate()}
            rank_states=[None]*2;dist.all_gather_object(rank_states,local)
            sampling=[{'python':r['python'],'numpy_state':'not_used'} for r in rank_states]
            failure=None
            acknowledged=False
            try:
                if rank==0 and step!=last_saved_step:
                    payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'step':step,'total_tokens':step*4096,'dataset_cursor':cursor,'pending_data':pending,'rank_states':rank_states,'sampling_state':sampling,'identity':identity,'metrics':last_metrics,'parent_checkpoint':parent_checkpoint,'training_history':history,'metric_catalog':metric_catalog,'route_counts':routes}
                    t0=time.monotonic();entry=checkpoint.write_generation(ckpt_root,payload,identity);parent_checkpoint=entry['sha256'];last_saved_step=step
                    emit({'stage':'checkpoint','step':step,'sha256':entry['sha256'],'bytes':entry['bytes'],'serialization_s':time.monotonic()-t0})
                acknowledged=False
                if rank==0 and publish:
                    if len(checkpoint._read_manifest(ckpt_root)['generations'])<2:raise RuntimeError('Need two complete generations before publication')
                    snapshot=checkpoint.make_publication_snapshot(ckpt_root,out/'publish')
                    latest=checkpoint._read_manifest(ckpt_root)['generations'][0]
                    note=f'Pixel 2 Session 1 step {step}'
                    record=None;index=None
                    if a.long:
                        try:
                            record,index=publish_metrics(snapshot,latest,last_metrics,history,routes,metric_catalog)
                            note=record['version_note']
                        except Exception as exc:
                            # Telemetry is auxiliary; the full pending history is already in the checkpoint.
                            emit({'stage':'telemetry_write_warning','step':step,'error':str(exc),'retained_rows':len(history)})
                            record=None;index=None
                            for name in ('metrics.json','evaluation.json','expert_utilization.json',CSV,CATALOG):
                                (snapshot/name).unlink(missing_ok=True)
                    else:
                        publish_metrics(snapshot,latest,last_metrics,history,routes)
                    meta={'title':'Pixel 2 Session 1 Checkpoints','id':DATASET_SLUG,'licenses':[{'name':'other'}],'isPrivate':True}
                    (snapshot/'dataset-metadata.json').write_text(json.dumps(meta,indent=2))
                    cli=shutil.which('kaggle')
                    if not cli:raise RuntimeError('Kaggle CLI unavailable; refusing local-only checkpoint')
                    t0=time.monotonic()
                    run_bounded('checkpoint_upload',[cli,'datasets','version','-p',str(snapshot),'-m',note,'-r','zip'],out,timeout=120,isolated_group=False)
                    emit({'stage':'dataset_publish','step':step,'returncode':0,'duration_s':time.monotonic()-t0})
                    shutil.rmtree(snapshot,ignore_errors=True)
                    # Preproduction launcher independently verifies remote bytes. Production does so before pruning.
                    if a.long:
                        try:
                            remote_root,remote_manifest=retrieve(DATASET_SLUG,out/'remote-verify',latest['sha256'],identity,timeout=240)
                            unverified_publications=0
                        except (RuntimeError,TimeoutError,OSError,ValueError) as exc:
                            unverified_publications+=1
                            emit({'stage':'remote_verification_deferred','step':step,'error':str(exc),'retained_rows':len(history),'consecutive':unverified_publications})
                            if final or unverified_publications>=2:raise
                            remote_root=None
                        if remote_root is not None:
                            if record is not None:
                                try:
                                    verified_catalog=verify_segment(remote_root,record,index)
                                    tmp=ckpt_root/(CSV+'.tmp');shutil.copyfile(remote_root/CSV,tmp);os.replace(tmp,ckpt_root/CSV)
                                    checkpoint._atomic_json(ckpt_root/CATALOG,index)
                                    metric_catalog=verified_catalog;acknowledged=True
                                    emit({'stage':'metric_segment_verified','step':step,'first_step':record['first_step'],'rows':record['rows'],'csv_sha256':record['csv_sha256']})
                                except Exception as exc:
                                    emit({'stage':'telemetry_verify_warning','step':step,'error':str(exc),'retained_rows':len(history)})
                            shutil.rmtree(out/'remote-verify',ignore_errors=True)
                            checkpoint.prune_local_generations(ckpt_root,keep=2)
                            if acknowledged:history.clear()
                            emit({'stage':'remote_verified','step':step,'sha256':latest['sha256'],'metric_buffer_rows':len(history),'telemetry_acknowledged':acknowledged})
            except Exception as exc:
                failure=f'{type(exc).__name__}: {exc}'
                emit({'stage':'checkpoint_failure','step':step,'error':failure})
            failures=[None]*2;dist.all_gather_object(failures,failure)
            if any(failures):raise RuntimeError(f'Checkpoint failure across ranks: {failures}')
            dist.barrier()
            if a.long and publish:
                # All ranks release only after rank zero completed durable verification.
                ack=[(acknowledged,metric_catalog) if rank==0 else None];dist.broadcast_object_list(ack,src=0)
                if ack[0][0]:metric_catalog=ack[0][1];history.clear()
        begin=step;ts=time.monotonic();next_checkpoint=wall+CFG['checkpoint_seconds'];teacher_time=0.;student_time=0.;torch.cuda.reset_peak_memory_stats(d)
        while True:
            stop=torch.tensor(int((a.steps and step-begin>=a.steps) or time.monotonic()-wall>=a.seconds-(480 if a.long else 20)),device=d);dist.all_reduce(stop,op=dist.ReduceOp.MAX)
            if stop.item():break
            tt=time.monotonic();rows=stream.take(32)[rank*16:(rank+1)*16];x=rows[:,:128].to(d);y=rows[:,1:].to(d);ps=[];ix=[];tails=[]
            with torch.no_grad():
                for chunk in x.split(CFG['chunk']):
                    q=teacher(chunk);v,i=q.topk(CFG['topk'],dim=-1);ps.append(v);ix.append(i);tails.append((1-v.sum(-1)).clamp_min(0));del q
                p=torch.cat(ps);i=torch.cat(ix);tail=torch.cat(tails)
            torch.cuda.synchronize();teacher_time+=time.monotonic()-tt;tt=time.monotonic()
            opt.zero_grad(set_to_none=True)
            for block in model.blocks: block.record_routes=True
            with torch.autocast('cuda',dtype=torch.float16):loss=nested_loss(ddp(x),lambda z:text_loss(z,y,p,i,tail))
            for block in model.blocks: block.record_routes=False
            bad=(~torch.isfinite(loss)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise FloatingPointError('Nonfinite gradient')
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()<old:raise RuntimeError('Skipped update')
            scheduler.step()
            torch.cuda.synchronize();student_time+=time.monotonic()-tt;step+=1
            mem=torch.tensor([torch.cuda.max_memory_allocated(d)/2**30,torch.cuda.max_memory_reserved(d)/2**30],device=d);dist.all_reduce(mem,op=dist.ReduceOp.MAX)
            if mem[0]>13 or mem[1]>14.3:raise MemoryError('Memory guard')
            loss_mean=loss.detach().float().clone();dist.all_reduce(loss_mean);loss_value=float(loss_mean)/2;grad_value=float(norm)
            route_tensor=torch.tensor([v for mode in ('flash','pro') for block in model.blocks for v in block.route_counts[mode]],device=d,dtype=torch.long);dist.all_reduce(route_tensor)
            flat=route_tensor.tolist();offset=0
            for mode in ('flash','pro'):
                for counts in routes[mode]:
                    for j in range(len(counts)): counts[j]+=flat[offset];offset+=1
            row={'step':step,'total_tokens':step*4096,'loss':loss_value,'grad_norm':grad_value,'lr':opt.param_groups[0]['lr'],'allocated_gib':float(mem[0]),'reserved_gib':float(mem[1]),'tokens_per_second':(step-begin)*4096/(time.monotonic()-ts),'elapsed_s':time.monotonic()-wall}
            history.append(row)
            if not a.long or step%25==0:emit({'stage':'update',**row,'grad':grad_value})
            del loss,x,y,p,i,tail,ps,ix,tails
            last_metrics=dict(row)
            if a.publish_test and step==begin+2: persist(publish=False)
            if a.long:
                due=torch.tensor(int(time.monotonic()>=next_checkpoint),device=d);dist.all_reduce(due,op=dist.ReduceOp.MAX)
                if due.item():
                    last_metrics={**row,'validation':eval_model(dv),'test':eval_model(test_rows)};emit({'stage':'dev','step':step,'metrics':last_metrics['validation']});persist(publish=True)
                    # Fixed wall-clock cadence rather than resetting to the end of the upload.
                    while next_checkpoint<=time.monotonic():next_checkpoint+=CFG['checkpoint_seconds']
        if step==begin:raise RuntimeError('No optimizer progress')
        metrics={'validation':eval_model(dv),'test':eval_model(test_rows)};last_metrics={**row,**metrics}
        if not a.control and (not a.long or history or unverified_publications):persist(publish=(a.long or a.publish_test),final=True)
        latest=checkpoint._read_manifest(ckpt_root)['generations'][0] if not a.control else None
        emit({'stage':'complete','start_step':begin,'step':step,'identity':identity,'heldout':metrics,'checkpoint_sha':None if latest is None else latest['sha256'],'teacher_data_seconds':teacher_time,'student_seconds':student_time,'wall_seconds':time.monotonic()-wall,'tokens':(step-begin)*4096,'peak_alloc_gib':float(mem[0]),'peak_reserved_gib':float(mem[1])})
    finally:
        print(json.dumps({'stage':'shutdown_start','rank':rank}),flush=True)
        dist.destroy_process_group()
        print(json.dumps({'stage':'shutdown_complete','rank':rank}),flush=True)
if __name__=='__main__':main()
