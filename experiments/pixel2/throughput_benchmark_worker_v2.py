"""Throughput experiment only. Exact full-vocabulary supervised-position CE, no production promotion."""
import os,sys,time,json,hashlib,random,math,datetime,gc,traceback,subprocess,urllib.request,copy
from pathlib import Path
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
ROOT=Path('/kaggle/working/pixel2-throughput-v2');ROOT.mkdir(exist_ok=True)
PARENT='2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952'
REV='52e51624dfa26ac2299ef0ee47550770c2f5fca7'
DEADLINE=float(os.environ['PIXEL_SMOKE_DEADLINE'])
DOMAINS=['fineweb','story','qa','math','science','code','reasoning']
torch.set_num_threads(1)
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def bounded(cmd,seconds):
    timeout=min(seconds,int(DEADLINE-time.monotonic()-180))
    if timeout<3:raise TimeoutError('insufficient preparation time')
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
    if result.returncode:
        raise RuntimeError('Kaggle CLI failed: '+cmd[1]+' '+cmd[2]+' rc='+str(result.returncode))
def locate(name,extra=None):
    paths=list(Path('/kaggle/input').rglob(name))
    if extra is not None:paths+=list(extra.rglob(name))
    paths=sorted(set(paths))
    if len(paths)>1:
        # Identical copies are safe, conflicting inputs are not.
        assert len({digest(x) for x in paths})==1,('conflicting inputs',name)
    return paths[0] if paths else None
def rowhash(r):
    import struct
    return hashlib.sha256(struct.pack('<'+str(len(r['ids']))+'I',*r['ids'])).hexdigest()
def prepare():
    for name in ['model.py','losses.py']:
        with urllib.request.urlopen('https://raw.githubusercontent.com/bala2006/pixel/'+REV+'/src/pixel2/'+name,timeout=20) as r:(ROOT/name).write_bytes(r.read())
    assert digest(ROOT/'model.py')=='a830764879fd51d28c59e1fa44469c6261637e690dfa82db35c0664634dd0eb3'
    name='checkpoint-step-000000011886-2b25421bccdf.pt'
    parent=locate(name)
    if parent is None or digest(parent)!=PARENT:
        remote=ROOT/'parent';remote.mkdir(exist_ok=True)
        slug='sekhar826/pixel-2-session1-ce-checkpoints/3'
        for filename in ('manifest.json',name,name+'.sha256'):
            bounded(['kaggle','datasets','download','-d',slug,'-f',filename,'-p',str(remote),'--unzip','-o'],110)
        manifest=json.loads((remote/'manifest.json').read_text())
        entry=next(x for x in manifest['generations'] if x['file']==name)
        assert entry['step']==11886 and entry['sha256']==PARENT
        parent=remote/name
        assert (remote/(name+'.sha256')).read_text().strip()==PARENT
        emit('checkpoint_fallback_downloaded',dataset=slug,bytes=parent.stat().st_size)
    assert digest(parent)==PARENT and parent.stat().st_size==1971392075
    emit('parent_verified',step=11886,sha256=PARENT,bytes=parent.stat().st_size)
    data=locate('prepared.json');mf=locate('data-manifest.json')
    if data is None or mf is None:
        output=ROOT/'balanced-output';output.mkdir(exist_ok=True)
        for filename in ('prepared.json','data-manifest.json'):
            bounded(['kaggle','kernels','output','sekhar826/pixel-2-balanced-ddp-smoke-v2','-p',str(output),'--file-pattern',r'.*'+filename.replace('.','\.')+r'$'],55)
        data=locate('prepared.json',output);mf=locate('data-manifest.json',output)
        emit('prepared_fallback_downloaded',notebook='sekhar826/pixel-2-balanced-ddp-smoke-v2')
    assert data is not None and mf is not None,'prepared data or manifest missing'
    spec=json.loads(data.read_text());manifest=json.loads(mf.read_text())
    assert all(len(spec['train'][k])>=512 for k in DOMAINS)
    assert len(spec['held'])==272
    assert sum(spec['required'].values())==3200
    expected={'story':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','math':'e92b25a616738fe95dc186b64dfb19f9c8525594','code':'3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4','science':'214d71ee91966ed493468c6a2d4fa3dbc8d63d8b','reasoning':'a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f','fineweb':'87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'}
    for kind,rev in expected.items():assert manifest[kind]['revision']==rev,(kind,manifest[kind])
    seen=set();held={rowhash(r) for r in spec['held']}
    for k in DOMAINS:
        rows=spec['train'][k];hashes=[rowhash(r) for r in rows]
        assert len(hashes)==len(set(hashes)) and not set(hashes)&seen and not set(hashes)&held,k
        seen.update(hashes)
        selected=manifest[k]['selected_train_hashes']
        assert len(selected)==spec['required'][k] and hashes[:len(selected)]==selected,k
        assert all(r['kind']==k and 0<=r['start']<len(r['ids'])-1<=128 and min(r['ids'])>=0 and max(r['ids'])<65536 for r in rows),k
    emit('data_verified',data_sha256=digest(data),manifest_sha256=digest(mf),selected_rows=sum(spec['required'].values()),held=len(spec['held']),scope='manifest row hashes, source revisions and schema; not an independent whole-file expected SHA')
    (ROOT/'inputs.json').write_text(json.dumps(dict(parent=str(parent),data=str(data),data_sha256=digest(data),manifest_sha256=digest(mf),parent_sha256=PARENT)))
    emit('prepare_complete',data_sha256=digest(data),parent_sha256=PARENT,torch=torch.__version__,cuda=torch.version.cuda)
sys.path.insert(0,str(ROOT))
def worker():
    from model import Pixel2
    from losses import nested_loss
    rank=int(os.environ['LOCAL_RANK']);d=torch.device('cuda',rank);torch.cuda.set_device(d)
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))
    assert dist.get_world_size()==2
    def log(stage,**kw):
        if rank==0:emit(stage,**kw)
    inputs=json.loads((ROOT/'inputs.json').read_text())
    spec=json.loads(Path(inputs['data']).read_text());train=spec['train']
    original=torch.load(inputs['parent'],map_location='cpu',weights_only=False)
    assert original['step']==11886
    class BenchModel(Pixel2):
        def loss_one(self,ids,index,target,weight,pro):
            x=self.up(self.emb(ids));aux=0.
            for b in self.blocks:
                x,p=b(x,pro);aux=aux+len(p)*p.square().sum()-1.
            h=self.norm(x).flatten(0,1).index_select(0,index)
            z=F.linear(F.linear(h,self.up.weight.T),self.emb.weight).float()
            ce=(F.cross_entropy(z,target,reduction='none')*weight).sum()
            return ce,aux/len(self.blocks)
        def forward(self,ids,index=None,target=None,weight=None):
            if index is None:return super().forward(ids)
            f,af=self.loss_one(ids,index,target,weight,False)
            p,ap=self.loss_one(ids,index,target,weight,True)
            return .45*f+.55*p+.01*(af+ap)
    model=BenchModel().to(d);model.fast_head=True
    ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
    def gather(v):
        out=[None,None];dist.all_gather_object(out,v);return out
    def reset():
        model.load_state_dict(original['model'],strict=True)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True);opt.load_state_dict(copy.deepcopy(original['optimizer']))
        scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000);scaler.load_state_dict(original['scaler'])
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return opt,scaler
    def make_batch(batch,i,pos):
        for rr in (0,1):
            rows=[]
            base,extra=divmod(batch,7)
            for j,k in enumerate(DOMAINS):
                n=base+int(j in [(i*extra*2+rr*extra+t)%7 for t in range(extra)])
                pool=train[k];start=pos[k]
                rows.extend(pool[(start+t)%len(pool)] for t in range(n));pos[k]+=n
            if rr==rank:chosen=rows
        random.Random(731827+2*i+rank).shuffle(chosen)
        # Pad value from tokenizer is not assumed; recover from the same pinned tokenizer.
        x=torch.full((batch,128),pad,dtype=torch.long);y=x.clone();m=torch.zeros_like(x,dtype=torch.bool)
        for j,r in enumerate(chosen):
            t=torch.tensor(r['ids']);n=len(t)-1
            x[j,:n]=t[:-1];y[j,:n]=t[1:];m[j,r['start']:n]=True
        groups=[torch.tensor([j for j,r in enumerate(chosen) if r['kind']==k],dtype=torch.long) for k in DOMAINS]
        weights=torch.zeros_like(x,dtype=torch.float32)
        for g in groups:
            count=int(m[g].sum());assert count>0
            weights[g]=m[g].float()/(7*count)
        index=m.flatten().nonzero().flatten();target=y.flatten()[index];w=weights.flatten()[index]
        n=int(index.numel())
        return dict(x=x.to(d),y=y.to(d),m=m.to(d),groups=[g.to(d) for g in groups],index=index.to(d),target=target.to(d),weight=w.to(d),n=n)
    from transformers import AutoTokenizer
    pad=AutoTokenizer.from_pretrained('LiquidAI/LFM2.5-350M',revision='9921cd4d82c0e3986887aa4b376f9446729ef8a3').pad_token_id
    def loss(b,mode):
        with torch.autocast('cuda',dtype=torch.float16):
            if mode=='masked':
                return ddp(b['x'],b['index'],b['target'],b['weight'])
            def objective(z):
                if mode=='weighted':
                    zz=z.flatten(0,1).index_select(0,b['index'])
                    return (F.cross_entropy(zz,b['target'],reduction='none')*b['weight']).sum()
                return sum(F.cross_entropy(z.index_select(0,g)[b['m'].index_select(0,g)].float(),b['y'].index_select(0,g)[b['m'].index_select(0,g)]) for g in b['groups'])/7
            return nested_loss(ddp(b['x']),objective)
    log('environment',torch=torch.__version__,cuda=torch.version.cuda,gpus=[torch.cuda.get_device_name(i) for i in range(2)],capability=torch.cuda.get_device_capability(d),ddp=True)
    # Compare objective and complete gradient vector on identical inputs, same parent.
    b=make_batch(16,0,{k:0 for k in DOMAINS});opt,scaler=reset()
    ref_loss=loss(b,'baseline');scaler.scale(ref_loss).backward()
    ref_value=float(ref_loss.detach());del ref_loss
    ref_grads={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
    opt.zero_grad(set_to_none=True)
    for mode in ['weighted','masked']:
        value=loss(b,mode);scaler.scale(value).backward()
        a2=b2=dot=diff=0.;missing=[];present={n for n,p in model.named_parameters() if p.grad is not None}
        missing=list(set(ref_grads)^present)
        for n,p in model.named_parameters():
            if n not in ref_grads or p.grad is None:continue
            a=ref_grads[n].float();bb=p.grad.detach().cpu().float()
            a2+=float(a.square().sum());b2+=float(bb.square().sum());dot+=float((a*bb).sum());diff+=float((a-bb).square().sum())
        rel=math.sqrt(diff/max(a2,1e-20));cos=dot/max(math.sqrt(a2*b2),1e-20)
        check=dict(mode=mode,baseline_loss=ref_value,candidate_loss=float(value.detach()),absolute_loss_delta=abs(float(value.detach())-ref_value),gradient_relative_l2=rel,gradient_cosine=cos,missing=missing)
        checks=gather(check);log('gradient_parity',ranks=checks)
        assert all(not c['missing'] and c['absolute_loss_delta']<.005 and c['gradient_relative_l2']<.03 and c['gradient_cosine']>.999 for c in checks),checks
        opt.zero_grad(set_to_none=True);del value
    del ref_grads,b,opt,scaler;gc.collect()
    # All timed cases reset the identical parent. Short synthetic replay of exact prepared data.
    # No checkpoint promotion and no inference about long-term convergence.
    results=[]
    for mode,batch in [('baseline',16),('weighted',16),('masked',16),('masked',24),('masked',32),('masked',40),('masked',48)]:
        if time.monotonic()>DEADLINE-65:log('sweep_truncated',reason='deadline');break
        if batch>16 and results[-1]['max_reserved_gib']*batch/results[-1]['batch_per_rank']>13.5:
            log('sweep_truncated',reason='conservative projected peak exceeds 13.5 GiB',next_batch=batch);break
        opt,scaler=reset();pos={k:0 for k in DOMAINS};torch.cuda.reset_peak_memory_stats(d)
        warm=3;measure=10;count=0;times=[];retries=0
        def step(b):
            nonlocal retries
            for attempt in range(4):
                opt.zero_grad(set_to_none=True);v=loss(b,mode)
                bad=(~torch.isfinite(v)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
                if bad.item():raise FloatingPointError('nonfinite forward')
                scaler.scale(v).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
                if bad.item():
                    opt.zero_grad(set_to_none=True);scaler.update(new_scale=max(1.,scaler.get_scale()/2));retries+=1;continue
                scaler.step(opt);scaler.update();return float(v.detach())
            raise FloatingPointError('retry limit')
        log('case_start',mode=mode,batch_per_rank=batch,warmup=warm,measured_updates=measure)
        for i in range(warm):step(make_batch(batch,i,pos))
        torch.cuda.synchronize(d);dist.barrier();start=time.monotonic()
        for i in range(warm,warm+measure):
            t=time.monotonic();b=make_batch(batch,i,pos);last_loss=step(b);count+=b['n'];times.append(time.monotonic()-t)
        torch.cuda.synchronize(d);dist.barrier();elapsed=time.monotonic()-start
        stats=gather(dict(rank=rank,tokens=count,seconds=elapsed,peak_allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved(d)/2**30,retries=retries,step_seconds=times))
        t=max(s['seconds'] for s in stats);total=sum(s['tokens'] for s in stats)
        report=dict(mode=mode,batch_per_rank=batch,global_batch=batch*2,updates=measure,supervised_tokens=total,padded_tokens=batch*2*128*measure,seconds=t,supervised_tps=total/t,padded_tps=batch*2*128*measure/t,max_reserved_gib=max(s['peak_reserved_gib'] for s in stats),last_loss=last_loss,ranks=stats)
        results.append(report);log('case_complete',**report)
        if rank==0:(ROOT/'results.json').write_text(json.dumps(results,indent=2))
        del opt,scaler,b;gc.collect()
    assert results and results[0]['mode']=='baseline'
    log('complete',cases=len(results),best=max(results,key=lambda x:x['supervised_tps']),production_authorized=False)
    dist.barrier();dist.destroy_process_group();emit('rank_clean_exit',rank=rank)
if __name__=='__main__':
    try:
        if sys.argv[1]=='--prepare':prepare()
        elif sys.argv[1]=='--ddp':worker()
        else:raise ValueError('mode')
    except BaseException as e:
        emit('fatal',error=repr(e),trace=traceback.format_exc());sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
