"""Bounded-workload online text distillation; pilot and long share this worker."""
import argparse,datetime,hashlib,json,os,time,struct,shutil
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
from .model import Pixel2
from .losses import text_loss,nested_loss
from .data import digest
from . import checkpoint
from torch.nn import functional as F
NAMES=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']
REVS=['9921cd4d82c0e3986887aa4b376f9446729ef8a3','40cb2ad3b3044d5a41eee083a6103c8b523afa45']
DATA='HuggingFaceFW/fineweb-edu';REV='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
CFG={'batch':16,'seq':128,'chunk':4,'topk':128,'lr':0.0002,'temperature':2,'weights':[.8,.2],'seed':42,'fast_head':True,'checkpoint_seconds':900,'split':'sha256(document) mod 10; exact dedup within split'}
def emit(e):
    if dist.get_rank()==0:print(json.dumps(e,allow_nan=False),flush=True)
class Stream:
    def __init__(self,tok,dev=False,state=None):
        self.tok=tok;self.dev=dev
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
                if (int(h,16)%10==0)!=self.dev or h in self.docs:continue
                self.docs.add(h);ids=self.tok.encode(doc,add_special_tokens=False)+[self.tok.eos_token_id]
                self.pending=[ids[i:i+129] for i in range(0,len(ids)-128,129)]
                continue
            ids=self.pending.pop(0);h=hashlib.sha256(struct.pack('<129I',*ids)).hexdigest()
            if h in self.rows:continue
            self.rows.add(h);rows.append(ids)
        return torch.tensor(rows,dtype=torch.long)
def ident(init):
    return {'config':CFG,'initial_sha':digest(init),'data':DATA,'data_revision':REV,'teacher_revisions':dict(zip(NAMES,REVS)),'source':{p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'world':2}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--init',required=True);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=0);p.add_argument('--seconds',type=int,default=180);p.add_argument('--resume',action='store_true');p.add_argument('--control',action='store_true');p.add_argument('--long',action='store_true');p.add_argument('--gate')
    a=p.parse_args();wall=time.monotonic()
    if a.long and (a.control or a.steps or not a.gate or not a.resume or not 1<=a.seconds<=27600):raise ValueError('Long mode requires gated resume')
    if not a.long and (not 1<=a.steps<=100 or not 1<=a.seconds<=600):raise ValueError('Pilot bounds')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);d=torch.device('cuda',rank)
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=120))
    try:
        assert dist.get_world_size()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
        identity=ident(a.init);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        if a.long:
            gate=json.loads(Path(a.gate).read_text())
            if gate.get('status')!='passed' or gate.get('identity')!=identity or not gate.get('quality_pass') or not gate.get('resume_pass'):raise ValueError('Gate mismatch')
            if digest(out/'latest.pt')!=gate['checkpoint_sha']:raise ValueError('Gate checkpoint mismatch')
        torch.manual_seed(42);tok=AutoTokenizer.from_pretrained(NAMES[0],revision=REVS[0])
        assert tok.get_vocab()==AutoTokenizer.from_pretrained(NAMES[1],revision=REVS[1]).get_vocab()
        teachers=[AutoModelForCausalLM.from_pretrained(n,revision=r,torch_dtype=torch.float16).eval().to(d) for n,r in zip(NAMES,REVS)]
        model=Pixel2().to(d);model.fast_head=CFG['fast_head']
        if not a.control:
            init=torch.load(a.init,map_location='cpu',weights_only=True)
            model.load_state_dict(init.get('model',init),strict=True);del init
        opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],fused=True)
        scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
        step=0;state=None
        if a.resume:
            s=checkpoint.load(out/'latest.pt')
            if s['identity']!=identity:raise ValueError('Resume identity mismatch')
            model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);scaler.load_state_dict(s['scaler']);step=s['step'];state=s['stream'];torch.set_rng_state(s['rng'][rank][0]);torch.cuda.set_rng_state(s['rng'][rank][1],d);del s
        stream=Stream(tok,state=state)
        dv=Stream(tok,dev=True).take(16)[rank*8:(rank+1)*8]
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
        @torch.no_grad()
        def teacher(x):
            z=None
            for t,w in zip(teachers,CFG['weights']):
                p=(t(input_ids=x,use_cache=False).logits.float()/2).softmax(-1)
                z=p*w if z is None else z.add(p,alpha=w)
            return z
        @torch.no_grad()
        def eval_model():
            model.eval();metrics=torch.zeros(2,6,device=d)
            for row in dv.split(1):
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
        emit({'stage':'start','step':step,'control':a.control,'identity':identity,'dev':eval_model()})
        def persist():
            rng=[None]*2;dist.all_gather_object(rng,(torch.get_rng_state(),torch.cuda.get_rng_state(d)))
            # Verify both ranks share stream cursor and next batch identity.
            cursor=stream.state();sig=hashlib.sha256(json.dumps(cursor,sort_keys=True,default=str).encode()).hexdigest()
            sigs=[None]*2;dist.all_gather_object(sigs,sig)
            if sigs[0]!=sigs[1]:raise RuntimeError('Stream cursor divergence')
            if rank==0:
                sha=checkpoint.save(out/'latest.pt',{'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'identity':identity,'stream':cursor,'rng':rng})
                emit({'stage':'checkpoint','step':step,'sha256':sha,'bytes':(out/'latest.pt').stat().st_size})
            dist.barrier()
        begin=step;ts=time.monotonic();last=ts;teacher_time=0.;student_time=0.;torch.cuda.reset_peak_memory_stats(d)
        while True:
            stop=torch.tensor(int((a.steps and step-begin>=a.steps) or time.monotonic()-wall>=a.seconds-20),device=d);dist.all_reduce(stop,op=dist.ReduceOp.MAX)
            if stop.item():break
            tt=time.monotonic();rows=stream.take(32)[rank*16:(rank+1)*16];x=rows[:,:128].to(d);y=rows[:,1:].to(d);ps=[];ix=[];tails=[]
            with torch.no_grad():
                for chunk in x.split(CFG['chunk']):
                    q=teacher(chunk);v,i=q.topk(CFG['topk'],dim=-1);ps.append(v);ix.append(i);tails.append((1-v.sum(-1)).clamp_min(0));del q
                p=torch.cat(ps);i=torch.cat(ix);tail=torch.cat(tails)
            torch.cuda.synchronize();teacher_time+=time.monotonic()-tt;tt=time.monotonic()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=nested_loss(ddp(x),lambda z:text_loss(z,y,p,i,tail))
            bad=(~torch.isfinite(loss)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise FloatingPointError('Nonfinite gradient')
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()<old:raise RuntimeError('Skipped update')
            torch.cuda.synchronize();student_time+=time.monotonic()-tt;step+=1
            mem=torch.tensor([torch.cuda.max_memory_allocated(d)/2**30,torch.cuda.max_memory_reserved(d)/2**30],device=d);dist.all_reduce(mem,op=dist.ReduceOp.MAX)
            if mem[0]>13 or mem[1]>14.3:raise MemoryError('Memory guard')
            emit({'stage':'update','step':step,'loss':float(loss.detach()),'grad':float(norm),'allocated_gib':float(mem[0]),'reserved_gib':float(mem[1]),'tokens_per_second':(step-begin)*4096/(time.monotonic()-ts)})
            del loss,x,y,p,i,tail,ps,ix,tails
            if a.long and time.monotonic()-last>=900:
                emit({'stage':'dev','step':step,'metrics':eval_model()});persist();last=time.monotonic()
        if step==begin:raise RuntimeError('No optimizer progress')
        metrics=eval_model()
        if not a.control:persist()
        emit({'stage':'complete','start_step':begin,'step':step,'identity':identity,'dev':metrics,'teacher_data_seconds':teacher_time,'student_seconds':student_time,'wall_seconds':time.monotonic()-wall,'tokens':(step-begin)*4096,'peak_alloc_gib':float(mem[0]),'peak_reserved_gib':float(mem[1])})
    finally:dist.destroy_process_group()
if __name__=='__main__':main()
