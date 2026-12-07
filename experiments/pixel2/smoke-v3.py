import os, time, json, traceback, subprocess, sys, pathlib
from pathlib import Path
ROOT=Path('/kaggle/working')
ROOT.mkdir(exist_ok=True)
START=time.monotonic()
REPORT=ROOT/'pilot-report.json'
report={'version':3,'status':'starting','stages':{},'scope':'text-only reduced-depth prototype; not final Pixel or a quality benchmark'}
def update(stage, **kw):
    report['stages'][stage]=kw
    report['elapsed_seconds']=round(time.monotonic()-START,2)
    REPORT.write_text(json.dumps(report,indent=2))
    print(json.dumps({'stage':stage,**kw}),flush=True)
try:
    import torch
    update('hardware',torch=torch.__version__,cuda=torch.version.cuda,gpus=[{'name':torch.cuda.get_device_name(i),'vram_bytes':torch.cuda.get_device_properties(i).total_memory,'capability':list(torch.cuda.get_device_capability(i))} for i in range(torch.cuda.device_count())])
    assert torch.cuda.device_count()==2, 'Expected 2 CUDA devices'
    assert all('T4' in torch.cuda.get_device_name(i) for i in range(2)), 'Expected dual T4 allocation'
    # Preflight the exact operation that broke V2 before loading teachers.
    flags = torch.tensor([0, 1], device='cuda:0', dtype=torch.int32)
    assert flags.amax().item() == 1
    update('overflow_scan_preflight', status='passed')
    assert all(torch.cuda.get_device_capability(i)>=(7,5) for i in range(2))
    from importlib.metadata import version
    from packaging.version import Version
    if Version(version('transformers'))<Version('4.55.0'):
        subprocess.run([sys.executable,'-m','pip','-q','install','transformers>=4.55,<6','accelerate','safetensors'],check=True,timeout=100)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch.nn.functional as F
    import gc
    torch.manual_seed(42)
    models=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']
    tok=AutoTokenizer.from_pretrained(models[0])
    tok2=AutoTokenizer.from_pretrained(models[1])
    assert tok.get_vocab()==tok2.get_vocab(), 'Teacher tokenizers do not match'
    examples=[
      'Android applications use intents to request actions from other applications. An explicit intent names a component, while an implicit intent describes an operation.',
      'When using an accessibility service, inspect the current screen, select an enabled element, perform the action, and verify that the next observation matches the expected result.',
      'A tool call requires a valid function name and arguments matching its schema. If execution fails, examine the returned error and choose a different supported action.',
      'The area of a rectangle equals its width multiplied by its height. For a width of seven and a height of nine, the area is sixty-three square units.',
      'Kotlin coroutines support structured concurrency. A parent scope tracks child jobs and propagates cancellation. Suspending functions do not necessarily block a thread.',
      'A calendar reminder should preserve the exact time zone and date. Ask for missing information when ambiguity changes the requested outcome.',
      'The user asked to find a downloaded PDF. Search the downloads directory, inspect file names and timestamps, and confirm the selected file before opening it.',
      'A conversation is useful when the assistant follows the user instruction, states uncertainty clearly, and does not claim that an action succeeded without evidence.',
      'When Bluetooth is disabled, open the appropriate settings page, observe the toggle, and request any necessary permission before changing the setting.',
      'In a mixture of experts, a router selects a small number of experts for each token. Shared experts may represent common patterns. Sparse computation requires efficient dispatch.',
      'A binary search repeatedly divides a sorted array into two portions. Its time complexity is logarithmic because each iteration eliminates approximately half of the remaining candidates.',
      'Photographs and screenshots can contain small text. An agent should use the visual observation to locate a button, but verify its current position before tapping.'
    ]
    seq=128
    ids=tok.encode(('\n'.join(examples)+'\n')*8,add_special_tokens=False)
    n=min(12,(len(ids)-1)//seq)
    assert n>=4
    x=torch.tensor(ids[:n*seq],dtype=torch.long).reshape(n,seq)
    y=torch.tensor(ids[1:n*seq+1],dtype=torch.long).reshape(n,seq)
    mix=None
    vocab=None
    for name,w in zip(models,[0.8,0.2]):
        t=time.monotonic()
        teacher=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16).eval().to('cuda:0')
        with torch.inference_mode():
            ps=[]
            for inp in x.split(2):
                z=teacher(input_ids=inp.to('cuda:0'),use_cache=False).logits
                assert torch.isfinite(z).all().item(), 'Non-finite teacher logits'
                ps.append((z.float()/2.).softmax(-1).cpu())
            p=torch.cat(ps,0)
        vocab=p.shape[-1]
        mix=p.mul(w) if mix is None else mix.add_(p,alpha=w)
        update('teacher_'+name.split('-')[-1],parameters=sum(a.numel() for a in teacher.parameters()),seconds=round(time.monotonic()-t,2),vocab=vocab,peak_gib=round(torch.cuda.max_memory_allocated(0)/2**30,3))
        del p,ps,z,teacher
        gc.collect(); torch.cuda.empty_cache()
    assert mix is not None and vocab is not None
    values,indices=mix.topk(32,dim=-1)
    tail=(1-values.sum(-1)).clamp_min(0)
    torch.save({'x':x,'y':y,'p':values,'i':indices,'tail':tail,'vocab':vocab},ROOT/'teacher-cache.pt')
    del mix,values,indices,tail
    update('teacher_cache',tokens=int(x.numel()),top_k=32,temperature=2,teacher_weights=[.8,.2],note='Small authored examples only; not a training corpus')
    # Separate process: actual DDP, shared nested expert set, teacher KL and checkpoint roundtrip.
    worker=r'''
import os,time,json,math
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
root=Path('/kaggle/working')
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
torch.manual_seed(42)
device=torch.device('cuda',rank)
cache=torch.load(root/'teacher-cache.pt',map_location='cpu',weights_only=True)
vocab=int(cache['vocab'])
D,R,N,EF,EP=512,128,4,10,15
class Expert(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.g=nn.Linear(D,width,bias=False)
        self.u=nn.Linear(D,width,bias=False)
        self.o=nn.Linear(width,D,bias=False)
    def forward(self,x): return self.o(F.silu(self.g(x))*self.u(x))
class Block(nn.Module):
    def __init__(self,i):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.norm2=nn.LayerNorm(D)
        self.attn=i%3==2
        self.qkv=nn.Linear(D,3*D,bias=False) if self.attn else None
        self.out=nn.Linear(D,D,bias=False) if self.attn else None
        self.conv=nn.Conv1d(D,D,3,groups=D,bias=False) if not self.attn else None
        self.inp=nn.Linear(D,D,bias=False) if not self.attn else None
        self.cout=nn.Linear(D,D,bias=False) if not self.attn else None
        self.shared=Expert(256)
        self.router=nn.Linear(D,EP,bias=False)
        self.experts=nn.ModuleList(Expert(512) for _ in range(EP))
    def forward(self,x,pro):
        h=self.norm(x)
        if self.attn:
            b,s,d=h.shape
            q,k,v=self.qkv(h).reshape(b,s,3,8,64).unbind(2)
            a=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True)
            x=x+self.out(a.transpose(1,2).reshape(b,s,d))
        else:
            a=self.inp(h).transpose(1,2)
            x=x+self.cout(self.conv(F.pad(a,(2,0))).transpose(1,2))
        h=self.norm2(x)
        flat=h.reshape(-1,D)
        e=EP if pro else EF
        k=2 if pro else 1
        probs=self.router(flat)[:,:e].float().softmax(-1)
        vals,idx=probs.topk(k,dim=-1)
        out=self.shared(flat)
        # Keep selected full-softmax mass for top-1 router gradients.
        # Slow reference dispatch, NOT the intended fused production kernel.
        for j in range(e):
            rows,slots=torch.where(idx==j)
            if rows.numel():
                contrib=self.experts[j](flat.index_select(0,rows))
                out=out.index_add(0,rows,contrib*vals[rows,slots,None].to(contrib.dtype))
        return x+out.reshape_as(h), probs.mean(0)
class Pixel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(vocab,R)
        nn.init.normal_(self.emb.weight,mean=0.0,std=0.02)
        self.up=nn.Linear(R,D,bias=False)
        nn.init.xavier_uniform_(self.up.weight)
        self.blocks=nn.ModuleList(Block(i) for i in range(N))
        self.norm=nn.LayerNorm(D)
    def one(self,ids,pro):
        x=self.up(self.emb(ids))
        aux=0.
        for b in self.blocks:
            x,p=b(x,pro)
            aux=aux+len(p)*p.square().sum()-1.
        h=self.norm(x)
        with torch.autocast(device_type='cuda',enabled=False):
            z=F.linear(F.linear(h.float(),self.up.weight.float().T),self.emb.weight.float())
        return z,aux/N
    def forward(self,ids):
        return self.one(ids,False),self.one(ids,True)
def loss(z,y,p,idx,tail):
    zz=z.float()
    lp=F.log_softmax(zz/2.,dim=-1)
    select=lp.gather(-1,idx)
    stail=(1-select.exp().sum(-1)).clamp_min(1e-8)
    # Cross-entropy is KL up to a constant independent of student parameters.
    kd=-(p*select).sum(-1).mean()-(tail*stail.log()).mean()
    return .3*F.cross_entropy(zz.flatten(0,1),y.flatten())+.7*4*kd
model=Pixel().to(device)
ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
opt=torch.optim.AdamW(ddp.parameters(),lr=2e-4)
scaler=torch.amp.GradScaler('cuda',init_scale=128.0,growth_interval=1000,backoff_factor=0.5)
steps=0
skipped=0
metrics=[]
start=time.monotonic()
torch.cuda.reset_peak_memory_stats(device)
# Bounded regression pilot: 200 attempts, checkpoint + resume at attempt 100.
ck=root/'pilot-checkpoint.pt'
for step in range(200):
    ix=(step*2+rank)%len(cache['x'])
    x,y,p,idx,tail=[cache[key][ix:ix+1].to(device) for key in ['x','y','p','i','tail']]
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.float16):
        (f,af),(g,ag)=ddp(x)
        lf,lg=loss(f,y,p,idx,tail),loss(g,y,p,idx,tail)
        total=.45*lf+.55*lg+.01*(af+ag)
    assert torch.isfinite(total).item(), 'Nonfinite loss'
    scaler.scale(total).backward()
    scaler.unscale_(opt)
    # Check all ranks before applying updates, and treat AMP overflow as recoverable.
    bad=torch.zeros((),device=device,dtype=torch.int32)
    flags = [(~torch.isfinite(param.grad).all()).to(torch.int32)
             for param in ddp.parameters() if param.grad is not None]
    if flags:
        bad = torch.stack(flags).amax()
    dist.all_reduce(bad,op=dist.ReduceOp.MAX)
    if bad.item():
        skipped+=1
        scaler.update(new_scale=max(1.0,scaler.get_scale()*0.5))
        opt.zero_grad(set_to_none=True)
        if rank==0: print(json.dumps({'attempt':step+1,'event':'overflow_skipped','scale':scaler.get_scale()}),flush=True)
        assert skipped<=5,'Too many AMP overflows'
    else:
        norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
        scaler.step(opt);scaler.update()
        steps+=1
        metrics.append({'step':steps,'attempt':step+1,'flash_loss':float(lf.detach()),'pro_loss':float(lg.detach()),'grad_norm':float(norm),'scale':scaler.get_scale(),'elapsed_s':time.monotonic()-start})
        if rank==0 and (steps==1 or steps%10==0):
            (root/'pilot-metrics.json').write_text(json.dumps(metrics,indent=2))
            print(json.dumps(metrics[-1]),flush=True)
    if step==99:
        if rank==0:
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':steps,'attempt':step+1},ck)
        dist.barrier()
        restored=torch.load(ck,map_location='cpu',weights_only=True)
        assert restored['step']==steps and restored['attempt']==100
        assert torch.equal(restored['model']['emb.weight'],model.emb.weight.detach().cpu())
        model.load_state_dict(restored['model']);opt.load_state_dict(restored['optimizer']);scaler.load_state_dict(restored['scaler'])
        del restored
        dist.barrier()
        if rank==0: print('CHECKPOINT_RESTORED_ALL_RANKS; continuing training',flush=True)
assert steps>=195,'Too few successful optimizer updates'
torch.cuda.synchronize()
elapsed=time.monotonic()-start
peak=torch.tensor(torch.cuda.max_memory_allocated(device),device=device,dtype=torch.long)
dist.all_reduce(peak,op=dist.ReduceOp.MAX)
if rank==0:
    ck.unlink()
    (root/'pilot-metrics.json').write_text(json.dumps(metrics,indent=2))
    result={'status':'passed','steps':steps,'world_size':dist.get_world_size(),'prototype_layers':N,'pro_text_parameters':sum(p.numel() for p in model.parameters()),'peak_vram_gib':float(peak.item()/2**30),'unique_input_tokens_per_second':steps*2*cache['x'].shape[-1]/elapsed,'checkpoint_restore':True,'resumed_attempts':100,'skipped_overflows':skipped,'metrics':metrics,'limitations':'4-layer text prototype; random initialization, reference routing, tiny authored data, no vision or quality conclusions'}
    (root/'ddp-result.json').write_text(json.dumps(result,indent=2))
dist.barrier()
dist.destroy_process_group()
'''
    (ROOT/'pilot_worker.py').write_text(worker)
    remaining=int(480-(time.monotonic()-START))
    assert remaining>45, 'Teacher preparation consumed pilot budget'
    subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'pilot_worker.py')],check=True,timeout=remaining)
    update('ddp',**json.loads((ROOT/'ddp-result.json').read_text()))
    report['status']='passed'
except Exception:
    report['status']='failed'
    report['error']=traceback.format_exc()
    print(report['error'],flush=True)
    raise
finally:
    report['elapsed_seconds']=round(time.monotonic()-START,2)
    REPORT.write_text(json.dumps(report,indent=2))
