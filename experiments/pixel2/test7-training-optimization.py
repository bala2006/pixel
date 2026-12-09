import os, time, json, traceback, subprocess, sys, pathlib
from pathlib import Path
ROOT=Path(os.environ.get('PIXEL_RUN_DIR','/kaggle/working'))
ROOT.mkdir(exist_ok=True)
START=time.monotonic()
REPORT=ROOT/'pilot-report.json'
report={'version':1,'status':'starting','stages':{},'scope':'Test 7: matched sorted-dispatch training optimization sweep; cached text prototype, not production quality'}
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
root=Path(os.environ.get('PIXEL_RUN_DIR','/kaggle/working'))
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl')
torch.manual_seed(42)
device=torch.device('cuda',rank)
cache=torch.load(root/'teacher-cache.pt',map_location='cpu',weights_only=True)
vocab=int(cache['vocab'])
D,R,N,EF,EP=512,128,12,10,15
GROUPED=False
TRACE=None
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
        self.qkv=nn.Linear(D,D+2*128,bias=False) if self.attn else None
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
            q,k,v=self.qkv(h).split([512,128,128],dim=-1)
            q=q.reshape(b,s,8,64).transpose(1,2)
            k=k.reshape(b,s,2,64).transpose(1,2).repeat_interleave(4,dim=1)
            v=v.reshape(b,s,2,64).transpose(1,2).repeat_interleave(4,dim=1)
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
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
        shared=self.shared(flat)
        # Reference and sorted paths differ ONLY in assignment discovery and gather.
        # Both use identical stable per-expert input order and identical slot reduction.
        chunks=[]; positions=[]
        if GROUPED:
            keys=idx.flatten()
            order=keys.argsort(stable=True)
            counts=torch.bincount(keys,minlength=e).tolist()
            rows=order//k
            routed=flat.index_select(0,rows)
            weights=vals.flatten().index_select(0,order)
            offset=0
            for j,count in enumerate(counts):
                if count:
                    y=self.experts[j](routed[offset:offset+count])
                    chunks.append(y.float()*weights[offset:offset+count,None])
                offset+=count
            positions=order
        else:
            for j in range(e):
                rows,slots=torch.where(idx==j)
                if rows.numel():
                    y=self.experts[j](flat.index_select(0,rows))
                    chunks.append(y.float()*vals[rows,slots,None])
                    positions.append(rows*k+slots)
            positions=torch.cat(positions,0)
        # Identical FP32 aggregation in both paths. No repeated shared+expert additions,
        # no collisions, no unstable expert reduction order.
        by_slot=torch.zeros((flat.shape[0]*k,D),device=flat.device,dtype=torch.float32)
        by_slot=by_slot.index_copy(0,positions,torch.cat(chunks,0)).reshape(-1,k,D)
        out=(shared.float()+by_slot.sum(1)).to(shared.dtype)
        if TRACE is not None:
            TRACE.append((idx.detach().cpu(),out.detach().float().cpu()))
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
        # Feasibility encoder only, not final 30M vision architecture.
        self.vision=nn.Sequential(nn.Conv2d(3,64,5,stride=2,padding=2),nn.SiLU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(128,256,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,D))
    def one(self,ids,pro,img=None):
        x=self.up(self.emb(ids))
        if img is not None: x=torch.cat([self.vision(img).unsqueeze(1).to(x.dtype),x],1)
        aux=0.
        for b in self.blocks:
            x,p=b(x,pro)
            aux=aux+len(p)*p.square().sum()-1.
        h=self.norm(x)
        with torch.autocast(device_type='cuda',enabled=False):
            z=F.linear(F.linear(h.float(),self.up.weight.float().T),self.emb.weight.float())
        return (z[:,1:] if img is not None else z),aux/N
    def forward(self,ids,img=None):
        return self.one(ids,False,img),self.one(ids,True,img)
def loss(z,y,p,idx,tail):
    zz=z.float()
    lp=F.log_softmax(zz/2.,dim=-1)
    select=lp.gather(-1,idx)
    stail=(1-select.exp().sum(-1)).clamp_min(1e-8)
    # Cross-entropy is KL up to a constant independent of student parameters.
    kd=-(p*select).sum(-1).mean()-(tail*stail.log()).mean()
    return .3*F.cross_entropy(zz.flatten(0,1),y.flatten())+.7*4*kd

# Compare identical initialization and data, warm up optimizer state, measure synchronized wall time.
results=[]
torch.manual_seed(42)
model=Pixel().to(device)
x=cache['x'][:2].to(device)
# Gate both FP32 and production AMP; retain the original AMP tolerance.
# Per-layer router equality, output error, and end-to-end gradient comparison are logged first.
diagnostics=[]
for amp in [False,True]:
    traces=[]
    outputs=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16,enabled=amp):
        for mode in [False,True]:
            GROUPED=mode; TRACE=[]
            outputs.append(model(x))
            traces.append(TRACE)
            TRACE=None
    a,b=outputs
    tol=.02 if amp else .0001
    layers=[]
    for n,((ra,oa),(rb,ob)) in enumerate(zip(*traces)):
        layers.append({'branch':'flash' if n<N else 'pro','layer':n%N,'routing_agreement':float((ra==rb).float().mean()),'dispatch_max_abs':float((oa-ob).abs().max())})
    equivalence=max(float((a[i][0]-b[i][0]).abs().max()) for i in range(2))
    logits_ok=all(torch.allclose(a[i][0],b[i][0],rtol=tol,atol=tol) for i in range(2))
    diagnostic={'stage':'dispatch_equivalence','rank':rank,'amp':amp,'max_abs_difference':equivalence,'atol':tol,'rtol':tol,'logits_pass':logits_ok,'layers':layers}
    diagnostics.append(diagnostic)
    print(json.dumps(diagnostic),flush=True)
    assert logits_ok,'End-to-end output equivalence failed'
    assert all(q['routing_agreement']==1.0 for q in layers),'Routing agreement failed'
    del traces,outputs,a,b
# Gradient gate on a deterministic reduced output slice, FP32.
grads=[]
for mode in [False,True]:
    GROUPED=mode
    model.zero_grad(set_to_none=True)
    (f,af),(g,ag)=model(x[:1,:32])
    objective=f[:,:,:256].square().mean()+g[:,:,:256].square().mean()+.01*(af+ag)
    objective.backward()
    grads.append({n:par.grad.detach().cpu().clone() for n,par in model.named_parameters() if par.grad is not None})
    del f,g,af,ag,objective
same_keys=set(grads[0])==set(grads[1])
bad=[];maxdiff=0.
for name in sorted(set(grads[0])&set(grads[1])):
    ga,gb=grads[0][name],grads[1][name]
    d=float((ga-gb).abs().max());maxdiff=max(maxdiff,d)
    if not torch.allclose(ga,gb,rtol=.01,atol=.0001):bad.append({'parameter':name,'max_abs_difference':d})
gd={'stage':'dispatch_gradient_equivalence','rank':rank,'same_gradient_keys':same_keys,'max_abs_difference':maxdiff,'failed_parameters':bad,'rtol':.01,'atol':.0001}
print(json.dumps(gd),flush=True)
assert same_keys and not bad,'Gradient equivalence failed'
del grads,model,x
torch.cuda.empty_cache()
dist.barrier()
# Additional exact mathematical loss candidate: avoid materializing full log-softmax tensor.
def reduced_loss(z,y,p,idx,tail):
    zz=z.float()
    ce=F.cross_entropy(zz.flatten(0,1),y.flatten())
    scaled=zz/2.
    lognorm=torch.logsumexp(scaled,dim=-1,keepdim=True)
    select=scaled.gather(-1,idx)-lognorm
    stail=(1-select.exp().sum(-1)).clamp_min(1e-8)
    kd=-(p*select).sum(-1).mean()-(tail*stail.log()).mean()
    return .3*ce+.7*4*kd

# Loss/gradient gate independent of dispatch; actual cached teacher probabilities.
torch.manual_seed(1337)
xx=cache['x'][:1,:16].to(device)
yy,pp,ii,tt=[cache[k][:1,:16].to(device) for k in ['y','p','i','tail']]
z=torch.randn(1,16,vocab,device=device,requires_grad=True)
l0=loss(z,yy,pp,ii,tt);g0,=torch.autograd.grad(l0,z)
l1=reduced_loss(z,yy,pp,ii,tt);g1,=torch.autograd.grad(l1,z)
loss_check={'stage':'loss_equivalence','rank':rank,'loss_abs_diff':float((l0-l1).abs()),'grad_abs_diff':float((g0-g1).abs().max()),'loss_pass':bool(torch.allclose(l0,l1,atol=1e-5,rtol=1e-5)),'grad_pass':bool(torch.allclose(g0,g1,atol=1e-6,rtol=1e-4))}
print(json.dumps(loss_check),flush=True)
assert loss_check['loss_pass'] and loss_check['grad_pass']
del xx,yy,pp,ii,tt,z,l0,l1,g0,g1
# Fixed seed and identical examples for matched microbatch cases.
# Resident cache is a small synthetic proxy for a pinned production shard.
cases=[
 ('baseline8',8,False,False,False),
 ('fused8',8,True,False,False),
 ('resident8',8,False,True,False),
 ('combined8',8,True,True,False),
 ('reduced8',8,True,True,True),
 ('baseline12',12,False,False,False),
 ('reduced12',12,True,True,True),
 ('baseline16',16,False,False,False),
 ('reduced16',16,True,True,True),
]
results=[];reference={}
for name,batch,fused,resident,reduced in cases:
    GROUPED=True
    torch.manual_seed(42)
    model=Pixel().to(device)
    ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW(ddp.parameters(),lr=2e-4,**({'fused':True} if fused else {}))
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
    local={key:cache[key].to(device) if resident else cache[key] for key in ['x','y','p','i','tail']}
    criterion=reduced_loss if reduced else loss
    torch.cuda.reset_peak_memory_stats(device)
    trajectory=[]
    for step in range(9):
        if step==3:
            torch.cuda.synchronize();dist.barrier();start=time.monotonic()
        ix=(torch.arange(batch,device=device if resident else 'cpu')+step*batch*2+rank*batch)%len(cache['x'])
        x,y,p,idx,tail=[local[key][ix].to(device) for key in ['x','y','p','i','tail']]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            (f,af),(g,ag)=ddp(x)
            total=.45*criterion(f,y,p,idx,tail)+.55*criterion(g,y,p,idx,tail)+.01*(af+ag)
        assert torch.isfinite(total).item()
        scaler.scale(total).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
        scaler.step(opt);scaler.update()
        trajectory.append(float(total.detach()))
        assert scaler.get_scale()==128.,'unexpected AMP scaling change'
    torch.cuda.synchronize();dist.barrier()
    elapsed=torch.tensor(time.monotonic()-start,device=device)
    peak=torch.tensor(torch.cuda.max_memory_allocated(device),device=device,dtype=torch.long)
    dist.all_reduce(elapsed,op=dist.ReduceOp.MAX);dist.all_reduce(peak,op=dist.ReduceOp.MAX)
    if name.startswith('baseline'): reference[batch]=trajectory
    delta=max(abs(a-b) for a,b in zip(trajectory,reference[batch]))
    # A trajectory check is weaker than gradient equivalence: report it separately.
    deviation=torch.tensor(delta,device=device);dist.all_reduce(deviation,op=dist.ReduceOp.MAX)
    record={'case':name,'microbatch':batch,'fused_adamw':fused,'resident_cache':resident,'reduced_loss':reduced,'timed_updates':6,'tokens_per_second':6*batch*2*128/elapsed.item(),'peak_allocated_gib':peak.item()/2**30,'loss_trajectory_rank0':trajectory,'max_matched_loss_delta':float(deviation),'trajectory_pass':float(deviation)<=.05,'amp_scale':scaler.get_scale(),'last_grad_norm_rank0':float(norm),'parameters':sum(p.numel() for p in model.parameters()),'sequence_length':128}
    if rank==0:
        results.append(record);print(json.dumps(record),flush=True)
        (root/'benchmark-results.json').write_text(json.dumps(results,indent=2))
    del ddp,model,opt,scaler,x,y,p,idx,tail,f,g,total,norm,local
    torch.cuda.empty_cache();dist.barrier()
if rank==0:
    (root/'ddp-result.json').write_text(json.dumps({'status':'passed','cases':results,'dispatch_diagnostics':diagnostics,'dispatch_gradient_diagnostic':gd,'loss_check':loss_check,'scope':'matched 12-layer sorted dispatch; repeated 128-token cached examples; candidate trajectory check not proof of full numerical equivalence or production quality'},indent=2))
dist.destroy_process_group()

'''
    (ROOT/'pilot_worker.py').write_text(worker)
    remaining=int(540-(time.monotonic()-START))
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
