import os, sys, time, json, traceback, subprocess, gc, math
from pathlib import Path
root=Path(os.environ.get('PIXEL_RUN_DIR','/kaggle/working'))
root.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','30')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','10')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
if len(sys.argv)==1:
    import torch
    assert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
    start=time.monotonic()
    procs=[subprocess.Popen([sys.executable,__file__,str(i)],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i)}) for i in range(2)]
    try:
        for proc in procs:
            assert proc.wait(timeout=max(1,470-(time.monotonic()-start)))==0,'Teacher worker failed'
    finally:
        for proc in procs:
            if proc.poll() is None: proc.kill();proc.wait()
    results=[json.loads((root/f'teacher-{i}-results.json').read_text()) for i in range(2)]
    assert all(len(r['cases'])==4 for r in results)
    final={'status':'passed','elapsed_s':time.monotonic()-start,'teachers':results,'scope':'Frozen teacher backbone, factorized embedding and tied head if applicable; not Pixel student or full model transfer'}
    (root/'recovery-results.json').write_text(json.dumps(final,indent=2))
    print(json.dumps({'stage':'test6_complete',**final}),flush=True)
    sys.exit(0)

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
i=int(sys.argv[1]);dev=torch.device('cuda:0')
torch.manual_seed(42)
name=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M'][i]
start=time.monotonic()
tok=AutoTokenizer.from_pretrained(name)
teacher=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16).eval().to(dev)
teacher.requires_grad_(False)
orig_input=teacher.get_input_embeddings()
orig_output=teacher.get_output_embeddings()
assert orig_output is not None
tied=orig_input.weight.data_ptr()==orig_output.weight.data_ptr()
assert not tied or getattr(orig_output,'bias',None) is None,'Unsupported tied bias'
E=orig_input.weight.detach().float()
V,D=E.shape
# Independent authored passages; small feasibility set, not a capability benchmark.
train=[
'An Android activity can receive an intent containing a URI and extras.',
'A database transaction commits all its changes or rolls them back.',
'When a tool returns an error, inspect the message before retrying.',
'A square with side length twelve has an area of one hundred forty-four.',
'A coroutine can suspend execution without blocking its underlying thread.',
'Tokyo is the capital of Japan and has a large railway network.',
'An accessibility service checks whether a button is enabled before clicking.',
'The sum of the first ten positive integers is fifty-five.',
'When scheduling a meeting, specify the date, time zone and participants.',
'An expert router selects a small number of networks for each token.',
'A compiler translates source code into another representation.',
'A triangle has three sides and its angles sum to one hundred eighty degrees.',
'When an application requests permission, explain what the permission enables.',
'The Pacific Ocean is larger than the Atlantic Ocean.',
'An indexed database can locate matching records without scanning every row.',
'A neural network updates its parameters using gradients of a loss function.'
]
held=[
'A rectangle with sides eight and nine has an area of seventy-two.',
'To open a downloaded document, locate its file and verify the name.',
'Binary search halves the remaining sorted search space at each step.',
'The capital of France is Paris. The city has several railway stations.',
'A calendar reminder requires a date and a correct time zone.',
'If an application loses network connectivity, verify the connection before retrying.',
'An operating system schedules processes and manages access to memory.',
'The boiling point of water at standard pressure is one hundred degrees Celsius.',
'To calculate an average, divide the sum by the number of values.',
'An encrypted connection protects data in transit from passive observation.',
'A search index can speed up retrieval of relevant documents.',
'A program should validate input before allocating resources.'
]
assert not set(train)&set(held)
def cache(rows):
    data=[]
    with torch.no_grad():
        for text in rows:
            x=torch.tensor(tok.encode(text,add_special_tokens=False),device=dev)[None,:]
            z=teacher(input_ids=x,use_cache=False).logits[:,:-1].float()
            assert z.shape[-1]==V and torch.isfinite(z).all()
            data.append((x.cpu(),z.cpu()))
    return data
tr,te=cache(train),cache(held)
def base_ce(data):
    return sum(float(F.cross_entropy(z.flatten(0,1),x[:,1:].flatten(),reduction='sum')) for x,z in data)/sum(x.numel()-1 for x,z in data)
baseline={'teacher':name,'parameters':sum(p.numel() for p in teacher.parameters()),'embedding_shape':[V,D],'tied':tied,'train_tokens':sum(x.numel()-1 for x,z in tr),'heldout_tokens':sum(x.numel()-1 for x,z in te),'baseline_train_ce':base_ce(tr),'baseline_heldout_ce':base_ce(te),'baseline_kl':0.,'baseline_agreement':1.}
def emit(rec): print(json.dumps({'teacher_index':i,**rec}),flush=True)
emit({'stage':'test6_baseline',**baseline})
class Factors(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.a=nn.Parameter(a);self.b=nn.Parameter(b)
class Input(nn.Module):
    def __init__(self,f):
        super().__init__();self.f=f;self.num_embeddings=V;self.embedding_dim=D
    @property
    def weight(self):return (self.f.a@self.f.b).half()
    def forward(self,ids):
        return (F.embedding(ids,self.f.a)@self.f.b).half()
class Output(nn.Module):
    def __init__(self,f):super().__init__();self.f=f
    @property
    def weight(self):return (self.f.a@self.f.b).half()
    def forward(self,h):return (h.float()@self.f.b.T)@self.f.a.T
def metric(data):
    kl=ce=agree=0.;n=0
    with torch.no_grad():
        for x,z0 in data:
            x=x.to(dev);z0=z0.to(dev)
            z=teacher(input_ids=x,use_cache=False).logits[:,:-1].float()
            assert torch.isfinite(z).all()
            kl+=float(F.kl_div(z.log_softmax(-1),z0.softmax(-1),reduction='sum'))
            ce+=float(F.cross_entropy(z.flatten(0,1),x[:,1:].flatten(),reduction='sum'))
            agree+=int((z.argmax(-1)==z0.argmax(-1)).sum())
            n+=x.numel()-1
    return {'kl':kl/n,'ce':ce/n,'agreement':agree/n,'tokens':n}
counts=torch.ones(V,device=dev)
for x,_ in tr:
    ids=x.flatten().to(dev);counts.index_add_(0,ids,torch.ones_like(ids,dtype=torch.float32)*10)
# Train-only calibration; no held-out token use.
_,_,basis=torch.svd_lowrank(E*counts.sqrt()[:,None],q=272,niter=2)
cases=[]
for rank in [128,256]:
    for method in ['weighted_svd','random_init']:
        torch.manual_seed(123+rank)
        if method=='weighted_svd':
            B=basis[:,:rank].T.contiguous();A=E@B.T
        else:
            B=torch.linalg.qr(torch.randn(D,rank,device=dev))[0].T.contiguous()
            A=torch.randn(V,rank,device=dev)*E.std()*(D/rank)**.5
        fac=Factors(A.contiguous(),B)
        teacher.set_input_embeddings(Input(fac))
        if tied:teacher.set_output_embeddings(Output(fac))
        assert sum(p.numel() for p in fac.parameters())==rank*(V+D)
        initial=metric(te)
        opt=torch.optim.AdamW(fac.parameters(),lr=3e-4,weight_decay=0.)
        steps=[];torch.cuda.reset_peak_memory_stats(dev)
        for step in range(32):
            x,z0=tr[step%len(tr)];x=x.to(dev);z0=z0.to(dev)
            opt.zero_grad(set_to_none=True)
            z=teacher(input_ids=x,use_cache=False).logits[:,:-1].float()
            kd=F.kl_div((z/2).log_softmax(-1),(z0/2).softmax(-1),reduction='sum')/(x.numel()-1)*4
            ce=F.cross_entropy(z.flatten(0,1),x[:,1:].flatten())
            loss=.9*kd+.1*ce
            assert torch.isfinite(loss)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(fac.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec={'rank':rank,'method':method,'step':step+1,'loss':float(loss.detach()),'kd':float(kd.detach()),'ce':float(ce.detach()),'grad_norm':float(norm)}
            steps.append(rec);emit({'stage':'test6_update',**rec})
        final=metric(te)
        rec={'rank':rank,'method':method,'parameters':rank*(V+D),'initial':initial,'final':final,'updates':steps,'peak_allocated_gib':torch.cuda.max_memory_allocated(dev)/2**30,'elapsed_s':time.monotonic()-start}
        cases.append(rec)
        (root/f'teacher-{i}-results.json').write_text(json.dumps({'baseline':baseline,'cases':cases},indent=2))
        emit({'stage':'test6_case',**{k:v for k,v in rec.items() if k!='updates'}})
        teacher.set_input_embeddings(orig_input)
        if tied:teacher.set_output_embeddings(orig_output)
        del fac,opt,A,B,z,z0,loss,kd,ce,norm
        gc.collect();torch.cuda.empty_cache()
        assert time.monotonic()-start<450,'Teacher worker time budget exceeded'
emit({'stage':'test6_teacher_complete','cases':len(cases),'teacher':name})
