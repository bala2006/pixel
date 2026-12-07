import os,time,json,subprocess,sys,gc
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from datasets import load_dataset
from huggingface_hub import HfApi
root=Path('/kaggle/working')
start=time.time()
budget=int(os.environ.get('PIXEL_BUDGET_SECONDS','300'))
deadline=start+budget-15
assert torch.cuda.device_count()==2
api=HfApi()
names=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']
revs=[api.model_info(n).sha for n in names]
dataset='HuggingFaceFW/fineweb-edu'
revision=api.dataset_info(dataset).sha
tok=AutoTokenizer.from_pretrained(names[0],revision=revs[0])
assert tok.get_vocab()==AutoTokenizer.from_pretrained(names[1],revision=revs[1]).get_vocab()
ds=load_dataset(dataset,'sample-10BT',split='train',streaming=True,revision=revision)
ids=[]
for row in ds:
    ids.extend(tok.encode(row['text'],add_special_tokens=False)+[tok.eos_token_id])
    if len(ids)>=128*256+1:break
assert len(ids)>=128*256+1
x=torch.tensor(ids[:128*256]).reshape(256,128)
y=torch.tensor(ids[1:128*256+1]).reshape(256,128)
# Chunked exact mixture: retain only sparse top-k targets, never all dense CPU logits.
# Each teacher is resident on its own GPU during cache creation.
teachers=[]
for j,(name,rev) in enumerate(zip(names,revs)):
    teachers.append(AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.float16).eval().to(f'cuda:{j}'))
    print(json.dumps({'stage':'teacher_loaded','teacher':name,'revision':rev,'gpu':j}),flush=True)
values=[];indices=[];tails=[]
for batch_no,inp in enumerate(x.split(4)):
    with torch.inference_mode():
        mix=None
        for j,(teacher,w) in enumerate(zip(teachers,[.8,.2])):
            z=teacher(input_ids=inp.to(f'cuda:{j}'),use_cache=False).logits
            assert torch.isfinite(z).all().item()
            p=(z.float()/2).softmax(-1).to('cuda:0')
            mix=p.mul(w) if mix is None else mix.add(p,alpha=w)
        v,i=mix.topk(32,dim=-1)
        tail=(1-v.sum(-1)).clamp_min(0)
        values.append(v.cpu());indices.append(i.cpu());tails.append(tail.cpu())
    if batch_no%16==0:
        print(json.dumps({'stage':'cache_progress','rows':min((batch_no+1)*4,len(x)),'total_rows':len(x)}),flush=True)
    del p,z,mix,v,i,tail
del teachers,teacher
gc.collect()
for j in range(2):
    with torch.cuda.device(j):torch.cuda.empty_cache()
v=torch.cat(values);i=torch.cat(indices);tail=torch.cat(tails)
torch.save({'x':x,'y':y,'p':v,'i':i,'tail':tail,'vocab':65536},root/'teacher-cache.pt')
del v,i,tail,values,indices,tails
print(json.dumps({'stage':'data_ready','dataset':dataset,'revision':revision,'teachers':dict(zip(names,revs)),'tokens':x.numel(),'scope':'real text subset, operational smoke only; not production corpus'}),flush=True)
(root/'train_worker.py').write_text("\"\"\"162M full-depth nested feasibility model extracted from Test 5 V6. No pretrained weights bundled.\"\"\"\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\nD,R,N,EF,EP=512,128,12,10,15\nclass Expert(nn.Module):\n    def __init__(self,width):\n        super().__init__()\n        self.g=nn.Linear(D,width,bias=False)\n        self.u=nn.Linear(D,width,bias=False)\n        self.o=nn.Linear(width,D,bias=False)\n    def forward(self,x): return self.o(F.silu(self.g(x))*self.u(x))\nclass Block(nn.Module):\n    def __init__(self,i,grouped=True):\n        super().__init__()\n        self.grouped=grouped\n        self.norm=nn.LayerNorm(D)\n        self.norm2=nn.LayerNorm(D)\n        self.attn=i%3==2\n        self.qkv=nn.Linear(D,D+2*128,bias=False) if self.attn else None\n        self.out=nn.Linear(D,D,bias=False) if self.attn else None\n        self.conv=nn.Conv1d(D,D,3,groups=D,bias=False) if not self.attn else None\n        self.inp=nn.Linear(D,D,bias=False) if not self.attn else None\n        self.cout=nn.Linear(D,D,bias=False) if not self.attn else None\n        self.shared=Expert(256)\n        self.router=nn.Linear(D,EP,bias=False)\n        self.experts=nn.ModuleList(Expert(512) for _ in range(EP))\n    def forward(self,x,pro):\n        h=self.norm(x)\n        if self.attn:\n            b,s,d=h.shape\n            q,k,v=self.qkv(h).split([512,128,128],dim=-1)\n            q=q.reshape(b,s,8,64).transpose(1,2)\n            k=k.reshape(b,s,2,64).transpose(1,2).repeat_interleave(4,dim=1)\n            v=v.reshape(b,s,2,64).transpose(1,2).repeat_interleave(4,dim=1)\n            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)\n            x=x+self.out(a.transpose(1,2).reshape(b,s,d))\n        else:\n            a=self.inp(h).transpose(1,2)\n            x=x+self.cout(self.conv(F.pad(a,(2,0))).transpose(1,2))\n        h=self.norm2(x)\n        flat=h.reshape(-1,D)\n        e=EP if pro else EF\n        k=2 if pro else 1\n        probs=self.router(flat)[:,:e].float().softmax(-1)\n        vals,idx=probs.topk(k,dim=-1)\n        shared=self.shared(flat)\n        # Reference and sorted paths differ ONLY in assignment discovery and gather.\n        # Both use identical stable per-expert input order and identical slot reduction.\n        chunks=[]; positions=[]\n        if self.grouped:\n            keys=idx.flatten()\n            order=keys.argsort(stable=True)\n            counts=torch.bincount(keys,minlength=e).tolist()\n            rows=order//k\n            routed=flat.index_select(0,rows)\n            weights=vals.flatten().index_select(0,order)\n            offset=0\n            for j,count in enumerate(counts):\n                if count:\n                    y=self.experts[j](routed[offset:offset+count])\n                    chunks.append(y.float()*weights[offset:offset+count,None])\n                offset+=count\n            positions=order\n        else:\n            for j in range(e):\n                rows,slots=torch.where(idx==j)\n                if rows.numel():\n                    y=self.experts[j](flat.index_select(0,rows))\n                    chunks.append(y.float()*vals[rows,slots,None])\n                    positions.append(rows*k+slots)\n            positions=torch.cat(positions,0)\n        # Identical FP32 aggregation in both paths. No repeated shared+expert additions,\n        # no collisions, no unstable expert reduction order.\n        by_slot=torch.zeros((flat.shape[0]*k,D),device=flat.device,dtype=torch.float32)\n        by_slot=by_slot.index_copy(0,positions,torch.cat(chunks,0)).reshape(-1,k,D)\n        out=(shared.float()+by_slot.sum(1)).to(shared.dtype)\n        return x+out.reshape_as(h), probs.mean(0)\nclass Pixel2(nn.Module):\n    def __init__(self, vocab=65536, grouped=True):\n        super().__init__()\n        self.emb=nn.Embedding(vocab,R)\n        nn.init.normal_(self.emb.weight,mean=0.0,std=0.02)\n        self.up=nn.Linear(R,D,bias=False)\n        nn.init.xavier_uniform_(self.up.weight)\n        self.blocks=nn.ModuleList(Block(i,grouped) for i in range(N))\n        self.norm=nn.LayerNorm(D)\n        # Feasibility encoder only, not final 30M vision architecture.\n        self.vision=nn.Sequential(nn.Conv2d(3,64,5,stride=2,padding=2),nn.SiLU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(128,256,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,D))\n    def one(self,ids,pro,img=None):\n        x=self.up(self.emb(ids))\n        if img is not None: x=torch.cat([self.vision(img).unsqueeze(1).to(x.dtype),x],1)\n        aux=0.\n        for b in self.blocks:\n            x,p=b(x,pro)\n            aux=aux+len(p)*p.square().sum()-1.\n        h=self.norm(x)\n        with torch.autocast(device_type=h.device.type,enabled=False):\n            z=F.linear(F.linear(h.float(),self.up.weight.float().T),self.emb.weight.float())\n        return (z[:,1:] if img is not None else z),aux/N\n    def forward(self,ids,img=None):\n        return self.one(ids,False,img),self.one(ids,True,img)\n\nimport torch\nfrom torch.nn import functional as F\ndef loss(z,y,p,idx,tail):\n    zz=z.float()\n    lp=F.log_softmax(zz/2.,dim=-1)\n    select=lp.gather(-1,idx)\n    stail=(1-select.exp().sum(-1)).clamp_min(1e-8)\n    # Cross-entropy is KL up to a constant independent of student parameters.\n    kd=-(p*select).sum(-1).mean()-(tail*stail.log()).mean()\n    return .3*F.cross_entropy(zz.flatten(0,1),y.flatten())+.7*4*kd\n\n\ntext_loss=loss\n\ndef nested_loss(outputs,criterion):\n    (f,af),(g,ag)=outputs\n    return .45*criterion(f)+.55*criterion(g)+.01*(af+ag)\n\nimport os,json,time,hashlib,datetime\nfrom pathlib import Path\nimport torch.distributed as dist\nfrom torch.nn.parallel import DistributedDataParallel as DDP\nroot=Path('/kaggle/working')\nrank=int(os.environ['LOCAL_RANK'])\ntorch.cuda.set_device(rank)\ndist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))\ndevice=torch.device('cuda',rank)\ntorch.manual_seed(42)\ncache=torch.load(root/'teacher-cache.pt',weights_only=True,map_location='cpu')\nmodel=Pixel2().to(device)\nddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)\nopt=torch.optim.AdamW(ddp.parameters(),lr=2e-4,fused=True)\nscaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)\nstep=0\ncheckpoint=root/'checkpoint.pt'\nif checkpoint.exists():\n    state=torch.load(checkpoint,map_location='cpu',weights_only=True)\n    assert state['cache_sha']==hashlib.sha256((root/'teacher-cache.pt').read_bytes()).hexdigest()\n    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler']);step=state['step']\n    torch.set_rng_state(state['rng'][rank][0]);torch.cuda.set_rng_state(state['rng'][rank][1],device)\n    del state\n    print(json.dumps({'stage':'restored','rank':rank,'step':step}),flush=True)\nstart_step=step\nstart=time.monotonic()\ndeadline=float(os.environ['PIXEL_DEADLINE'])\nwhile True:\n    stop=torch.tensor(int(time.time()>deadline-35 or (os.environ.get('PIXEL_PHASE')=='first' and step>=20)),device=device)\n    dist.all_reduce(stop,op=dist.ReduceOp.MAX)\n    if stop.item():break\n    ix=(torch.arange(16)+step*32+rank*16)%len(cache['x'])\n    x,y,p,i,t=[cache[k][ix].to(device) for k in ('x','y','p','i','tail')]\n    opt.zero_grad(set_to_none=True)\n    with torch.autocast('cuda',dtype=torch.float16):\n        total=nested_loss(ddp(x),lambda z:text_loss(z,y,p,i,t))\n    assert torch.isfinite(total).item()\n    scaler.scale(total).backward();scaler.unscale_(opt)\n    norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)\n    scaler.step(opt);scaler.update()\n    step+=1\n    peak=torch.tensor(torch.cuda.max_memory_allocated(device)/2**30,device=device)\n    dist.all_reduce(peak,op=dist.ReduceOp.MAX)\n    assert peak.item()<13.\n    if rank==0:print(json.dumps({'stage':'update','step':step,'loss':float(total.detach()),'grad_norm':float(norm),'peak_gib':peak.item(),'amp_scale':scaler.get_scale(),'tokens_per_second':(step-start_step)*4096/(time.monotonic()-start)}),flush=True)\n    if step%20==0:\n        rng=[None,None];dist.all_gather_object(rng,(torch.get_rng_state(),torch.cuda.get_rng_state(device)))\n        if rank==0:\n            tmp=root/'checkpoint.tmp'\n            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'rng':rng,'cache_sha':hashlib.sha256((root/'teacher-cache.pt').read_bytes()).hexdigest()},tmp)\n            os.replace(tmp,checkpoint)\n        dist.barrier()\nassert step>start_step,'no training progress'\nrng=[None,None];dist.all_gather_object(rng,(torch.get_rng_state(),torch.cuda.get_rng_state(device)))\nif rank==0:\n    tmp=root/'checkpoint.tmp'\n    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'rng':rng,'cache_sha':hashlib.sha256((root/'teacher-cache.pt').read_bytes()).hexdigest()},tmp)\n    os.replace(tmp,checkpoint)\n    print(json.dumps({'stage':'phase_complete','step':step,'start_step':start_step}),flush=True)\ndist.barrier();dist.destroy_process_group()\n")
env=dict(os.environ,PIXEL_DEADLINE=str(deadline))
for phase in ('first','resume'):
    env['PIXEL_PHASE']=phase
    remaining=int(deadline-time.time())
    assert remaining>35,'insufficient time for recovery phase'
    subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(root/'train_worker.py')],env=env,check=True,timeout=remaining)
print(json.dumps({'stage':'test8_complete','status':'passed','scope':'operational text smoke; production corpus, vision and transferred initialization not validated','elapsed_seconds':time.time()-start}),flush=True)
