import os, time, json, traceback, subprocess, sys, pathlib
from pathlib import Path
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','25')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','10')
ROOT=Path('/kaggle/working')
ROOT.mkdir(exist_ok=True)
START=time.monotonic()
REPORT=ROOT/'pilot-report.json'
report={'version':3,'status':'starting','stages':{},'scope':'full-depth reference student with reduced vision encoder and sequence-level cross-tokenizer distillation; not production model'}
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
    # Resume the completed stage using a successful prior notebook output, not an assumed live kernel.
    import shutil, hashlib
    reused=False
    for path in sorted(Path('/kaggle/input').rglob('teacher-cache.pt')):
        try:
            c=torch.load(path,map_location='cpu',weights_only=True)
            assert c['vocab']==65536 and torch.equal(c['x'],x) and torch.equal(c['y'],y)
            assert c['p'].shape==c['i'].shape==(n,seq,32) and c['tail'].shape==(n,seq)
            assert c['i'].min()>=0 and c['i'].max()<c['vocab']
            assert torch.isfinite(c['p']).all() and torch.isfinite(c['tail']).all()
            assert (c['p']>=0).all() and (c['tail']>=0).all()
            assert torch.allclose(c['p'].sum(-1)+c['tail'],torch.ones_like(c['tail']),atol=1e-5)
        except Exception as err:
            update('cache_candidate_rejected',path=str(path),error=str(err))
            continue
        shutil.copyfile(path,ROOT/'teacher-cache.pt')
        vocab=int(c['vocab'])
        update('teacher_cache_reused',source=str(path),sha256=hashlib.sha256((ROOT/'teacher-cache.pt').read_bytes()).hexdigest(),tokens=int(x.numel()),top_k=32,temperature=2,teacher_weights=[.8,.2],note='Identical input/target tokens and validated cached distribution shape/mass; teacher revisions not pinned in original run')
        del c
        reused=True
        break
    if not reused:
        update('cache_fallback',reason='No compatible mounted cache; regenerate text teachers')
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

    # Cross-tokenizer sequence targets: vision teacher generates using its OWN tokenizer.
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForMultimodalLM as VisionModel
    except ImportError:
        from transformers import AutoModelForImageTextToText as VisionModel
    from PIL import Image,ImageDraw
    import numpy as np
    name='LiquidAI/LFM2.5-VL-450M'
    processor=AutoProcessor.from_pretrained(name)
    tv=tok.get_vocab(); vv=processor.tokenizer.get_vocab()
    common=set(tv)&set(vv)
    update('vision_tokenizer_diagnostic',text_vocab=len(tv),vision_vocab=len(vv),shared_token_strings=len(common),same_id=sum(tv[k]==vv[k] for k in common),different_id=sum(tv[k]!=vv[k] for k in common),text_only=len(set(tv)-set(vv)),vision_only=len(set(vv)-set(tv)),strategy='sequence-level: never align distributions by raw IDs')
    vl=VisionModel.from_pretrained(name,torch_dtype=torch.float16).eval().to('cuda:0')
    prompt='What color is the button? Answer with one color word.'
    prompt_ids=tok.encode(prompt,add_special_tokens=False)
    images=[];examples_v=[];answers=[]
    with torch.inference_mode():
        for color in ['red','blue']:
            im=Image.new('RGB',(224,224),'white')
            draw=ImageDraw.Draw(im);draw.rectangle((20,80,204,144),fill=color)
            conversation=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':prompt}]}]
            inp=processor.apply_chat_template(conversation,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
            inp={k:(v.to('cuda:0',dtype=torch.float16) if v.is_floating_point() else v.to('cuda:0')) for k,v in inp.items()}
            generated=vl.generate(**inp,max_new_tokens=24,do_sample=False)
            answer=processor.decode(generated[0,inp['input_ids'].shape[-1]:],skip_special_tokens=True).strip()
            target=tok.encode(' '+answer,add_special_tokens=False)
            assert answer and target and all(0<=i<vocab for i in target),'Invalid decoded/retokenized vision target'
            # Predict each answer token from the student prompt and preceding answer tokens.
            full=prompt_ids+target
            inputs=torch.tensor(full[:-1],dtype=torch.long)
            labels=torch.tensor([-100]*(len(prompt_ids)-1)+target,dtype=torch.long)
            assert inputs.shape==labels.shape and (labels!=-100).sum().item()==len(target)
            examples_v.append({'ids':inputs[None,:],'labels':labels[None,:]})
            answers.append({'expected_color':color,'teacher_answer':answer,'student_target_ids':target,'contains_expected_color':color in answer.lower()})
            images.append(torch.from_numpy(np.array(im)).permute(2,0,1).float()/255)
    torch.save({'image':torch.stack(images),'examples':examples_v},ROOT/'vision-cache.pt')
    update('vision_teacher',parameters=sum(p.numel() for p in vl.parameters()),images=len(images),answers=answers,note='Actual decoded teacher sequences re-tokenized by student; no cross-vocab soft KL; synthetic screenshots only')
    del vl,inp,generated
    gc.collect();torch.cuda.empty_cache()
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
D,R,N,EF,EP=512,128,12,10,15
phase=int(os.environ['PIXEL_PHASE'])
vision=torch.load(root/'vision-cache.pt',map_location='cpu',weights_only=True)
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

model=Pixel().to(device)
ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
opt=torch.optim.AdamW(ddp.parameters(),lr=2e-4)
scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
ck=root/'full-depth-checkpoint.pt'
steps=0
def signature():
    with torch.no_grad():
        return model.emb.weight.detach().float().sum().item(),model.blocks[-1].router.weight.detach().float().sum().item()
if phase==2:
    state=torch.load(ck,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
    torch.set_rng_state(state['cpu_rng'][rank]);torch.cuda.set_rng_state(state['cuda_rng'][rank],device)
    steps=state['steps']
    assert steps==20 and signature()==tuple(state['signature'])
    del state
    if rank==0: print('FRESH_PROCESS_CHECKPOINT_RESTORED',flush=True)
torch.cuda.reset_peak_memory_stats(device)
dist.barrier();start=time.monotonic()
records=[]
for step in range(20):
    ix=(steps*2+rank)%len(cache['x'])
    opt.zero_grad(set_to_none=True)
    is_vision=step%4==3
    with torch.autocast('cuda',dtype=torch.float16):
        if is_vision:
            img=vision['image'][rank:rank+1].to(device)
            ids=vision['examples'][rank]['ids'].to(device)
            labels=vision['examples'][rank]['labels'].to(device)
            (f,af),(g,ag)=ddp(ids,img)
            def vloss(z):
                return F.cross_entropy(z.float().flatten(0,1),labels.flatten(),ignore_index=-100)
            lf,lg=vloss(f),vloss(g)
        else:
            x,y,p,idx,tail=[cache[key][ix:ix+1].to(device) for key in ['x','y','p','i','tail']]
            (f,af),(g,ag)=ddp(x)
            lf,lg=loss(f,y,p,idx,tail),loss(g,y,p,idx,tail)
        total=.45*lf+.55*lg+.01*(af+ag)
    assert torch.isfinite(total).item()
    scaler.scale(total).backward();scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
    if is_vision:
        assert model.vision[0].weight.grad is not None and model.vision[0].weight.grad.abs().sum().item()>0
    scaler.step(opt);scaler.update()
    steps+=1
    if rank==0:
        rec={'step':steps,'phase':phase,'modality':'vision' if is_vision else 'text','flash_loss':float(lf.detach()),'pro_loss':float(lg.detach()),'grad_norm':float(norm),'amp_scale':scaler.get_scale()}
        records.append(rec);print(json.dumps(rec),flush=True)
torch.cuda.synchronize()
elapsed=time.monotonic()-start
peak=torch.tensor(torch.cuda.max_memory_allocated(device),device=device,dtype=torch.long)
dist.all_reduce(peak,op=dist.ReduceOp.MAX)
if phase==1:
    rng=[None]*dist.get_world_size()
    dist.all_gather_object(rng,(torch.get_rng_state(),torch.cuda.get_rng_state(device)))
    if rank==0:
        torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'steps':steps,'signature':signature(),'cpu_rng':[r[0] for r in rng],'cuda_rng':[r[1] for r in rng]},ck)
    dist.barrier()
if rank==0:
    result={'status':'passed','phase':phase,'steps':steps,'parameters':sum(p.numel() for p in model.parameters()),'vision_parameters':sum(p.numel() for p in model.vision.parameters()),'peak_allocated_gib':peak.item()/2**30,'elapsed_s':elapsed,'fresh_process_restore':phase==2,'metrics':records}
    (root/('phase-'+str(phase)+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
dist.barrier()
dist.destroy_process_group()

'''
    (ROOT/'pilot_worker.py').write_text(worker)
    remaining=int(540-(time.monotonic()-START))
    assert remaining>45, 'Teacher preparation consumed pilot budget'
    for phase in [1,2]:
        remaining=int(540-(time.monotonic()-START))
        assert remaining>10,'Insufficient remaining budget'
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'pilot_worker.py')],check=True,timeout=remaining,env={**os.environ,'PIXEL_PHASE':str(phase)})
        update('phase_'+str(phase),**json.loads((ROOT/('phase-'+str(phase)+'.json')).read_text()))
    assert report['stages']['phase_2']['fresh_process_restore']
    report['status']='passed'
except Exception:
    report['status']='failed'
    report['error']=traceback.format_exc()
    print(report['error'],flush=True)
    raise
finally:
    report['elapsed_seconds']=round(time.monotonic()-START,2)
    REPORT.write_text(json.dumps(report,indent=2))
