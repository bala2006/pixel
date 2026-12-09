# Fused tests 9-14: small research pilot, not production gate.
# Exact shared model/loss snapshots: 2fc261fc482612927ca2e6f8e4460bb31c4c8810 b066fcf8e012a61b6caf5a62d2a662ff13eb6777
"""162M full-depth nested feasibility model extracted from Test 5 V6. No pretrained weights bundled."""
import torch
from torch import nn
from torch.nn import functional as F
D,R,N,EF,EP=512,128,12,10,15
class Expert(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.g=nn.Linear(D,width,bias=False)
        self.u=nn.Linear(D,width,bias=False)
        self.o=nn.Linear(width,D,bias=False)
    def forward(self,x): return self.o(F.silu(self.g(x))*self.u(x))
class Block(nn.Module):
    def __init__(self,i,grouped=True):
        super().__init__()
        self.grouped=grouped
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
        if self.grouped:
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
        return x+out.reshape_as(h), probs.mean(0)
class Pixel2(nn.Module):
    def __init__(self, vocab=65536, grouped=True):
        super().__init__()
        self.emb=nn.Embedding(vocab,R)
        nn.init.normal_(self.emb.weight,mean=0.0,std=0.02)
        self.up=nn.Linear(R,D,bias=False)
        nn.init.xavier_uniform_(self.up.weight)
        self.blocks=nn.ModuleList(Block(i,grouped) for i in range(N))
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
        with torch.autocast(device_type=h.device.type,enabled=False):
            z=F.linear(F.linear(h.float(),self.up.weight.float().T),self.emb.weight.float())
        return (z[:,1:] if img is not None else z),aux/N
    def forward(self,ids,img=None):
        return self.one(ids,False,img),self.one(ids,True,img)

import torch
from torch.nn import functional as F
def loss(z,y,p,idx,tail):
    zz=z.float()
    lp=F.log_softmax(zz/2.,dim=-1)
    select=lp.gather(-1,idx)
    stail=(1-select.exp().sum(-1)).clamp_min(1e-8)
    # Cross-entropy is KL up to a constant independent of student parameters.
    kd=-(p*select).sum(-1).mean()-(tail*stail.log()).mean()
    return .3*F.cross_entropy(zz.flatten(0,1),y.flatten())+.7*4*kd


text_loss=loss

def nested_loss(outputs,criterion):
    (f,af),(g,ag)=outputs
    return .45*criterion(f)+.55*criterion(g)+.01*(af+ag)

import time,json,gc,traceback,hashlib
from pathlib import Path
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoProcessor
from huggingface_hub import HfApi
from PIL import Image,ImageDraw
root=Path('/kaggle/working');root.mkdir(exist_ok=True)
start=time.monotonic()
report={'status':'running','scope':'short fused research pilot, not production authorization','stages':{},'source_blobs':['2fc261fc482612927ca2e6f8e4460bb31c4c8810','b066fcf8e012a61b6caf5a62d2a662ff13eb6777']}
def save():
    tmp=root/'transfer.tmp';tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(root/'transfer-results.json')
def record(k,v):
    report['stages'][str(k)]=v;save();print(json.dumps({'test':k,**v}),flush=True)
def clean():
    gc.collect()
    for j in range(2):
        with torch.cuda.device(j):torch.cuda.empty_cache()
def err(a,b):
    return float(((a-b).float().square().mean()/b.float().square().mean().clamp_min(1e-8)).detach())
def fit(params,fn,steps,lr=1e-3):
    params=list(params);opt=torch.optim.AdamW(params,lr=lr)
    for j in range(steps):
        opt.zero_grad(set_to_none=True);loss=fn(j)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    return float(loss.detach())
torch.manual_seed(42);torch.set_num_threads(2)
assert torch.cuda.device_count()==2
dev='cuda:0';dev2='cuda:1'
names=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']
revs=['9921cd4d82c0e3986887aa4b376f9446729ef8a3','40cb2ad3b3044d5a41eee083a6103c8b523afa45']
dsrev='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
S=48;NT=12;NV=4
records={}
def hook(key):
    def f(module,args,kwargs,out):
        x=args[0] if args else kwargs.get('hidden_states',kwargs.get('x'))
        y=out[0] if isinstance(out,(tuple,list)) else out
        records[key]=(x.detach().float().cpu(),y.detach().float().cpu())
    return f
def mixer(layer):
    a=getattr(layer,'self_attn',None)
    return ('attention',a) if a is not None else ('conv',layer.conv)
def mix_forward(b,x):
    if b.attn:
        bs,s,d=x.shape
        q,k,v=b.qkv(x).split([512,128,128],dim=-1)
        q=q.reshape(bs,s,8,64).transpose(1,2)
        k=k.reshape(bs,s,2,64).transpose(1,2).repeat_interleave(4,1)
        v=v.reshape(bs,s,2,64).transpose(1,2).repeat_interleave(4,1)
        return b.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(bs,s,d))
    return b.cout(b.conv(F.pad(b.inp(x).transpose(1,2),(2,0))).transpose(1,2))
def ffn_forward(b,x,pro=True):
    flat=x.reshape(-1,D);e=EP if pro else EF;k=2 if pro else 1
    p=b.router(flat)[:,:e].float().softmax(-1);vals,idx=p.topk(k,dim=-1)
    y=b.shared(flat)
    for j in range(e):
        rows,slots=torch.where(idx==j)
        if rows.numel():y=y.index_add(0,rows,b.experts[j](flat[rows])*vals[rows,slots,None])
    return y.reshape_as(x)
def main():
    global tok,ids,cache,student,control
    print('FUSED A: teacher calibration + alignment + layer initialization (9-11)',flush=True)
    tok=AutoTokenizer.from_pretrained(names[0],revision=revs[0])
    assert tok.get_vocab()==AutoTokenizer.from_pretrained(names[1],revision=revs[1]).get_vocab()
    ds=load_dataset('HuggingFaceFW/fineweb-edu','sample-10BT',split='train',streaming=True,revision=dsrev)
    rows=[];hashes=[]
    for row in ds:
        x=tok.encode(row['text'],add_special_tokens=False)
        if len(x)<S+1:continue
        h=hashlib.sha256(row['text'].encode()).hexdigest()
        if h in hashes:continue
        hashes.append(h);rows.append(x[:S+1])
        if len(rows)==NT+NV:break
    assert len(rows)==NT+NV
    ids=torch.tensor(rows)
    report['dataset']={'revision':dsrev,'train_documents':NT,'heldout_documents':NV,'document_hashes':hashes,'sequence':S}
    stats=[];probs=[]
    for j,(name,rev) in enumerate(zip(names,revs)):
        d='cuda:'+str(j)
        t=AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.float16).eval().to(d)
        ls=t.model.layers;handles=[]
        if j==0:
            for k,layer in enumerate(ls):
                handles.append(mixer(layer)[1].register_forward_hook(hook(('mix',k)),with_kwargs=True))
                handles.append(layer.feed_forward.register_forward_hook(hook(('ff',k)),with_kwargs=True))
        with torch.no_grad():
            out=t(input_ids=ids[:,:S].to(d),use_cache=False,output_hidden_states=True)
            for h in handles:h.remove()
            hs=torch.cat([h[:NT].reshape(-1,h.shape[-1]).float() for h in out.hidden_states[::max(1,len(out.hidden_states)//4)]],0)
            eig,vec=torch.linalg.eigh(hs.T@hs/hs.shape[0]);basis=vec[:,-512:].contiguous()
            val=out.hidden_states[-1][NT:].float().reshape(-1,basis.shape[0])
            stats.append({'teacher':name,'revision':rev,'width':basis.shape[0],'layers':len(ls),'train_energy':float(eig[-512:].sum()/eig.sum()),'heldout_final_energy':1-err((val@basis)@basis.T,val)})
            probs.append((out.logits.float()/2).softmax(-1).cpu())
        if j==0:P=basis;teacher=t;layers=ls
        del t,ls,out,hs,eig,vec,basis,val
        clean()
    mix=probs[0].mul(.8).add(probs[1],alpha=.2);v,i=mix.topk(32,-1)
    cache={'p':v,'i':i,'tail':(1-v.sum(-1)).clamp_min(0)}
    del mix,probs
    torch.manual_seed(123);student=Pixel2().to(dev)
    torch.manual_seed(123);control=Pixel2().to(dev2)
    with torch.no_grad():
        E=teacher.get_input_embeddings().weight.float()@P
        freq=torch.bincount(ids[:NT].flatten(),minlength=E.shape[0]).to(dev).float()
        w=(1+freq).sqrt().unsqueeze(1)
        U,s,V=torch.svd_lowrank(E*w,q=136,niter=2)
        A=U[:,:128]*s[:128].sqrt()/w;B=V[:,:128]*s[:128].sqrt()
        student.emb.weight.copy_(A);student.up.weight.copy_(B)
        er=err(A[ids[NT:].to(dev)]@B.T,E[ids[NT:].to(dev)])
    record(9,{'status':'executed','alignment':stats,'embedding_heldout_relative_mse':er,'rank':128})
    del E,U,s,V,A,B
    mr=[];fr=[]
    for j,b in enumerate(student.blocks):
        typ='attention' if b.attn else 'conv'
        candidates=[k for k,layer in enumerate(layers) if mixer(layer)[0]==typ]
        k=min(candidates,key=lambda k:abs(k/max(1,len(layers)-1)-j/(N-1)))
        x,y=[a.to(dev)@P for a in records[('mix',k)]]
        scale=y[:NT].square().mean().clamp_min(1e-8)
        params=list(b.qkv.parameters())+list(b.out.parameters()) if b.attn else list(b.inp.parameters())+list(b.conv.parameters())+list(b.cout.parameters())
        with torch.no_grad():before=err(mix_forward(b,x[NT:]),y[NT:])
        fit(params,lambda z:(mix_forward(b,x[z:z+1])-y[z:z+1]).square().mean()/scale,4)
        with torch.no_grad():after=err(mix_forward(b,x[NT:]),y[NT:])
        mr.append({'student_layer':j,'teacher_layer':k,'type':typ,'random_error':before,'fitted_error':after})
        ff=layers[k].feed_forward
        x,y=[a.to(dev)@P for a in records[('ff',k)]]
        with torch.no_grad():
            before=err(ffn_forward(b,x[NT:]),y[NT:])
            g=ff.w1.weight.float()@P;up=ff.w3.weight.float()@P;down=P.T@ff.w2.weight.float()
            acts=F.silu(F.linear(x[:NT].reshape(-1,D),g))*F.linear(x[:NT].reshape(-1,D),up)
            order=(acts.square().mean(0)*down.square().sum(0)).argsort(descending=True)
            groups=[order[:256]]+[order[256:][z::EP][:512] for z in range(EP)]
            # Zero unused output columns but leave their input weights trainable and nonzero.
            for e,ix in zip([b.shared]+list(b.experts),groups):
                n=len(ix);e.o.weight.zero_()
                e.g.weight[:n].copy_(g[ix]);e.u.weight[:n].copy_(up[ix]);e.o.weight[:,:n].copy_(down[:,ix])
            initial=err(ffn_forward(b,x[NT:]),y[NT:])
        scale=y[:NT].square().mean().clamp_min(1e-8)
        params=list(b.router.parameters())+list(b.shared.parameters())+[p for e in b.experts for p in e.parameters()]
        fit(params,lambda z:sum((ffn_forward(b,x[z:z+1],p)-y[z:z+1]).square().mean()/scale for p in (False,True))/2,3,2e-4)
        with torch.no_grad():after=err(ffn_forward(b,x[NT:]),y[NT:])
        fr.append({'layer':j,'teacher_layer':k,'teacher_neurons':g.shape[0],'transferred_neurons':sum(len(ix) for ix in groups),'random_error':before,'projected_error':initial,'recovered_error':after})
        print(json.dumps({'layer':j,'mixer':mr[-1],'ffn':fr[-1]}),flush=True)
    record(10,{'status':'executed','layers':mr,'method':'local projected activation fitting; not exact mixer tensor copy'})
    record(11,{'status':'executed','layers':fr,'method':'actual projected 350M SwiGLU weights, sparse routing approximate'})
    del teacher,layers,ff,params,x,y,g,up,down,acts,order,groups;records.clear();clean()
    torch.save(student.state_dict(),root/'inherited-init.pt')
    print('FUSED B: matched text recovery and held-out evaluation (12,14 text)',flush=True)
    before={'inherited':evaluate(student,dev),'random':evaluate(control,dev2)}
    la=train_steps(student,dev,8);lb=train_steps(control,dev2,8)
    after={'inherited':evaluate(student,dev),'random':evaluate(control,dev2)}
    record(12,{'status':'executed','before':before,'after':after,'updates_per_model':8,'train_losses':{'inherited':la,'random':lb},'scope':'partial inherited text student; single seed'})
    del control;clean()
    print('FUSED C: vision feature fitting + joint replay (13,14)',flush=True)
    vx,vy,vinfo=vision_targets(P)
    with torch.no_grad():vbefore=err(student.vision(vx[-4:].to(dev)),vy[-4:].to(dev))
    fit(student.vision.parameters(),lambda z:(student.vision(vx[z%4:z%4+2].to(dev))-vy[z%4:z%4+2].to(dev)).square().mean()/vy[:8].square().mean().clamp_min(1e-8).to(dev),6,1e-3)
    with torch.no_grad():vafter=err(student.vision(vx[-4:].to(dev)),vy[-4:].to(dev))
    record(13,{'status':'executed','before_relative_mse':vbefore,'after_relative_mse':vafter,**vinfo})
    pre=evaluate(student,dev)
    losses=train_steps(student,dev,6,(vx[:8],vy[:8]))
    post=evaluate(student,dev)
    with torch.no_grad():vend=err(student.vision(vx[-4:].to(dev)),vy[-4:].to(dev))
    record(14,{'status':'executed','text_before_joint':pre,'text_after_joint':post,'vision_error_before_joint':vafter,'vision_error_after_joint':vend,'joint_losses':losses,'scope':'two text teachers soft KD plus image feature target; not agentic or full vision-language distillation'})
    torch.save(student.state_dict(),root/'recovered-pilot.pt')
def batch(ix,d):
    return ids[ix,:S].to(d),ids[ix,1:].to(d),*(cache[k][ix].to(d) for k in ('p','i','tail'))
@torch.no_grad()
def evaluate(model,d):
    x,y,p,i,t=batch(slice(NT,NT+NV),d)
    with torch.autocast('cuda',dtype=torch.float16):out=model(x)
    res={}
    for (z,_),name in zip(out,['flash','pro']):
        z=z.float();lp=F.log_softmax(z/2,-1);selected=lp.gather(-1,i);tail=(1-selected.exp().sum(-1)).clamp_min(1e-8)
        kl=(p*(p.clamp_min(1e-12).log()-selected)).sum(-1)+t*(t.clamp_min(1e-12).log()-tail.log())
        res[name+'_coarse_kl']=float(kl.mean());res[name+'_ce']=float(F.cross_entropy(z.flatten(0,1),y.flatten()));res[name+'_agreement']=float((z.argmax(-1)==i[:,:,0]).float().mean())
    return res
def train_steps(model,d,steps,vision=None):
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True);scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    losses=[]
    for s in range(steps):
        opt.zero_grad(set_to_none=True);x,y,p,i,t=batch((torch.arange(2)+s*2)%NT,d)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=nested_loss(model(x),lambda z:text_loss(z,y,p,i,t))
            if vision is not None:
                vx,vy=vision;ix=(torch.arange(2)+s*2)%len(vx);target=vy[ix].to(d)
                loss=loss+.1*(model.vision(vx[ix].to(d)).float()-target).square().mean()/target.square().mean().clamp_min(1e-8)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite joint loss')
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
    return losses
def vision_targets(P):
    try:
        from transformers import AutoModelForMultimodalLM as VM
    except ImportError:
        from transformers import AutoModelForImageTextToText as VM
    name='LiquidAI/LFM2.5-VL-450M';rev=HfApi().model_info(name).sha
    proc=AutoProcessor.from_pretrained(name,revision=rev);vl=VM.from_pretrained(name,revision=rev,torch_dtype=torch.float16).eval().to(dev2)
    # Capture the teacher image-conditioned language embedding before decoder layer 0.
    layer=None
    for nm,mod in vl.named_modules():
        ls=getattr(mod,'layers',None)
        if isinstance(ls,nn.ModuleList) and len(ls) and hasattr(ls[0],'feed_forward'):
            layer=ls[0];break
    if layer is None:raise RuntimeError('vision language layer not found')
    captured=[]
    def pre(mod,args,kwargs):
        x=args[0] if args else kwargs.get('hidden_states');captured.append(x.detach().float())
    h=layer.register_forward_pre_hook(pre,with_kwargs=True)
    imgs=[];ys=[]
    colors=['red','blue','green','yellow']
    # Same text prompt; blank-image subtraction isolates image-dependent representation.
    def features(im):
        conversation=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':'Describe the image.'}]}]
        inp=proc.apply_chat_template(conversation,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
        inp={k:v.to(dev2) if torch.is_tensor(v) else v for k,v in inp.items()}
        captured.clear()
        with torch.no_grad():vl(**inp,use_cache=False)
        a=captured[0];return a.mean(dim=1).squeeze(0)
    blank=features(Image.new('RGB',(224,224),'white'))
    for j in range(12):
        im=Image.new('RGB',(224,224),'white');dr=ImageDraw.Draw(im)
        left=20+(j//4)*30;dr.rectangle((left,50,left+85,150),fill=colors[j%4])
        vec=features(im)-blank
        imgs.append(torch.from_numpy(np.array(im)).permute(2,0,1).float()/255)
        ys.append((vec.to(dev)@P).cpu())
    h.remove();del vl;clean()
    return torch.stack(imgs),torch.stack(ys),{'teacher_revision':rev,'train_images':8,'heldout_images':4,'target':'image-conditioned language embedding difference projected with text basis; synthetic only, no verified cross-teacher space alignment'}
try:
    main();report['status']='executed'
except Exception as e:
    report['status']='failed';report['error']=str(e);report['traceback']=traceback.format_exc();raise
finally:
    report['seconds']=time.monotonic()-start;report['peak_gib']=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(2)];save();print(json.dumps({'status':report['status'],'seconds':report['seconds'],'tests':list(report['stages'])}),flush=True)
