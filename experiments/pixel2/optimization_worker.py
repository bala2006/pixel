import os,time,json,math,gc,hashlib,traceback,statistics,struct,inspect,importlib.util
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
from model import Pixel2
from losses import loss as ref_loss,nested_loss
ROOT=Path('/kaggle/working');rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
dist.init_process_group('nccl');torch.manual_seed(42);torch.set_num_threads(2)
assert dist.get_world_size()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
NAMES=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M'];REVS=['9921cd4d82c0e3986887aa4b376f9446729ef8a3','40cb2ad3b3044d5a41eee083a6103c8b523afa45'];REV='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
report={'rank':rank,'status':'running','hardware':torch.cuda.get_device_name(rank),'torch':str(torch.__version__),'cuda':torch.version.cuda,'tests':{},'scope':'short paired benchmarks; not production readiness'}
start=time.monotonic()
def save():
    path=ROOT/f'optimization-rank{rank}.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(path)
def record(name,v):
    report['tests'][name]=v;save()
    if rank==0:print(json.dumps({'stage':name,**v},allow_nan=False),flush=True)
def sync():torch.cuda.synchronize(dev)
def mem():
    return {'peak_allocated_gib':torch.cuda.max_memory_allocated(dev)/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved(dev)/2**30}
def measure(fn,n=5,warm=2):
    for _ in range(warm):fn()
    sync();torch.cuda.reset_peak_memory_stats(dev);times=[]
    for _ in range(n):
        sync();s=time.perf_counter();fn();sync();times.append(time.perf_counter()-s)
    return {'median_ms':statistics.median(times)*1000,'mean_ms':statistics.mean(times)*1000,'p90_ms':sorted(times)[math.ceil(.9*n)-1]*1000,'raw_ms':[x*1000 for x in times],**mem()}
def clean():gc.collect();torch.cuda.empty_cache()
def errors(a,b):
    a=a.float();b=b.float();return {'max_abs':float((a-b).abs().max()),'relative_l2':float((a-b).norm()/a.norm().clamp_min(1e-12))}
def direct_loss(z,y,p,i,tail):
    z=z.float();a=z/2.;ln=torch.logsumexp(a,-1);ls=a.gather(-1,i)-ln.unsqueeze(-1)
    st=(1-ls.exp().sum(-1)).clamp_min(1e-8)
    kd=-(p*ls).sum(-1).mean()-(tail*st.log()).mean()
    ce=(torch.logsumexp(z,-1)-z.gather(-1,y.unsqueeze(-1)).squeeze(-1)).mean()
    return .3*ce+2.8*kd
def get_rows(tok):
    ds=load_dataset('HuggingFaceFW/fineweb-edu','sample-10BT',split='train',streaming=True,revision=REV)
    train=[];valid=[];docs=[];seen=set();trh=set();vah=set()
    for row in ds:
        txt=row['text'];h=hashlib.sha256(txt.encode()).hexdigest()
        if h in seen:continue
        seen.add(h);docs.append(txt);ids=tok.encode(txt,add_special_tokens=False)
        isdev=int(h,16)%5==0;dest=valid if isdev else train;other=trh if isdev else vah;own=vah if isdev else trh
        for j in range(0,len(ids)-128,129):
            a=ids[j:j+129];hh=hashlib.sha256(struct.pack('<129I',*a)).hexdigest()
            if hh in own or hh in other:continue
            if len(dest)<(16 if isdev else 256):dest.append(a);own.add(hh)
        if len(train)==256 and len(valid)==16:break
    assert len(train)==256 and len(valid)==16
    return torch.tensor(train),torch.tensor(valid),docs[:32]
def main():
    tok=AutoTokenizer.from_pretrained(NAMES[0],revision=REVS[0]);assert tok.get_vocab()==AutoTokenizer.from_pretrained(NAMES[1],revision=REVS[1]).get_vocab()
    tr,va,docs=get_rows(tok);tr=tr[rank*128:(rank+1)*128];va=va[rank*8:(rank+1)*8]
    report['data']={'revision':REV,'train_rows_total':256,'heldout_rows_total':16,'seq':128,'document_hash_split':True,'exact_row_dedup':True,'near_dup_not_verified':True}
    def tok_ind():return [tok.encode(d,add_special_tokens=False) for d in docs]
    def tok_batch():return tok(docs,add_special_tokens=False)['input_ids']
    assert tok_ind()==tok_batch()
    cpu=[]
    for name,fn in [('individual',tok_ind),('batched',tok_batch)]:
        times=[]
        for _ in range(3):s=time.perf_counter();fn();times.append((time.perf_counter()-s)*1000)
        cpu.append({'name':name,'median_ms':statistics.median(times),'raw_ms':times})
    host=tr[:16].contiguous();pinned=host.pin_memory()
    record('data_pipeline',{'tokenization':cpu,'blocking_copy':measure(lambda:host.to(dev),10),'pinned_copy':measure(lambda:pinned.to(dev,non_blocking=True),10),'pinned_setup_excluded':True})
    teachers=[AutoModelForCausalLM.from_pretrained(n,revision=r,torch_dtype=torch.float16).eval().to(dev) for n,r in zip(NAMES,REVS)]
    @torch.no_grad()
    def teacher(x,mode='out'):
        a=(teachers[0](input_ids=x,use_cache=False).logits.float()/2).softmax(-1);b=(teachers[1](input_ids=x,use_cache=False).logits.float()/2).softmax(-1)
        return a.mul(.8).add(b,alpha=.2) if mode=='out' else a.mul_(.8).add_(b,alpha=.2)
    x=tr[:16,:128].to(dev)
    @torch.no_grad()
    def chunked(chunk,k=128,mode='out',keep=False):
        result=[]
        for c in x.split(chunk):
            q=teacher(c,mode);v,i=q.topk(k,-1);tail=(1-v.sum(-1)).clamp_min(0)
            if keep:result.append((v.cpu(),i.cpu(),tail.cpu()))
        return result
    with torch.no_grad():
        qa=teacher(x[:2]);qb=teacher(x[:2],'in');mixerr=errors(qa,qb);del qa,qb
    timings=[]
    for chunk in (2,4,8,16):
        for mode in ('out','in') if chunk==4 else ('out',):
            try:
                z=measure(lambda:chunked(chunk,128,mode),3,1);timings.append({'chunk':chunk,'mix':mode,'tokens_per_second':2048/(z['median_ms']/1000),**z})
            except torch.cuda.OutOfMemoryError:clean();timings.append({'chunk':chunk,'mix':mode,'status':'oom'})
    record('teacher_chunk_mix',{'cases':timings,'mix_error':mixerr,'teachers_per_rank':2,'revisions':REVS,'causal_conv1d_installed':importlib.util.find_spec('causal_conv1d') is not None})
    # Test the actual depthwise causal convolution arithmetic on teacher-shaped tensors.
    a=torch.randn(4,1024,128,device=dev,dtype=torch.float16);w=torch.randn(1024,1,3,device=dev,dtype=torch.float16)
    def cv_lib():return F.conv1d(F.pad(a,(2,0)),w,groups=1024)
    def cv_direct():
        pad=F.pad(a,(2,0));v=w[:,0,:]
        return pad[:,:,:-2]*v[None,:,0,None]+pad[:,:,1:-1]*v[None,:,1,None]+pad[:,:,2:]*v[None,:,2,None]
    record('teacher_conv_proxy',{'library':measure(cv_lib,10),'direct':measure(cv_direct,10),'error':errors(cv_lib(),cv_direct()),'scope':'operator proxy only; no teacher module replacement','optimized_extension_available':importlib.util.find_spec('causal_conv1d') is not None})
    del a,w
    with torch.no_grad():
        q=teacher(x[:4]);qcpu=q.cpu();del q
    q=qcpu.to(dev);top=[]
    for k in (32,64,128,256,512):
        v,i=q.topk(k,-1);top.append({'k':k,'mean_retained_mass':float(v.sum(-1).mean()),'min_retained_mass':float(v.sum(-1).min()),'bytes_per_token_uint16_fp16_tail32':4*k+4,**measure(lambda:q.topk(k,-1),5)})
    record('sparse_targets',{'cases':top,'tokens':512})
    del q,qcpu,v,i
    # Build exact shared targets once, for matched training cases.
    best=min((c for c in timings if 'median_ms' in c),key=lambda c:c['median_ms']);chunk=best['chunk'];mode=best['mix'] if mixerr['max_abs']==0 else 'out'
    with torch.no_grad():
        ps=[];ix=[];tails=[]
        for c in tr[:,:128].split(chunk):
            q=teacher(c.to(dev),mode);v,i=q.topk(512,-1);ps.append(v.cpu());ix.append(i.cpu());del q,v,i
        ps=torch.cat(ps);ix=torch.cat(ix);tails=(1-ps.sum(-1)).clamp_min(0)
        valq=torch.cat([teacher(c.to(dev)).cpu() for c in va[:,:128].split(2)])
    del teachers;clean()
    model=Pixel2().to(dev)
    init=torch.load(ROOT/'inherited-init.pt',map_location='cpu',weights_only=True);model.load_state_dict(init.get('model',init),strict=True);del init
    original={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    def setup(head=False,route='sorted',conv=False):
        model.fast_head=head
        for b in model.blocks:b.grouped=route!='reference';b.boundary=route=='boundary';b.direct_conv=conv
    def forward(z):
        with torch.autocast('cuda',dtype=torch.float16):return model.one(z,True)[0]
    small=va[:2,:128].to(dev)
    with torch.no_grad():setup();ref=forward(small)
    micro=[]
    for name,head,route,conv in [('baseline',False,'sorted',False),('fp16_head',True,'sorted',False),('reference_route',False,'reference',False),('boundary_route',False,'boundary',False),('direct_conv',False,'sorted',True)]:
        setup(head,route,conv)
        with torch.no_grad():
            z=forward(small);e=errors(ref,z);kl=(ref.float().softmax(-1)*(ref.float().log_softmax(-1)-z.float().log_softmax(-1))).sum(-1).mean()
            agreement=float((ref.argmax(-1)==z.argmax(-1)).float().mean());tim=measure(lambda:forward(x[:8]),4,1)
        micro.append({'name':name,'head':head,'route':route,'conv':conv,'error':e,'output_kl':float(kl),'argmax_agreement':agreement,**tim})
        del z
    record('student_forward',{'cases':micro,'reference':'FP32 head, sorted route, library convolution','grouped_mm_available':hasattr(torch,'_grouped_mm'),'triton_installed':importlib.util.find_spec('triton') is not None,'host_sync_free_exact_router':'not implemented; boundary and bincount both synchronize once; no token dropping'})
    setup();del ref;clean()
    # Loss forward and gradient equivalence for actual inherited logits.
    with torch.no_grad():z0=forward(x[:4]).detach().float()
    y=tr[:4,1:].to(dev);p=ps[:4,:,:128].to(dev);i=ix[:4,:,:128].to(dev);tail=(1-p.sum(-1)).clamp_min(0)
    def loss_grad(fn):
        z=z0.detach().requires_grad_(True);v=fn(z,y,p,i,tail);g=torch.autograd.grad(v,z)[0];return v.detach(),g.detach()
    a,g=loss_grad(ref_loss);b,h=loss_grad(direct_loss)
    record('loss',{'reference':measure(lambda:loss_grad(ref_loss),5,1),'direct':measure(lambda:loss_grad(direct_loss),5,1),'loss_abs':float((a-b).abs()),'gradient_error':errors(g,h)})
    loss_ok=errors(g,h)['relative_l2']<1e-4 and float((a-b).abs())<1e-4
    del a,b,g,h,z0,p,i,tail;clean()
    # Measure distributed synchronization overhead; no weakening of safety checks.
    tiny=torch.ones(4,device=dev)
    def separate():
        for j in range(4):dist.all_reduce(tiny[j:j+1],op=dist.ReduceOp.MAX)
    def packed():dist.all_reduce(tiny,op=dist.ReduceOp.MAX)
    record('collectives',{'four_separate':measure(separate,10,2),'packed':measure(packed,10,2),'scope':'same operation only; dependency-separated finite checks must remain separate'})
    # Select forward candidates conservatively. The combined path must pass gradient and held-out gates.
    baseline=micro[0];good=lambda z:z['output_kl']<.001 and z['argmax_agreement']>=.99 and z['median_ms']<baseline['median_ms']
    head=good(micro[1]);route='boundary' if good(micro[3]) else 'sorted';conv=good(micro[4])
    # Rank agreement on config.
    choices=[None]*2;dist.all_gather_object(choices,(head,route,conv,loss_ok))
    head=all(c[0] for c in choices);route='boundary' if all(c[1]=='boundary' for c in choices) else 'sorted';conv=all(c[2] for c in choices);loss_ok=all(c[3] for c in choices)
    record('candidate_selection',{'head':head,'route':route,'conv':conv,'direct_loss_eligible':loss_ok,'note':'microbench ranking only; compare complete trajectories'})
    ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
    @torch.no_grad()
    def evaluate():
        model.eval();res=torch.zeros(2,5,device=dev);mass=torch.zeros(5,device=dev);gap=torch.zeros(2,5,device=dev);ks=(32,64,128,256,512)
        for j in range(len(va)):
            xx=va[j:j+1,:128].to(dev);yy=va[j:j+1,1:].to(dev);q=valq[j:j+1].to(dev);arg=q.argmax(-1);v,i=q.topk(512,-1)
            with torch.autocast('cuda',dtype=torch.float16):outs=model(xx)
            for k0,k in enumerate(ks):mass[k0]+=v[...,:k].sum()
            for h,(z,_) in enumerate(outs):
                lp=F.log_softmax(z.float()/2,-1);full=(q*(q.clamp_min(1e-20).log()-lp)).sum(-1);pr=z.argmax(-1)
                res[h]+=torch.stack([full.sum(),F.cross_entropy(z.float().flatten(0,1),yy.flatten(),reduction='sum'),(pr==arg).sum(),(pr==yy).sum(),(arg==yy).sum()])
                for k0,k in enumerate(ks):
                    vv=v[...,:k];ii=i[...,:k];ls=lp.gather(-1,ii);t=(1-vv.sum(-1)).clamp_min(0);st=(1-ls.exp().sum(-1)).clamp_min(1e-8)
                    coarse=(vv*(vv.clamp_min(1e-20).log()-ls)).sum(-1)+t*(t.clamp_min(1e-20).log()-st.log())
                    gap[h,k0]+=(full-coarse).sum()
        dist.all_reduce(res);dist.all_reduce(mass);dist.all_reduce(gap);model.train()
        return {'flash':dict(zip(['full_kl','ce','agreement','accuracy','teacher_accuracy'],(res[0]/2048).tolist())),'pro':dict(zip(['full_kl','ce','agreement','accuracy','teacher_accuracy'],(res[1]/2048).tolist())),'target_mass':dict(zip(map(str,ks),(mass/2048).tolist())),'full_minus_coarse_kl':{n:dict(zip(map(str,ks),(gap[j]/2048).tolist())) for j,n in enumerate(('flash','pro'))}}
    def run_case(name,head,route,conv,fn,opt_kind,k,batch,steps=6):
        model.load_state_dict(original);setup(head,route,conv);torch.manual_seed(99)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,**({'fused':True} if opt_kind=='fused' else {'foreach':opt_kind=='foreach'}));scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        before=evaluate();torch.cuda.reset_peak_memory_stats(dev);logs=[]
        for j in range(steps):
            offset=j*batch;xx=tr[offset:offset+batch,:128].to(dev);yy=tr[offset:offset+batch,1:].to(dev);p=ps[offset:offset+batch,:,:k].to(dev);i=ix[offset:offset+batch,:,:k].to(dev);t=(1-p.sum(-1)).clamp_min(0)
            dist.barrier();sync();s=time.perf_counter();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=nested_loss(ddp(xx),lambda z:fn(z,yy,p,i,t))
            finite=(~torch.isfinite(loss)).int();dist.all_reduce(finite,op=dist.ReduceOp.MAX)
            if finite.item():raise RuntimeError('nonfinite objective')
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise RuntimeError('nonfinite grad')
            sync();back=time.perf_counter()-s;old=scaler.get_scale();opt.step() if False else scaler.step(opt);scaler.update();sync();elapsed=time.perf_counter()-s
            if scaler.get_scale()<old:raise RuntimeError('skipped update')
            duration=torch.tensor([elapsed,back,elapsed-back],device=dev);dist.all_reduce(duration,op=dist.ReduceOp.MAX)
            logs.append({'step':j+1,'loss':float(loss.detach()),'grad_norm':float(norm),'amp':scaler.get_scale(),'seconds':float(duration[0]),'forward_backward_s':float(duration[1]),'optimizer_s':float(duration[2])})
        memory=mem();after=evaluate();timed=logs[1:];rate=len(timed)*batch*128*2/sum(z['seconds'] for z in timed)
        record(name,{'head':head,'route':route,'conv':conv,'loss':fn.__name__,'optimizer':opt_kind,'topk':k,'batch_per_rank':batch,'updates':steps,'train_tokens_per_second':rate,'before':before,'after':after,'logs':logs,**memory})
        del opt;clean()
    # Fixed seed and same 96 rows per rank for B16 comparisons.
    run_case('train_baseline',False,'sorted',False,ref_loss,'fused',128,16)
    run_case('train_combined',head,route,conv,direct_loss if loss_ok else ref_loss,'fused',128,16)
    run_case('train_foreach',head,route,conv,direct_loss if loss_ok else ref_loss,'foreach',128,16)
    run_case('train_top32',head,route,conv,direct_loss if loss_ok else ref_loss,'fused',32,16)
    run_case('train_top256',head,route,conv,direct_loss if loss_ok else ref_loss,'fused',256,16)
    run_case('train_batch8',head,route,conv,direct_loss if loss_ok else ref_loss,'fused',128,8,12)
    report['status']='complete'
try:main()
except Exception as e:report['status']='error';report['error']=str(e);report['traceback']=traceback.format_exc();raise
finally:
    report['wall_seconds']=time.monotonic()-start;save();dist.destroy_process_group()
