import os,sys,time,json,hashlib,subprocess,shutil,urllib.request,threading,concurrent.futures,traceback,random,math
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
T0=time.monotonic()
DEADLINE=T0+1980
ROOT=Path('/kaggle/working/recovery');ROOT.mkdir(exist_ok=True)
REV='52e51624dfa26ac2299ef0ee47550770c2f5fca7'
SHA='b1e87ad8d43fd4c3f8b09802eca0be2be66e928e74607b0188b283140e8a34bc'
INIT_SHA='21f9a840dba3762ada0148c4272559e6eb9385733d5751465f7aa94e5767a39d'
NAMES=['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']
REVS=['9921cd4d82c0e3986887aa4b376f9446729ef8a3','40cb2ad3b3044d5a41eee083a6103c8b523afa45']
DATAREV='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
torch.set_num_threads(max(1,min(2,(os.cpu_count() or 2)//2)))
torch.manual_seed(42)
assert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
lock=threading.Lock()
events=[]
def emit(stage,**kwargs):
    with lock:
        r=dict(stage=stage,elapsed=round(time.monotonic()-T0,2),**kwargs)
        events.append(r);print(json.dumps(r,default=str,allow_nan=False),flush=True)
        p=ROOT/'events.tmp';p.write_text(json.dumps(events,indent=2,default=str,allow_nan=False));p.replace(ROOT/'events.json')
def remaining():
    return DEADLINE-time.monotonic()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
    return h.hexdigest()
def fetch(rel,name):
    p=ROOT/name
    with urllib.request.urlopen('https://raw.githubusercontent.com/bala2006/pixel/'+REV+'/'+rel,timeout=30) as r:p.write_bytes(r.read())
    compile(p.read_text(),str(p),'exec');return p
modelpy=fetch('src/pixel2/model.py','model.py')
assert digest(modelpy)=='a830764879fd51d28c59e1fa44469c6261637e690dfa82db35c0664634dd0eb3'
fetch('src/pixel2/losses.py','losses.py')
sys.path.insert(0,str(ROOT))
from model import Pixel2
from losses import text_loss,nested_loss
def getfile(name,version=13):
    found=list(Path('/kaggle/input').rglob(name))
    if found:return found[0]
    p=ROOT/name
    subprocess.run(['kaggle','datasets','download','-d',f'sekhar826/pixel-2-session1-checkpoints/{version}','-f',name,'-p',str(ROOT),'--unzip','-o'],check=True,timeout=180)
    return p
tok=AutoTokenizer.from_pretrained(NAMES[0],revision=REVS[0])
assert tok.get_vocab()==AutoTokenizer.from_pretrained(NAMES[1],revision=REVS[1]).get_vocab()
assert hashlib.sha256(json.dumps(tok.get_vocab(),sort_keys=True,separators=(',',':')).encode()).hexdigest()=='dbbbb1fa0a9685fd3bda7612f40ff8a1d42d8906fa49715d6ff2836746cef491'
stops=sorted(set([0,2,7,tok.eos_token_id,tok.pad_token_id]))
# Separate clean training and held-out examples. Chat labels exclude the user prefix.
trainpairs=[('The capital of India is',' New Delhi.'),('Water freezes at',' zero degrees Celsius.'),('The sun rises in the',' east.'),('A cat is a',' small animal.'),('Two plus two equals',' four.'),('Plants need sunlight to',' grow.'),('The Earth orbits the',' Sun.'),('Birds use their wings to',' fly.')]
heldpairs=[('The largest ocean is the',' Pacific Ocean.'),('A triangle has',' three sides.'),('A dog is a',' domesticated animal.'),('Ice melts when it',' becomes warm.'),('The moon orbits the',' Earth.'),('A seed can grow into a',' plant.')]
def chat(p,answer=None):
    msgs=[{'role':'user','content':'Complete this sentence: '+p}]
    if answer is not None:msgs.append({'role':'assistant','content':answer.strip()})
    return tok.encode(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=answer is None),add_special_tokens=False)
def examples(pairs):
    rows=[]
    for p,a in pairs:
        for mode in ['raw','chat']:
            if mode=='chat':
                prefix=chat(p);full=chat(p,a)
                assert full[:len(prefix)]==prefix
            else:
                prefix=tok.encode(p,add_special_tokens=False);full=tok.encode(p+a,add_special_tokens=False)+[tok.eos_token_id]
                assert full[:len(prefix)]==prefix
            x=torch.tensor(full[:-1]);y=torch.tensor(full[1:]);mask=torch.arange(len(y))>=len(prefix)-1
            assert mask.any() and torch.equal(x[1:],y[:-1])
            rows.append(dict(x=x,y=y,mask=mask,prefix=prefix,answer=a,mode=mode,prompt=p))
    return rows
train=examples(trainpairs);held=examples(heldpairs)
def pad_batch(rows):
    n=max(len(r['x']) for r in rows)
    x=torch.full((len(rows),n),tok.pad_token_id,dtype=torch.long);y=x.clone();m=torch.zeros_like(x,dtype=torch.bool)
    for i,r in enumerate(rows):
        k=len(r['x']);x[i,:k]=r['x'];y[i,:k]=r['y'];m[i,:k]=r['mask']
    return x,y,m
trainbatch=pad_batch(train)
heldbatch=pad_batch(held)
def stream_audit():
    from datasets import load_dataset
    ds=load_dataset('HuggingFaceFW/fineweb-edu','sample-10BT',split='train',streaming=True,revision=DATAREV)
    rows=[];seen=set();counts=0
    for ex in ds:
        txt=ex['text'];h=hashlib.sha256(txt.encode()).hexdigest()
        if int(h,16)%100<15 or h in seen:continue
        seen.add(h);ids=tok.encode(txt,add_special_tokens=False)+[tok.eos_token_id]
        for j in range(0,len(ids)-128,129):
            r=ids[j:j+129];rows.append(r)
            if len(rows)>=16:break
        if len(rows)>=16:break
        if remaining()<120:raise TimeoutError('stream audit budget')
    x=torch.tensor(rows)
    assert x.shape==(16,129)
    emit('D4_stream',rows=len(rows),eos_fraction=float((x[:,1:]==tok.eos_token_id).float().mean()),pad_fraction=float((x[:,1:]==tok.pad_token_id).float().mean()),shift_ok=True,scope='fresh sample of exact pinned stream, not historical cursor')
    return x
def load_checkpoint():
    p=getfile('checkpoint-step-000000008387-b1e87ad8d43f.pt')
    assert digest(p)==SHA
    s=torch.load(p,map_location='cpu',weights_only=False)
    assert s['step']==8387 and s['total_tokens']==8387*4096 and s['identity']['source']['model.py']==digest(modelpy)
    assert s['identity']['initial_sha']==INIT_SHA
    torch.save(s['model'],ROOT/'base-model.pt')
    emit('checkpoint_verified',step=s['step'],identity=s['identity']['config'],initial_sha=s['identity']['initial_sha'])
    return s
@torch.no_grad()
def student_eval(model,rows,batch,device,generate=True):
    model.eval();x,y,m=[a.to(device) for a in batch];res={}
    for pro in [False,True]:
        z=model.one(x,pro)[0].float();ce=F.cross_entropy(z[m],y[m]);acc=(z[m].argmax(-1)==y[m]).float().mean()
        result=dict(ce=float(ce),accuracy=float(acc),perplexity=math.exp(min(40,float(ce))),samples=[])
        if generate:
            for r in rows:
                ids=torch.tensor([r['prefix']],device=device);out=[];stopmass=None
                for _ in range(24):
                    q=model.one(ids,pro)[0][0,-1].float()
                    if stopmass is None:stopmass=float(q.softmax(-1)[stops].sum())
                    t=int(q.argmax())
                    if t in stops:break
                    out.append(t);ids=torch.cat([ids,torch.tensor([[t]],device=device)],1)
                result['samples'].append(dict(prompt=r['prompt'],mode=r['mode'],expected=r['answer'],text=tok.decode(out,skip_special_tokens=True),stop_mass=stopmass,nonempty=bool(out),exact=tok.decode(out,skip_special_tokens=True).strip()==r['answer'].strip()))
        res['pro' if pro else 'flash']=result
    return res
def checkpoint_audit(base):
    report={}
    for label in ['initial','earlier','current','random']:
        if remaining()<180:break
        try:
            torch.manual_seed(42);model=Pixel2()
            if label=='initial':
                found=list(Path('/kaggle/input').rglob('inherited-init.pt'))
                if not found:raise FileNotFoundError('exact inherited init not mounted')
                p=found[0];assert digest(p)==INIT_SHA
                v=torch.load(p,map_location='cpu',weights_only=True);model.load_state_dict(v.get('model',v));del v
            elif label=='earlier':
                p=getfile('checkpoint-step-000000007582-b8dd92a137b2.pt')
                side=getfile('checkpoint-step-000000007582-b8dd92a137b2.pt.sha256')
                h=side.read_text().strip().split()[0];assert h.startswith('b8dd92a137b2') and digest(p)==h
                v=torch.load(p,map_location='cpu',weights_only=False);assert v['step']==7582;model.load_state_dict(v['model']);del v
            elif label=='current':model.load_state_dict(base)
            subset=held[:2]+held[4:6]
            report[label]=student_eval(model,subset,heldbatch,'cpu',False) if False else student_eval(model,subset,pad_batch(subset),'cpu',True)
            emit('D3_checkpoint',label=label,metrics=report[label]);del model
        except Exception as e:emit('D3_unavailable',label=label,error=repr(e))
    return report
def teacher_worker(i):
    torch.cuda.set_device(i);d=torch.device('cuda',i)
    t=AutoModelForCausalLM.from_pretrained(NAMES[i],revision=REVS[i],torch_dtype=torch.float16).eval().to(d)
    x,y,m=[a.to(d) for a in trainbatch]
    with torch.no_grad():
        a=t(input_ids=x,use_cache=False).logits.float()
        b=t(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True).logits.float()
        c=t(input_ids=x[:,:-1],use_cache=False).logits.float()
        parity=float((a-b).abs().max());prefix=float((a[:,:-1]-c).abs().max())
        q=(a/2).softmax(-1).cpu()
        # Compare worker logits to native generation on actual unpadded prompts.
        native=[]
        for r in train[:4]+held[:4]:
            ids=torch.tensor([r['prefix']],device=d)
            z=t(input_ids=ids,use_cache=False).logits[0,-1].float()
            o=t.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=8,pad_token_id=tok.eos_token_id)
            out=o[0,ids.shape[1]:].tolist()
            native.append(dict(mode=r['mode'],prompt=r['prompt'],argmax_match=bool(out and out[0]==int(z.argmax())),stop_mass=float(z.softmax(-1)[stops].sum()),text=tok.decode(out,skip_special_tokens=True)))
        assert torch.isfinite(q).all()
    emit('D2_teacher',teacher=NAMES[i],cache_max_abs=parity,prefix_max_abs=prefix,native=native,finite=True)
    del t,a,b,c,x,y,m;torch.cuda.empty_cache()
    return q,parity,prefix,native
def cache_targets(q):
    v,i=q.topk(256,dim=-1);tail=(1-v.sum(-1)).clamp_min(0)
    return v,i,tail
def objective(z,y,m,targets,ce_weight):
    p,i,tail=targets;zz=z[m].float();yy=y[m]
    ce=F.cross_entropy(zz,yy)
    if ce_weight==1:return ce
    lp=F.log_softmax(zz/2,dim=-1);sel=lp.gather(-1,i[m]);st=(1-sel.exp().sum(-1)).clamp_min(1e-8)
    kd=-(p[m]*sel).sum(-1).mean()-(tail[m]*st.log()).mean()
    return ce_weight*ce+(1-ce_weight)*4*kd
def trial(device_index,variants,base,targets):
    torch.cuda.set_device(device_index);d=torch.device('cuda',device_index)
    x,y,m=[a.to(d) for a in trainbatch];tg=[a.to(d) for a in targets];results=[]
    for ce in variants:
        if remaining()<420:emit('D7_skipped',ce=ce,reason='reserve reliability time');continue
        torch.manual_seed(42);model=Pixel2().to(d);model.load_state_dict(base);model.fast_head=True
        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True)
        scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
        before=student_eval(model,[],heldbatch,d,False);losses=[];skips=0
        start=time.monotonic();model.train();torch.cuda.reset_peak_memory_stats(d)
        # Matched steps, same examples, same nested objective. CE control also tracks tiny-data fit.
        for step in range(32):
            if remaining()<390 or time.monotonic()-start>240:break
            idx=torch.tensor([(step*4+j)%len(x) for j in range(4)],device=d)
            xx,yy,mm=x[idx],y[idx],m[idx];tt=[a[idx] for a in tg]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=nested_loss(model(xx),lambda z:objective(z,yy,mm,tt,ce))
            if not torch.isfinite(loss):emit('D5_nonfinite_loss',ce=ce,step=step);break
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):
                skips+=1;scaler.update(new_scale=max(1.,scaler.get_scale()/2));opt.zero_grad(set_to_none=True);continue
            scaler.step(opt);scaler.update()
            losses.append(float(loss.detach()))
            if step%8==0:emit('D5_D7_update',ce=ce,step=step,loss=losses[-1],grad=float(norm),scale=scaler.get_scale())
        fit=student_eval(model,train[:4],trainbatch,d,True)
        ev=student_eval(model,held[:6],heldbatch,d,True)
        r=dict(ce=ce,updates=len(losses),skips=skips,losses=losses,before=before,fit=fit,held=ev,peak_gib=torch.cuda.max_memory_allocated(d)/2**30,seconds=time.monotonic()-start)
        if losses:
            p=ROOT/('candidate-'+str(ce)+'.pt')
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},p)
            r['path']=str(p)
        emit('D6_D7_variant',**r);results.append(r)
        del opt,scaler,model;torch.cuda.empty_cache()
    return results
# DDP reliability uses a fresh isolated subprocess and checks synchronized overflow, save/restore and replay.
DDP_CODE=r'''
import os,sys,datetime,json,hashlib,time,random
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
from model import Pixel2
from losses import nested_loss
root=Path(sys.argv[1]);candidate=sys.argv[2];rank=int(os.environ['LOCAL_RANK'])
torch.set_num_threads(1);torch.cuda.set_device(rank);d=torch.device('cuda',rank)
dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))
def emit(stage,**r):
    if rank==0:print(json.dumps(dict(stage=stage,**r),allow_nan=False),flush=True)
try:
    torch.manual_seed(42);model=Pixel2().to(d);model.load_state_dict(torch.load(candidate,map_location='cpu',weights_only=True));model.fast_head=True
    ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True);scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
    data=torch.load(root/'ddp-batch.pt',map_location='cpu',weights_only=True)
    x,y,m,p,i,tail=[v.to(d) for v in data['tensors']];ce=data['ce']
    def lossfn(z):
        zz=z[m].float();yy=y[m];c=F.cross_entropy(zz,yy)
        if ce==1:return c
        lp=F.log_softmax(zz/2,-1);sel=lp.gather(-1,i[m]);st=(1-sel.exp().sum(-1)).clamp_min(1e-8)
        return ce*c+(1-ce)*4*(-(p[m]*sel).sum(-1).mean()-(tail[m]*st.log()).mean())
    def update(inject=False):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):loss=nested_loss(ddp(x),lossfn)
        scaler.scale(loss).backward()
        if inject and rank==0:
            next(p for p in model.parameters() if p.grad is not None).grad.flatten()[0]=float('inf')
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        bad=torch.tensor(int(not torch.isfinite(norm) or not torch.isfinite(loss)),device=d)
        dist.all_reduce(bad,op=dist.ReduceOp.MAX)
        if bad.item():
            opt.zero_grad(set_to_none=True);scaler.update(new_scale=max(1.,scaler.get_scale()/2));return None
        scaler.step(opt);scaler.update();return float(loss.detach())
    good=update();assert good is not None
    before=model.emb.weight.detach().clone();old=scaler.get_scale()
    assert update(True) is None and torch.equal(before,model.emb.weight) and scaler.get_scale()==max(1.,old/2)
    assert update() is not None;emit('D8_overflow_pass',scale=scaler.get_scale())
    rng=[None,None];dist.all_gather_object(rng,(torch.get_rng_state(),torch.cuda.get_rng_state(d)))
    path=root/'isolated-recovery.pt'
    if rank==0:torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng,step=2),path)
    dist.barrier()
    a=update();assert a is not None;reference=model.emb.weight.detach().clone()
    ck=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);torch.set_rng_state(ck['rng'][rank][0]);torch.cuda.set_rng_state(ck['rng'][rank][1],d);del ck
    b=update();assert b is not None
    diff=float((reference-model.emb.weight).abs().max());assert abs(a-b)<1e-4 and diff<1e-5
    emit('D9_replay_pass',loss_delta=abs(a-b),embedding_max_abs=diff,scope='experimental checkpoint, optimizer/scaler/RNG; not production stream cursor')
    start=time.monotonic();n=0
    while n<24 and time.monotonic()-start<180:
        flag=torch.tensor(int(time.monotonic()-start>=180),device=d);dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        if flag.item():break
        if update() is not None:n+=1
        else:raise RuntimeError('unexpected overflow after recovery')
    assert n>=4
    emit('D10_ddp_pass',updates=n,seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated(d)/2**30)
finally:dist.destroy_process_group()
'''
def main():
    emit('start',gpus=[torch.cuda.get_device_name(i) for i in range(2)],cpu_threads=torch.get_num_threads(),hard_limit_seconds=2100,production_restart=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        # CPU download/audit and two teacher GPU workers overlap.
        ckf=pool.submit(load_checkpoint);sf=pool.submit(stream_audit)
        tf=[pool.submit(teacher_worker,i) for i in range(2)]
        state=ckf.result();base=state['model'];del state
        cf=pool.submit(checkpoint_audit,base)
        teachers=[f.result() for f in tf]
        # Tolerance is an explicit FP16 diagnostic threshold, not a claim of exact FP32 parity.
        parity_ok=all(p<0.25 and c<0.25 and all(r['argmax_match'] for r in native) for _,p,c,native in teachers)
        q=.8*teachers[0][0]+.2*teachers[1][0];targets=cache_targets(q)
        assert (q.sum(-1)-1).abs().max()<1e-4
        # Original top-k loss parity against our masked implementation on full valid positions.
        z=torch.randn(1,2,q.shape[-1]);y=torch.tensor([[5,6]]);pp,ii,tt=cache_targets(q[:1,:2]);mask=torch.ones_like(y,dtype=torch.bool)
        z.requires_grad_();a=text_loss(z,y,pp,ii,tt);b=objective(z,y,mask,(pp,ii,tt),.3)
        ga=torch.autograd.grad(a,z,retain_graph=True)[0];gb=torch.autograd.grad(b,z)[0]
        assert torch.allclose(a,b,atol=1e-5) and torch.allclose(ga,gb,atol=1e-6)
        emit('D5_loss_parity',loss_delta=float((a-b).abs()),gradient_max_abs=float((ga-gb).abs().max()),teacher_parity_ok=parity_ok)
        # No training if foundational stream audit or teacher parity fails.
        stream=sf.result(timeout=max(1,min(180,remaining()-600)))
        if not parity_ok:emit('gate_failed',reason='native/worker teacher parity threshold');return
        del q,teachers
        fs=[pool.submit(trial,0,[1.,.8],base,targets),pool.submit(trial,1,[.5,.3],base,targets)]
        rs=sum([f.result() for f in fs],[])
        # Ranking only comparable completed variants; no claims of production readiness.
        valid=[r for r in rs if r.get('path') and r['updates']==32 and r['skips']==0]
        if not valid:emit('gate_failed',reason='no full finite matched variant');return
        def rank(r):
            return sum(r['held'][mode]['ce'] for mode in ('flash','pro'))/2
        best=min(valid,key=rank);emit('selected_candidate',ce=best['ce'],held_ce=rank(best),ranking=[dict(ce=r['ce'],held_ce=rank(r)) for r in sorted(valid,key=rank)])
        if remaining()<180:emit('D8_D10_skipped',reason='deadline');return
        x,y,m=trainbatch;tg=targets
        torch.save(dict(tensors=[x[:4],y[:4],m[:4],*[a[:4] for a in tg]],ce=best['ce']),ROOT/'ddp-batch.pt')
        (ROOT/'ddp_recovery.py').write_text(DDP_CODE);compile(DDP_CODE,'ddp_recovery.py','exec')
        env=dict(os.environ,OMP_NUM_THREADS='1',PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
        p=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(ROOT/'ddp_recovery.py'),str(ROOT),best['path']],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=max(1,min(360,remaining()-20)))
        (ROOT/'ddp.log').write_text(p.stdout);print(p.stdout,flush=True)
        for line in p.stdout.splitlines():
            try:
                obj=json.loads(line)
                if isinstance(obj,dict) and obj.get('stage','').startswith(('D8','D9','D10')):emit(obj.pop('stage'),**obj)
            except (ValueError,TypeError):pass
        cpu=cf.result(timeout=max(1,remaining()-5))
        emit('complete',ddp_returncode=p.returncode,initialization_verified='initial' in cpu,matched_variants=len(valid),production_ready=False,limitation='short clean-data pilot; real stream audit sampled only; production cursor and reviewed production worker recovery still required')
try:
    main()
except Exception as e:
    emit('fatal',error=repr(e),trace=traceback.format_exc());raise
finally:
    # Keep only reports, not multi-GB local candidate/checkpoint copies.
    for p in ROOT.glob('*.pt'):
        if p.is_file():p.unlink()
