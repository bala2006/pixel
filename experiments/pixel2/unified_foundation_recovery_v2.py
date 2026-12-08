import os,sys,time,json,hashlib,subprocess,shutil,urllib.request,threading,concurrent.futures,traceback,random,math
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
T0=time.monotonic()
DEADLINE=T0+840
ROOT=Path('/kaggle/working/recovery-v2');ROOT.mkdir(exist_ok=True)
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

from datasets import load_dataset
from huggingface_hub import HfApi
import re
# Deterministic, document-disjoint benchmark. No teacher-generated gold answers.
MAXLEN=128
BATCH=8
STEPS=300
MIN_UPDATES=100
def tokids(s):
    return tok.encode(s,add_special_tokens=False)
def chat_prefix(prompt):
    return tokids(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True))
def chat_row(prompt,answer,kind,answers=None):
    p=chat_prefix(prompt)
    if len(p)>MAXLEN-8:return None
    full=tokids(tok.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':answer}],tokenize=False,add_generation_prompt=False))
    if full[:len(p)]!=p:return None
    full=full[:MAXLEN+1]
    if len(full)<=len(p):return None
    return dict(ids=full,start=len(p)-1,prefix=p,kind=kind,answer=answer,answers=answers or [answer],prompt=prompt)
def raw_row(text):
    ids=tokids(text)
    if len(ids)<24:return None
    ids=ids[:MAXLEN+1]
    if len(ids)<MAXLEN+1:ids=ids+[tok.eos_token_id]
    n=min(24,len(ids)//2)
    return dict(ids=ids,start=0,prefix=ids[:n],kind='raw',answer=tok.decode(ids[n:],skip_special_tokens=True),answers=[],prompt=tok.decode(ids[:n],skip_special_tokens=True))
def normalize(s):
    return re.sub(r'\b(a|an|the)\b',' ',re.sub(r'[^\w\s]','',s.lower())).strip().split()
def prepare_data():
    api=HfApi()
    rev=api.dataset_info('rajpurkar/squad').sha
    train=[];held=[];docs=set();questions=set();revisions={'squad':rev}
    # Reserve official validation documents first, then forbid overlap in train.
    for split,dst,goal in [('validation',held,160),('train',train,1600)]:
        ds=load_dataset('rajpurkar/squad',revision=rev,split=split,streaming=True)
        local=set();n=0
        for ex in ds:
            ctx=ex['context'];h=hashlib.sha256(ctx.encode()).hexdigest()
            if split=='train' and h in docs:continue
            if h in local:continue
            q=ex['question'];qh=' '.join(normalize(q))
            if qh in questions:continue
            ans=ex['answers']['text']
            if not ans:continue
            start=int(ex['answers']['answer_start'][0])
            # Center context around the answer, then trim until entire prompt fits.
            left=max(0,start-150);right=min(len(ctx),start+len(ans[0])+150)
            prompt='Answer using the passage. Passage: '+ctx[left:right]+'\nQuestion: '+q+'\nAnswer briefly.'
            r=chat_row(prompt,ans[0],'qa',ans)
            raw=raw_row(ctx)
            if r is None or raw is None:continue
            dst.extend([r,raw]);local.add(h);questions.add(qh);n+=1
            if len(dst)>=goal:break
            if remaining()<200:raise TimeoutError('data preparation budget')
        docs.update(local)
        emit('squad_data',split=split,rows=len(dst),distinct_documents=n,revision=rev)
    # Add instruction-response examples, held out by normalized prompt.
    # Dataset has no official validation split, so deterministic hash split.
    try:
        rev=api.dataset_info('tatsu-lab/alpaca').sha;revisions['alpaca']=rev
        ds=load_dataset('tatsu-lab/alpaca',revision=rev,split='train',streaming=True)
        seen=set();counts={'train':0,'held':0}
        for ex in ds:
            p=ex['instruction']+('\n'+ex['input'] if ex.get('input') else '')
            key=' '.join(normalize(p))
            if key in seen or key in questions:continue
            seen.add(key)
            val=int(hashlib.sha256(key.encode()).hexdigest(),16)%10==0
            name='held' if val else 'train';limit=80 if val else 800
            if counts[name]>=limit:continue
            r=chat_row(p,ex['output'],'instruction')
            if r is None:continue
            (held if val else train).append(r);counts[name]+=1
            if counts['train']>=800 and counts['held']>=80:break
            if remaining()<220:break
        emit('instruction_data',counts=counts,revision=rev)
    except Exception as e:
        emit('instruction_data_unavailable',error=repr(e))
    assert len(train)>=2000 and len(held)>=200, (len(train),len(held))
    random.Random(42).shuffle(train);random.Random(43).shuffle(held)
    emit('data_ready',train=len(train),held=len(held),revisions=revisions,train_kinds={k:sum(r['kind']==k for r in train) for k in ('qa','raw','instruction')},held_kinds={k:sum(r['kind']==k for r in held) for k in ('qa','raw','instruction')})
    return train,held
def get_checkpoint():
    p=getfile('checkpoint-step-000000008387-b1e87ad8d43f.pt')
    assert digest(p)==SHA
    s=torch.load(p,map_location='cpu',weights_only=False)
    assert s['step']==8387 and s['identity']['source']['model.py']==digest(modelpy)
    assert s['identity']['initial_sha']==INIT_SHA
    emit('checkpoint_verified',step=s['step'],production_state_keys=sorted(s.keys()),source_sha=SHA)
    base=s['model'];del s
    if p.parent==ROOT:p.unlink()
    return base
def initial_state():
    try:
        found=list(Path('/kaggle/input').rglob('inherited-init.pt'))
        if not found:
            p=ROOT/'init-download';p.mkdir(exist_ok=True)
            cp=subprocess.run(['kaggle','kernels','output','sekhar826/pixel-2-tests9-14-transfer','-p',str(p),'--file-pattern','^inherited-init[.]pt$'],capture_output=True,text=True,timeout=110)
            if cp.returncode:raise RuntimeError('Kaggle kernel output download failed')
            found=list(p.rglob('inherited-init.pt'))
        if not found:raise FileNotFoundError('exact inherited init absent')
        assert digest(found[0])==INIT_SHA
        st=torch.load(found[0],map_location='cpu',weights_only=True)
        emit('initial_sha_verified',sha=INIT_SHA)
        return st.get('model',st)
    except Exception as e:
        emit('initial_unavailable',error=repr(e));return None
def pack(rows,dev):
    n=max(len(r['ids'])-1 for r in rows)
    x=torch.full((len(rows),n),tok.pad_token_id,dtype=torch.long)
    y=x.clone();m=torch.zeros_like(x,dtype=torch.bool);chat=torch.zeros_like(m)
    for i,r in enumerate(rows):
        ids=torch.tensor(r['ids']);k=len(ids)-1
        x[i,:k]=ids[:-1];y[i,:k]=ids[1:];m[i,r['start']:k]=True
        if r['kind']!='raw':chat[i,r['start']:k]=True
    return [z.to(dev) for z in (x,y,m,chat)]
@torch.no_grad()
def teacher_targets(teachers,x,y,chat):
    # Native assistant prefixes only. Never force KD on raw completion or low-confidence gold tokens.
    q=None;gold=None
    for t,w in zip(teachers,(.8,.2)):
        z=t(input_ids=x,use_cache=False).logits.float()
        g=z.softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        p=(z/2).softmax(-1)
        q=p*w if q is None else q.add_(p,alpha=w)
        gold=g*w if gold is None else gold.add_(g,alpha=w)
        del z,p,g
    val,idx=q.topk(256,dim=-1);tail=(1-val.sum(-1)).clamp_min(0)
    eligible=chat & (gold>=.05)
    return val,idx,tail,eligible
def loss_parts(z,y,m,tg,weight):
    ce=F.cross_entropy(z[m].float(),y[m])
    if tg is None:return ce,0
    p,i,tail,eligible=tg
    n=int(eligible.sum())
    if not n:return ce,0
    # Full CE on raw/untrusted tokens, 80/20 on eligible assistant tokens.
    logp=F.log_softmax(z[eligible].float()/2,-1)
    sel=logp.gather(-1,i[eligible]);st=(1-sel.exp().sum(-1)).clamp_min(1e-8)
    kd=-(p[eligible]*sel).sum(-1)-tail[eligible]*st.log()
    ce_eligible=F.cross_entropy(z[eligible].float(),y[eligible],reduction='none')
    return ce+weight*(4*kd-ce_eligible).sum()/m.sum(),n
@torch.no_grad()
def evaluate(model,held,d,generate=True,limit=None):
    model.eval()
    if limit:held=held[:limit]
    selected=[]
    for kind,n in [('qa',24),('raw',8),('instruction',8)]:
        selected.extend([r for r in held if r['kind']==kind][:n])
    report={}
    for pro in (False,True):
        k='pro' if pro else 'flash';sums={}
        for start in range(0,len(held),8):
            batch=held[start:start+8];x,y,m,_=pack(batch,d)
            with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=d.type=='cuda'):z=model.one(x,pro)[0].float()
            for j,r in enumerate(batch):
                mask=m[j];v=z[j,mask];yy=y[j,mask]
                vals=sums.setdefault(r['kind'],[0.,0,0])
                vals[0]+=float(F.cross_entropy(v,yy,reduction='sum'));vals[1]+=int((v.argmax(-1)==yy).sum());vals[2]+=int(mask.sum())
        scores={name:dict(ce=v[0]/v[2],accuracy=v[1]/v[2],tokens=v[2],perplexity=math.exp(min(40,v[0]/v[2]))) for name,v in sums.items()}
        samples=[]
        if generate:
            for r in selected:
                if remaining()<30:break
                x=torch.tensor([r['prefix']],device=d);out=[];stopmass=None
                for step in range(32 if r['kind']!='qa' else 16):
                    with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=d.type=='cuda'):z=model.one(x,pro)[0][0,-1].float()
                    if step==0:stopmass=float(z.softmax(-1)[stops].sum())
                    t=int(z.argmax())
                    if t in stops:break
                    out.append(t);x=torch.cat([x,torch.tensor([[t]],device=d)],dim=1)
                pred=tok.decode(out,skip_special_tokens=True);words=normalize(pred);repetitive=len(words)>=4 and len(set(words))/len(words)<.4
                exact=r['kind']=='qa' and bool(words) and any(words==normalize(a) for a in r['answers'])
                samples.append(dict(kind=r['kind'],prompt=r['prompt'],text=pred,reference=r['answer'][:400],stop_mass=stopmass,nonempty=bool(pred.strip()),exact=exact,repetitive=repetitive))
        qa=[x for x in samples if x['kind']=='qa']
        report[k]=dict(scores=scores,samples=samples,qa_exact=sum(x['exact'] for x in qa),qa_n=len(qa),nonempty=sum(x['nonempty'] for x in samples),n=len(samples),repetitive=sum(x['repetitive'] for x in samples))
    return report
def load_teachers():
    torch.cuda.set_device(1);d=torch.device('cuda:1')
    ts=[AutoModelForCausalLM.from_pretrained(n,revision=r,torch_dtype=torch.float16).eval().to(d) for n,r in zip(NAMES,REVS)]
    emit('teachers_loaded',names=NAMES)
    return ts
def cpu_compare(init,base,held):
    if init is None:return
    d=torch.device('cpu')
    for label,state in [('initial',init),('current',base)]:
        model=Pixel2();model.load_state_dict(state)
        e=evaluate(model,held,d,generate=False,limit=24)
        emit('initial_comparison',label=label,metrics=e)
        del model
def train_variant(i,base,train,held,teachers=None):
    torch.cuda.set_device(i);d=torch.device('cuda',i)
    model=Pixel2().to(d);model.load_state_dict(base);model.fast_head=True
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
    label='ce-only' if i==0 else 'gated-80ce-20kd'
    baseline=evaluate(model,held,d,generate=False)
    emit('baseline',variant=label,metrics=baseline)
    logs=[];skips=0;eligible_tokens=0;total_tokens=0;updates=0
    start=time.monotonic()
    # fixed step cap; each worker consumes identical ordered examples.
    for step in range(STEPS):
        if remaining()<220:break
        rows=[train[(step*BATCH+j)%len(train)] for j in range(BATCH)]
        x,y,m,chat=pack(rows,d)
        tg=teacher_targets(teachers,x,y,chat) if teachers is not None else None
        total_tokens+=int(m.sum());eligible_tokens+=int(tg[3].sum()) if tg is not None else 0
        opt.zero_grad(set_to_none=True);model.train()
        with torch.autocast('cuda',dtype=torch.float16):
            outputs=model(x)
            a,_=loss_parts(outputs[0][0],y,m,tg,.2)
            b,_=loss_parts(outputs[1][0],y,m,tg,.2)
            loss=.45*a+.55*b+.01*(outputs[0][1]+outputs[1][1])
        if not torch.isfinite(loss):emit('nonfinite_loss',variant=label,step=step);break
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):
            skips+=1;scaler.update(new_scale=max(1.,scaler.get_scale()/2));opt.zero_grad(set_to_none=True);continue
        scaler.step(opt);scaler.update();updates+=1
        if step%20==0 or step==STEPS-1:
            row=dict(step=step,updates=updates,loss=float(loss.detach()),grad=float(norm),scale=scaler.get_scale(),eligible_fraction=eligible_tokens/max(1,total_tokens))
            logs.append(row);emit('train_update',variant=label,**row)
        del outputs,loss,a,b,tg
    elapsed=time.monotonic()-start
    # release teacher / optimizer state before evaluation and checkpoint writing.
    del opt,scaler
    if teachers is not None:teachers.clear()
    torch.cuda.empty_cache()
    final=evaluate(model,held,d,generate=True)
    if updates>=MIN_UPDATES:
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},ROOT/(label+'.pt'))
    emit('variant_complete',variant=label,updates=updates,skips=skips,attempts=updates+skips,eligible_fraction=eligible_tokens/max(1,total_tokens),seconds=elapsed,peak_gib=torch.cuda.max_memory_allocated(d)/2**30,metrics=final)
    return dict(label=label,updates=updates,skips=skips,baseline=baseline,final=final)
def main():
    emit('start',gpus=[torch.cuda.get_device_name(i) for i in range(2)],production_restart=False,planned_updates=STEPS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        data=pool.submit(prepare_data);ck=pool.submit(get_checkpoint);tf=pool.submit(load_teachers);ini=pool.submit(initial_state)
        train,held=data.result();base=ck.result();teachers=tf.result()
        # Baseline generation runs on GPU0, while GPU1 starts its teacher-guided variant.
        def ce_worker():
            d=torch.device('cuda:0');torch.cuda.set_device(0)
            m=Pixel2().to(d);m.load_state_dict(base);m.fast_head=True
            emit('original_generation',metrics=evaluate(m,held,d,generate=True))
            del m;torch.cuda.empty_cache()
            return train_variant(0,base,train,held)
        # CPU initialization inference overlaps training; independent GPU workers.
        def init_worker():
            init=ini.result()
            cpu_compare(init,base,held)
            return init is not None
        cf=pool.submit(init_worker)
        a=pool.submit(ce_worker);b=pool.submit(train_variant,1,base,train,held,teachers)
        r=[a.result(),b.result()];verified=cf.result()
        # Matched comparison requires identical successful update counts and evaluation coverage.
        matched=r[0]['updates']==r[1]['updates'] and r[0]['updates']>=MIN_UPDATES and all(x['skips']==0 for x in r)
        summaries=[]
        for x in r:
            scores={}
            for mode in ('flash','pro'):
                old=x['baseline'][mode]['scores'];new=x['final'][mode]['scores'];g=x['final'][mode]
                scores[mode]=dict(ce_before={k:v['ce'] for k,v in old.items()},ce_after={k:v['ce'] for k,v in new.items()},qa_exact=g['qa_exact'],qa_n=g['qa_n'],nonempty=g['nonempty'],n=g['n'],repetitive=g['repetitive'])
            summaries.append(dict(variant=x['label'],updates=x['updates'],skips=x['skips'],scores=scores))
        emit('complete',matched=matched,initialization_verified=verified,variants=summaries,production_ready=False,notes='QA exact match is contextual; paragraph/instruction generations require review; no production cursor restoration performed. Gated KD applies only to assistant gold-token confidence >=0.05.')
try:main()
except Exception as e:
    emit('fatal',error=repr(e),trace=traceback.format_exc());raise
