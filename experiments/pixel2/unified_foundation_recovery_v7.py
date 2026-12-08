import os,sys,time,json,hashlib,subprocess,shutil,urllib.request,threading,concurrent.futures,traceback,random,math
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
T0=time.monotonic()
DEADLINE=T0+1680
ROOT=Path('/kaggle/working/recovery-v7');ROOT.mkdir(exist_ok=True)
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
import re,copy,struct
# Deterministic, document-disjoint benchmark. No teacher-generated gold answers.
MAXLEN=128
BATCH=8
STEPS=400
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
class Stream:
    def __init__(self,tok,dev=False,state=None,split=None):
        self.tok=tok;self.dev=dev;self.split=split or ('validation' if dev else 'train')
        if self.split not in ('train','validation','test'):raise ValueError('Invalid dataset split')
        self.ds=load_dataset(DATA,'sample-10BT',split='train',streaming=True,revision=REV)
        self.docs=set();self.rows=set();self.pending=[]
        if state:
            self.docs=set(state['docs']);self.rows=set(state['rows']);self.pending=copy.deepcopy(state['pending']);self.ds.load_state_dict(copy.deepcopy(state['ds']))
        self.it=iter(self.ds)
    def state(self):
        return {'docs':sorted(self.docs),'rows':sorted(self.rows),'pending':copy.deepcopy(self.pending),'ds':copy.deepcopy(self.ds.state_dict())}
    def take(self,n):
        rows=[]
        while len(rows)<n:
            if not self.pending:
                doc=next(self.it)['text'];h=hashlib.sha256(doc.encode()).hexdigest()
                bucket=int(h,16)%100
                accepted=(self.split=='train' and bucket>=15) or (self.split=='validation' and bucket<10) or (self.split=='test' and 10<=bucket<15)
                if not accepted or h in self.docs:continue
                self.docs.add(h);ids=self.tok.encode(doc,add_special_tokens=False)+[self.tok.eos_token_id]
                self.pending=[ids[i:i+129] for i in range(0,len(ids)-128,129)]
                continue
            ids=self.pending.pop(0);h=hashlib.sha256(struct.pack('<129I',*ids)).hexdigest()
            if h in self.rows:continue
            self.rows.add(h);rows.append(ids)
        return torch.tensor(rows,dtype=torch.long)

def pack(rows,dev):
    n=128
    x=torch.full((len(rows),n),tok.pad_token_id,dtype=torch.long)
    y=x.clone();m=torch.zeros_like(x,dtype=torch.bool);chat=torch.zeros_like(m)
    for i,r in enumerate(rows):
        ids=torch.tensor(r['ids']);k=len(ids)-1
        x[i,:k]=ids[:-1];y[i,:k]=ids[1:];m[i,r['start']:k]=True
        if r['kind']!='raw':chat[i,r['start']:k]=True
    return [z.to(dev) for z in (x,y,m,chat)]
@torch.no_grad()
def evaluate(model,held,d,generate=True,limit=None,modes=(False,True)):
    model.eval()
    if limit:held=held[:limit]
    selected=[]
    for kind,n in [('qa',24),('raw',8),('instruction',8),('story',12),('retrieval',24),('matched',24),('swap',24)]:
        selected.extend([r for r in held if r['kind']==kind][:n])
    report={}
    for pro in modes:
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
                if remaining()<35:break
                x=torch.tensor([r['prefix']],device=d);out=[];stopmass=None
                for step in range(16 if r['kind'] in ('qa','retrieval','matched','swap') else 32):
                    with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=d.type=='cuda'):z=model.one(x,pro)[0][0,-1].float()
                    if step==0:stopmass=float(z.softmax(-1)[stops].sum())
                    t=int(z.argmax())
                    if t in stops:break
                    out.append(t);x=torch.cat([x,torch.tensor([[t]],device=d)],dim=1)
                pred=tok.decode(out,skip_special_tokens=True);words=normalize(pred);repetitive=len(words)>=4 and len(set(words))/len(words)<.4
                exact=r['kind'] in ('qa','retrieval','matched','swap') and bool(words) and any(words==normalize(a) for a in r['answers'])
                samples.append(dict(kind=r['kind'],prompt=r['prompt'],text=pred,reference=r['answer'][:400],stop_mass=stopmass,nonempty=bool(pred.strip()),exact=exact,repetitive=repetitive))
        qa=[x for x in samples if x['kind']=='qa'];retr=[x for x in samples if x['kind']=='retrieval'];lang=[x for x in samples if x['kind'] not in ('retrieval','matched','swap')]
        report[k]=dict(scores=scores,samples=samples,qa_exact=sum(x['exact'] for x in qa),qa_n=len(qa),retrieval_exact=sum(x['exact'] for x in retr),retrieval_n=len(retr),matched_exact=sum(x['exact'] for x in samples if x['kind']=='matched'),matched_n=sum(x['kind']=='matched' for x in samples),swap_exact=sum(x['exact'] for x in samples if x['kind']=='swap'),swap_n=sum(x['kind']=='swap' for x in samples),nonempty=sum(x['nonempty'] for x in lang),n=len(lang),repetitive=sum(x['repetitive'] for x in lang))
    return report


PARENT='sekhar826/pixel-2-unified-foundation-recovery-v4'
PARENT_SHA='0062b8411feff964a0e1b205bda8ce2ebfae19cb8bd3e76ef4fcff05e1c846ad'
FILENAME='checkpoint-step-000000009437-0062b8411fef.pt'
DATA='HuggingFaceFW/fineweb-edu';REV_DATA='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
# Stream uses the same pinned dataset revision as production.
def remote_parent():
    target=ROOT/'remote-parent';target.mkdir(exist_ok=True)
    r=subprocess.run(['kaggle','kernels','output',PARENT,'-p',str(target),'--file-pattern',r'.*(checkpoint-step-000000009437-0062b8411fef[.]pt|data[.]json|manifest[.]json)$'],capture_output=True,text=True,timeout=300)
    if r.returncode:raise RuntimeError(r.stderr[-1000:])
    p=list(target.rglob(FILENAME));d=list(target.rglob('data.json'));m=list(target.rglob('manifest.json'))
    assert len(p)==len(d)==len(m)==1
    assert digest(p[0])==PARENT_SHA
    man=json.loads(m[0].read_text());assert man['generations'][0]['sha256']==PARENT_SHA
    emit('remote_parent_verified',sha=PARENT_SHA,step=9437,bytes=p[0].stat().st_size)
    return p[0],d[0]
def matched_tests(held):
    # Counterfactual pairs: same entities and candidate values, correct answer changes.
    selected=[r for r in held if r['kind']=='retrieval'][:48]
    rows=[]
    for r in selected:
        facts=re.findall(r'(\w+) has (\w+) (\w+)[.]',r['prompt'])
        if len(facts)!=4:continue
        match=re.search(r'Which (\w+) belongs to (\w+)\?',r['prompt'])
        if not match:continue
        attribute,name=match.groups();idx=next(i for i,f in enumerate(facts) if f[0]==name)
        j=(idx+1)%4
        def row(fs,kind):
            prompt=' '.join(f'{n} has {a} {v}.' for n,a,v in fs)+f' What is the {attribute} of {name}? Answer only.'
            return chat_row(prompt,fs[idx][2],kind)
        rr=row(facts,'matched')
        fs=list(facts);a=list(fs[idx]);b=list(fs[j]);a[2],b[2]=b[2],a[2];fs[idx]=tuple(a);fs[j]=tuple(b)
        ss=row(fs,'swap')
        if rr and ss:rows.extend([rr,ss])
    assert len(rows)>=48
    return rows
def first_token(model,rows,dev):
    # Score only first answer position, separately from easily predicted terminators.
    result={}
    for pro in (False,True):
        mode='pro' if pro else 'flash';counts={}
        for i in range(0,len(rows),8):
            batch=rows[i:i+8];x,y,m,_=pack(batch,dev)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):z=model.one(x,pro)[0]
            for k,r in enumerate(batch):
                ix=r['start'];target=y[k,ix];logit=z[k,ix].float()
                s=counts.setdefault(r['kind'],[0,0,0.,0])
                s[0]+=int(logit.argmax()==target);s[1]+=1;s[2]+=float(-logit.log_softmax(-1)[target])
                # Retrieval oracle: restrict to candidate values in context, first-token ids.
                if r['kind'] in ('retrieval','matched','swap'):
                    vals=re.findall(r'\w+ has \w+ (\w+)[.]',r['prompt'])
                    cand=[]
                    for v in vals:
                        row=chat_row(r['prompt'],v,r['kind'])
                        if row:cand.append(row['ids'][row['start']+1])
                    if cand:s[3]+=int(cand[int(logit[cand].argmax())]==int(target))
        result[mode]={k:dict(first_token_accuracy=v[0]/v[1],n=v[1],first_token_ce=v[2]/v[1],candidate_first_token_accuracy=v[3]/v[1] if k in ('retrieval','matched','swap') else None) for k,v in counts.items()}
    return result
def summarize(e):
    return {k:{n:v for n,v in m.items() if n!='samples'} for k,m in e.items()}

def counterfactual_train(train,held):
    # Use only existing train facts; remove collisions with all held fact sets.
    def facts(r):
        return re.findall(r'(\w+) has (\w+) (\w+)[.]',r['prompt'])
    def key(fs):return tuple(sorted(fs))
    blocked={key(facts(r)) for r in held if r['kind'] in ('retrieval','matched','swap')}
    rows=[];seen=set();rng=random.Random(9437)
    source=[r for r in train if r['kind']=='retrieval'];rng.shuffle(source)
    for r in source:
        fs=facts(r)
        if len(fs)!=4:continue
        target=[i for i,v in enumerate(fs) if v[2]==r['answer']]
        if len(target)!=1:continue
        i=target[0];j=(i+1+rng.randrange(3))%4
        sw=list(fs);a=list(sw[i]);b=list(sw[j]);a[2],b[2]=b[2],a[2];sw[i]=tuple(a);sw[j]=tuple(b)
        if key(fs) in blocked or key(sw) in blocked:continue
        name,attr,_=fs[i]
        def build(facts):
            prompt=' '.join(f'{n} has {a} {v}.' for n,a,v in facts)+f' What is the {attr} of {name}? Answer only.'
            rr=chat_row(prompt,facts[i][2],'retrieval')
            if rr is None:return None
            cand=[]
            for _,_,v in facts:
                other=chat_row(prompt,v,'retrieval')
                if other is None:return None
                cand.append(other['ids'][other['start']+1])
            if len(set(cand))!=4:return None
            rr['candidates']=cand;rr['candidate_target']=i
            return rr
        a,b=build(fs),build(sw)
        if a is None or b is None or a['prompt'] in seen or b['prompt'] in seen:continue
        assert a['answer']!=b['answer']
        rows.extend([a,b]);seen.update([a['prompt'],b['prompt']])
        if len(rows)>=3200:break
    assert len(rows)>=1600
    emit('counterfactual_training_ready',pairs=len(rows)//2)
    return rows

def evidence_model():
    src=modelpy.read_text()
    target='            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)'
    repl='''            evidence=getattr(self,'evidence_spec',None)
            self.evidence_loss=None
            if evidence is not None:
                rows,query,mask=evidence
                # Head 0 and head 4 use different KV groups. Only one query per
                # supervised example; ordinary SDPA still handles the forward pass.
                with torch.autocast(device_type=h.device.type,enabled=False):
                    qq=q.index_select(0,rows).gather(2,query[:,None,None,None].expand(-1,8,1,64)).squeeze(2)[:,[0,4]].float()
                    kk=k.index_select(0,rows)[:,[0,4]].float()
                    scores=torch.einsum('nhd,nhsd->nhs',qq,kk)/8.
                    causal=torch.arange(s,device=h.device)[None,:]<=query[:,None]
                    lp=scores.masked_fill(~causal[:,None,:],float('-inf')).log_softmax(-1)
                    mass=lp.masked_fill(~mask[:,None,:],float('-inf')).logsumexp(-1)
                    self.evidence_loss=-mass.mean()
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)'''
    assert src.count(target)==1
    dest=ROOT/'model_evidence.py';dest.write_text(src.replace(target,repl));compile(dest.read_text(),str(dest),'exec')
    emit('training_only_attention_patch',sha=digest(dest),inference_architecture_unchanged=True,additional_parameters=0)
    return digest(dest)
def evidence_positions(r):
    # Identify answer text inside the source passage, never the assistant answer or question.
    prompt=r['prompt']
    if r['kind']=='qa':
        passage=prompt.split('\nQuestion: ')[0]
    elif r['kind']=='retrieval':
        passage=prompt.split(' What is the ')[0]
    else:return []
    answer=r['answer'].strip()
    if not answer:return []
    rendered=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
    off=rendered.find(prompt)
    if off<0:return []
    encoding=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
    if encoding['input_ids']!=r['prefix']:return []
    spans=[(off+m.start(),off+m.end()) for m in re.finditer(re.escape(answer),passage,flags=re.I)]
    # Retrieval values must be unique per prompt; reject substring ambiguities.
    if r['kind']=='retrieval':
        spans=[(off+m.start(1),off+m.end(1)) for m in re.finditer(r'\w+ has \w+ (\w+)[.]',passage) if m.group(1).lower()==answer.lower()]
        if len(spans)!=1:return []
    pos=[i for i,(a,b) in enumerate(encoding['offset_mapping']) if b>a and i<r['start'] and any(a<right and b>left for left,right in spans)]
    return sorted(set(pos))
def annotate(rows):
    out=[]
    for row in rows:
        pos=evidence_positions(row)
        if pos:out.append(dict(row,evidence=pos))
    return out
def fresh_benchmark(train,held,pairs):
    # Independent official validation questions, distinct from all earlier evaluation snippets.
    old=[r['prompt'].split('Passage: ',1)[-1].split('\nQuestion: ')[0] for r in held if r['kind']=='qa']
    oldq={tuple(normalize(r['prompt'].split('\nQuestion: ')[-1].split('\nAnswer briefly.')[0])) for r in train+held if r['kind']=='qa'}
    ds=load_dataset('rajpurkar/squad',revision='7b6d24c440a36b6815f21b70d25016731768db1f',split='validation',streaming=True).shuffle(seed=615827,buffer_size=1200)
    qa=[];seen=set()
    for ex in ds:
        ctx=ex['context'];key=hashlib.sha256(ctx.encode()).hexdigest();q=ex['question']
        if key in seen or tuple(normalize(q)) in oldq or any(len(s)>40 and s in ctx for s in old):continue
        answers=ex['answers']['text']
        if not answers:continue
        start=int(ex['answers']['answer_start'][0]);left=max(0,start-125);right=min(len(ctx),start+len(answers[0])+125)
        prompt='Answer using the passage. Passage: '+ctx[left:right]+'\nQuestion: '+q+'\nAnswer briefly.'
        r=chat_row(prompt,answers[0],'qa',answers)
        if r is None or len(r['ids'])>=129:continue
        qa.append(r);seen.add(key)
        if len(qa)>=64:break
    assert len(qa)==64
    # Fresh synthetic assignments, exclude every fact-set used in either training or older evaluations.
    def factkey(r):return tuple(sorted(re.findall(r'(\w+) has (\w+) (\w+)[.]',r['prompt'])))
    blocked={factkey(r) for r in train+held+pairs if r['kind'] in ('retrieval','matched','swap')}
    rng=random.Random(615828)
    names=['Mira','Arun','Nina','Leo','Tara','Sam','Maya','Ravi','Lina','Noah','Anya','Omar','Iris','Rosa','Kiran','Zara']
    domains=[('color',['red','blue','green','yellow','orange','purple','white','black']),('object',['book','key','lamp','cup','coin','pen','bag','clock']),('city',['Delhi','Paris','Rome','Tokyo','London','Berlin','Oslo','Cairo']),('number',['12','24','31','45','53','67','72','89'])]
    ret=[]
    while len(ret)<96:
        a,values=rng.choice(domains);ns=rng.sample(names,4);vs=rng.sample(values,4);i=rng.randrange(4)
        fs=list(zip(ns,[a]*4,vs));key=tuple(sorted(fs))
        if key in blocked:continue
        facts=' '.join(f'{n} has {at} {v}.' for n,at,v in fs)
        prompt=f'Read these facts: {facts} Which {a} belongs to {ns[i]}? Reply only with the value.'
        r=chat_row(prompt,vs[i],'retrieval')
        if r is None:continue
        blocked.add(key);ret.append(r)
    emit('fresh_benchmark_ready',qa=len(qa),retrieval=len(ret),seed=615828)
    return qa+ret
def evidence_batch(model,batch,dev):
    rows=[];queries=[];mask=[]
    for i,r in enumerate(batch):
        if not r.get('evidence'):continue
        valid=r['evidence']
        assert max(valid)<r['start']
        rows.append(i);queries.append(r['start'])
        v=[False]*128
        for j in valid:v[j]=True
        mask.append(v)
    assert rows
    return torch.tensor(rows,device=dev),torch.tensor(queries,device=dev),torch.tensor(mask,device=dev,dtype=torch.bool)

def variant(device,mode,state,train,held,fine,val,pairs,fresh):
    dev=torch.device('cuda',device);torch.cuda.set_device(dev)
    from model_evidence import Pixel2 as EvidencePixel
    model=EvidencePixel().to(dev);model.load_state_dict(state,strict=True);model.fast_head=True
    head=model.blocks[-1];assert head.attn
    head.evidence_spec=None
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)
    evalrows=held+val
    context=[r for r in held if r['kind'] in ('qa','retrieval','matched','swap')]
    emit('variant_baseline',variant=mode,metrics=first_token(model,context,dev))
    pools=[[r for r in train if r['kind'] in ('story','instruction')],[r for r in train if r['kind']=='qa' and r.get('evidence')]]
    assert len(pools[1])>=1200
    assert all(r.get('evidence') for r in pairs)
    start=time.monotonic();updates=0;skips=0;supervised=0
    for i in range(800):
        if remaining()<360:break
        raw=[fine[(i*4+j)%len(fine)] for j in range(4)]
        replay=[pools[0][(i*2+j)%len(pools[0])] for j in range(2)]
        qa=[pools[1][(i*2+j)%len(pools[1])] for j in range(2)]
        ret=[pairs[(i*2+j)%len(pairs)] for j in range(2)]
        batch=raw+replay+qa+ret
        x,y,m,_=pack(batch,dev);model.train()
        opt.zero_grad(set_to_none=True)
        ix=torch.tensor([r['start'] for r in qa+ret],device=dev)
        rr=torch.arange(6,10,device=dev)
        candidates=torch.tensor([r['candidates'] for r in ret],device=dev)
        targets=torch.tensor([r['candidate_target'] for r in ret],device=dev)
        with torch.autocast('cuda',dtype=torch.float16):
            def objective(z):
                def ce(a,b):return F.cross_entropy(z[a:b][m[a:b]].float(),y[a:b][m[a:b]])
                raw_loss=.4*ce(0,4)+.2*ce(4,6)
                answer_loss=.2*ce(6,8)+.2*ce(8,10)
                first=z[rr,ix].float()
                first_ce=F.cross_entropy(first,y[rr,ix])
                candidate_ce=F.cross_entropy(first[2:].gather(1,candidates),targets)
                return raw_loss+.5*answer_loss+.15*first_ce+.05*candidate_ce
            head.evidence_spec=evidence_batch(model,batch,dev)
            zf,af=model.one(x,False);ef=head.evidence_loss
            zp,ap=model.one(x,True);ep=head.evidence_loss
            head.evidence_spec=None;head.evidence_loss=None
            assert ef is not None and ep is not None
            evidence=.45*ef+.55*ep
            loss=nested_loss(((zf,af),(zp,ap)),objective)
            if mode=='evidence-supervised':loss=loss+.10*evidence
        if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
        scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm):
            scaler.update(new_scale=max(1.,scaler.get_scale()/2));skips+=1;continue
        scaler.step(opt);scaler.update();updates+=1;supervised+=int(m.sum())
        if updates%100==0:emit('update',variant=mode,updates=updates,loss=float(loss),evidence_nll=float(evidence.detach()),grad=float(norm),skips=skips,supervised=supervised)
    assert updates>=300
    model.eval()
    ft=first_token(model,context,dev)
    gen=evaluate(model,evalrows,dev,generate=True)
    fresh_ft=first_token(model,fresh,dev)
    fresh_gen=evaluate(model,fresh,dev,generate=True)
    # Report both individual counterfactual responses and pair-level consistency.
    for k,v in gen.items():
        a=[r for r in v['samples'] if r['kind']=='matched']
        b=[r for r in v['samples'] if r['kind']=='swap']
        v['pair_exact']=sum(x['exact'] and y['exact'] for x,y in zip(a,b))
        v['pair_n']=min(len(a),len(b))
    report=summarize(gen)
    emit('variant_complete',variant=mode,updates=updates,skips=skips,supervised_tokens=supervised,seconds=time.monotonic()-start,first_token=ft,generation=report,fresh_first_token=fresh_ft,fresh_generation=summarize(fresh_gen))
    (ROOT/(mode+'-samples.json')).write_text(json.dumps(dict(legacy=gen,fresh=fresh_gen),indent=2))
    out=ROOT/(mode+'-candidate.pt')
    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},parent_sha=PARENT_SHA,objective=mode,updates=updates,architecture_sha=digest(modelpy)),out)
    emit('candidate_saved',variant=mode,sha=digest(out))
    return dict(variant=mode,updates=updates,skips=skips,first_token=ft,generation=report,fresh_first_token=fresh_ft,fresh_generation=summarize(fresh_gen))
def main():
    global REV
    emit('start',gpus=[torch.cuda.get_device_name(i) for i in range(2)],production_restart=False)
    evidence_model()
    p,dp=remote_parent()
    original=torch.load(p,map_location='cpu',weights_only=False);assert original['step']==9437
    state=original['model'];data=json.loads(dp.read_text());train=data['train'];held=data['held']
    held=held+matched_tests(held);pairs=counterfactual_train(train,held)
    # Preserve pairs atomically; no unmatched rows after annotation.
    annotated=[]
    for i in range(0,len(pairs),2):
        a=annotate(pairs[i:i+2])
        if len(a)==2:annotated.extend(a)
    pairs=annotated;assert len(pairs)>=1600
    qa_annotated=annotate([r for r in train if r['kind']=='qa'])
    assert len(qa_annotated)>=1200
    train=[r for r in train if r['kind']!='qa']+qa_annotated
    fresh=fresh_benchmark(train,held,pairs)
    emit('evidence_annotation_ready',qa=len(qa_annotated),retrieval_pairs=len(pairs)//2)
    REV=REV_DATA
    s=copy.deepcopy(original['dataset_cursor']);s['pending']=copy.deepcopy(original['pending_data'])
    st=Stream(tok,state=s);rows=st.take(3200)
    fine=[dict(ids=r.tolist(),start=0,prefix=r[:24].tolist(),kind='fineweb',answer='',answers=[],prompt='') for r in rows]
    vr=Stream(tok,split='validation').take(32)
    val=[dict(ids=r.tolist(),start=0,prefix=r[:24].tolist(),kind='fineweb',answer='',answers=[],prompt='') for r in vr]
    del original
    emit('data_ready',train=len(train),held=len(held),fineweb_train=len(fine),fineweb_held=len(val),counterfactual_rows=len(pairs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futures=[ex.submit(variant,i,m,state,train,held,fine,val,pairs,fresh) for i,m in enumerate(('answer-focused','evidence-supervised'))]
        results=[f.result() for f in futures]
    emit('complete',matched_updates=results[0]['updates']==results[1]['updates'] and not any(x['skips'] for x in results),remote_parent_verified=True,variants=results,production_ready=False,notes='Both arms use V6 answer-focused CE and identical annotated examples from V4. Experimental arm adds training-only 0.10 evidence attention NLL on final-layer heads 0 and 4. Gold spans never used at generation. Fresh benchmark separate; candidate-only weights, no production restart.')
    shutil.rmtree(ROOT/'remote-parent',ignore_errors=True)
try:main()
except Exception as e:
    emit('fatal',error=repr(e),trace=traceback.format_exc());raise
