"""Matched short diagnostic, not a production promotion gate.
Two independent T4 arms, same full-state checkpoint, 100 successful updates,
old CE recipe vs seven equal domain-mean CE weights. No production uploads.
"""
import os,sys,time,json,hashlib,math,random,struct,datetime,re,copy,shutil,subprocess,gc,signal,traceback,urllib.request,concurrent.futures
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from datasets import load_dataset
from huggingface_hub import HfApi
ROOT=Path('/kaggle/working/pixel2-balanced-smoke');ROOT.mkdir(exist_ok=True)
CODE_REV='52e51624dfa26ac2299ef0ee47550770c2f5fca7'
PARENT='2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952'
STEP=11886
START=time.monotonic()
DEADLINE=float(os.environ.get('PIXEL_SMOKE_DEADLINE',str(START+565)))
STEPS=100
DOMAINS=['fineweb','story','qa','math','science','code','reasoning']
torch.set_num_threads(1)
def remaining():return DEADLINE-time.monotonic()
def emit(stage,**kw):print(json.dumps(dict(stage=stage,elapsed_s=round(time.monotonic()-START,2),**kw),allow_nan=False),flush=True)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(name,obj):
    p=ROOT/name;p.write_text(json.dumps(obj,indent=2,allow_nan=False));return p
def bounded(cmd,t=90):
    if remaining()<5:raise TimeoutError('deadline')
    subprocess.run(cmd,check=True,timeout=min(t,max(1,int(remaining()-3))))
def fetch(rel,name):
    p=ROOT/name
    with urllib.request.urlopen('https://raw.githubusercontent.com/bala2006/pixel/'+CODE_REV+'/'+rel,timeout=20) as r:p.write_bytes(r.read())
    return p
sys.path.insert(0,str(ROOT))
def normalize(s):
    return re.sub(r'\b(a|an|the)\b',' ',re.sub(r'[^\w\s]','',s.lower())).strip().split()
tok=AutoTokenizer.from_pretrained('LiquidAI/LFM2.5-350M',revision='9921cd4d82c0e3986887aa4b376f9446729ef8a3')
stops=sorted(set([0,2,7,tok.eos_token_id,tok.pad_token_id]))
DATA='HuggingFaceFW/fineweb-edu';REV='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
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
    for kind,n in [('qa',4),('raw',3),('story',4),('instruction',3)]:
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
                if remaining()<25:break
                x=torch.tensor([r['prefix']],device=d);out=[];stopmass=None
                for step in range(12 if r['kind']=='qa' else 20):
                    with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=d.type=='cuda'):z=model.one(x,pro)[0][0,-1].float()
                    if step==0:stopmass=float(z.softmax(-1)[stops].sum())
                    t=int(z.argmax())
                    if t in stops:break
                    out.append(t);x=torch.cat([x,torch.tensor([[t]],device=d)],dim=1)
                pred=tok.decode(out,skip_special_tokens=True);words=normalize(pred);repetitive=len(words)>=4 and len(set(words))/len(words)<.4
                exact=r['kind'] in ('qa','retrieval') and bool(words) and any(words==normalize(a) for a in r['answers'])
                samples.append(dict(kind=r['kind'],prompt=r['prompt'],text=pred,reference=r['answer'][:400],stop_mass=stopmass,nonempty=bool(pred.strip()),exact=exact,repetitive=repetitive))
        qa=[x for x in samples if x['kind']=='qa'];retr=[x for x in samples if x['kind']=='retrieval'];lang=[x for x in samples if x['kind']!='retrieval']
        report[k]=dict(scores=scores,samples=samples,qa_exact=sum(x['exact'] for x in qa),qa_n=len(qa),retrieval_exact=sum(x['exact'] for x in retr),retrieval_n=len(retr),nonempty=sum(x['nonempty'] for x in lang),n=len(lang),repetitive=sum(x['repetitive'] for x in lang))
    return report


def raw_row(ids,kind):
    return dict(ids=ids,start=0,prefix=ids[:24],kind=kind,answer=tok.decode(ids[24:],skip_special_tokens=True),answers=[],prompt=tok.decode(ids[:24],skip_special_tokens=True))
def rowhash(r):return hashlib.sha256(struct.pack('<'+str(len(r['ids']))+'I',*r['ids'])).hexdigest()
def chat(prompt,answer,kind):
    p=tok.encode(tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True),add_special_tokens=False)
    if len(p)>112:return None
    full=tok.encode(tok.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':answer}],tokenize=False,add_generation_prompt=False),add_special_tokens=False)
    if full[:len(p)]!=p or len(full)>129 or len(full)<=len(p):return None
    return dict(ids=full,start=len(p)-1,prefix=p,kind=kind,answer=answer,answers=[answer],prompt=prompt)
# Source names are explicit. Resolve and persist immutable revisions before reading.
SOURCES={
 'story':('roneneldan/TinyStories',None,'train'),
 'math':('HuggingFaceTB/finemath','finemath-3plus','train'),
 'science':('allenai/peS2o','v2','train'),
 'code':('codeparrot/codeparrot-clean-train',None,'train'),
 'reasoning':('tasksource/ruletaker',None,'train'),
}
def prepare_pool(kind,blocked):
    repo,config,split=SOURCES[kind]
    api=HfApi();info=api.dataset_info(repo,timeout=20);rev=info.sha
    assert rev and len(rev)==40
    kw=dict(split=split,streaming=True,revision=rev)
    # peS2o has a legacy dataset script; use revision-pinned parquet directly.
    if kind=='science':
        names=[s.rfilename for s in info.siblings if s.rfilename.startswith('v2/train-') and s.rfilename.endswith('.parquet')]
        if names:
            ds=load_dataset('parquet',data_files={'train':['hf://datasets/'+repo+'@'+rev+'/'+n for n in sorted(names)]},split='train',streaming=True)
        else:ds=load_dataset(repo,config,**kw)
    else:ds=load_dataset(repo,config,**kw) if config else load_dataset(repo,**kw)
    train=[];dev=[];seen=set();docs=set();scanned=0;rejected=0
    # 240 unique train rows / domain suffice for 100 steps x 2-3 rows.
    # Request 320 to guarantee all balanced steps without wrapping.
    for item in ds:
        if remaining()<230:raise TimeoutError('source preparation exceeded smoke budget: '+kind)
        scanned+=1
        if kind=='code':
            # Explicit permissive-code filter, no unlicensed/unknown records.
            lic=item.get('license') or []
            if isinstance(lic,str):lic=[lic]
            if not lic or not set(str(x).lower() for x in lic).issubset({'mit','apache-2.0','bsd-2-clause','bsd-3-clause','isc','0bsd','unlicense','cc0-1.0','mit-0'}):
                rejected+=1;continue
        if kind=='reasoning':
            doc=json.dumps([item['context'],item['question'],item['label']],ensure_ascii=False)
            # Group by context so related questions stay in same split.
            key=hashlib.sha256(str(item['context']).encode()).hexdigest()
            r=chat(str(item['context'])+'\nQuestion: '+str(item['question']),str(item['label']),kind)
            rr=[r] if r else []
        else:
            doc=item.get('text') or item.get('content') or ''
            if not isinstance(doc,str) or not doc.strip():rejected+=1;continue
            key=hashlib.sha256(doc.encode()).hexdigest()
            ids=tok.encode(doc[:30000],add_special_tokens=False)+[tok.eos_token_id]
            rr=[]
            for off in range(0,len(ids)-1,129):
                seq=ids[off:off+129]
                if len(seq)>=24:rr.append(raw_row(seq,kind))
            if not rr:rejected+=1;continue
        if kind!='reasoning' and key in docs:continue
        docs.add(key)
        hold=int(key,16)%100<10
        target=dev if hold else train;limit=32 if hold else 320
        for r in rr:
            if len(target)>=limit:break
            h=rowhash(r)
            if h in seen or h in blocked:continue
            seen.add(h);r['row_sha256']=h;r['document_sha256']=key;target.append(r)
        if len(train)>=320 and len(dev)>=32:break
    assert len(train)>=320 and len(dev)>=32,(kind,len(train),len(dev),scanned,rejected)
    random.Random(11886).shuffle(train)
    manifest=dict(dataset=repo,config=config,split=split,revision=rev,license=getattr(info.card_data,'license',None) if info.card_data else None,train_rows=len(train),dev_rows=len(dev),scanned=scanned,rejected=rejected,split_rule='document/context SHA256 mod100 <10 dev; exact row hashes dedup; story excluded known prior rows only',train_hashes=[r['row_sha256'] for r in train],dev_hashes=[r['row_sha256'] for r in dev])
    emit('source_ready',domain=kind,revision=rev,train=len(train),dev=len(dev),scanned=scanned,rejected=rejected)
    return kind,train,dev,manifest
def prepare():
    # Same independently verified parent for both arms. No change to production dataset.
    remote=ROOT/'parent';remote.mkdir(exist_ok=True)
    ds='sekhar826/pixel-2-session1-ce-checkpoints/3'
    bounded(['kaggle','datasets','download','-d',ds,'-f','manifest.json','-p',str(remote),'--unzip','-o'])
    m=json.loads((remote/'manifest.json').read_text());entry=m['generations'][0]
    assert entry['sha256']==PARENT and entry['step']==STEP
    for n in (entry['file'],entry['file']+'.sha256'):
        bounded(['kaggle','datasets','download','-d',ds,'-f',n,'-p',str(remote),'--unzip','-o'])
    p=remote/entry['file'];assert digest(p)==PARENT and (remote/(entry['file']+'.sha256')).read_text().strip()==PARENT
    emit('parent_verified',step=STEP,sha256=PARENT,bytes=p.stat().st_size)
    # Retrieve the exact legacy data spec.
    name='data.json';found=list(Path('/kaggle/input').rglob(name))
    if len(found)!=1:
        dp=ROOT/'legacy';dp.mkdir(exist_ok=True)
        bounded(['kaggle','kernels','output','sekhar826/pixel-2-unified-foundation-recovery-v4','-p',str(dp),'--file-pattern',r'.*data\.json$'])
        found=list(dp.rglob(name))
    assert len(found)==1
    spec=json.loads(found[0].read_text())
    ck=torch.load(p,map_location='cpu',weights_only=False)
    assert ck['step']==STEP and ck['identity']['data_sha']==digest(found[0])
    base_idx=ck['metrics']['mixed_index'];s=copy.deepcopy(ck['dataset_cursor']);s['pending']=copy.deepcopy(ck['pending_data'])
    del ck;gc.collect()
    held=spec['held'];story=[r for r in spec['train'] if r['kind']=='story'];qa=[r for r in spec['train'] if r['kind']=='qa']
    random.Random(42).shuffle(story);random.Random(43).shuffle(qa)
    blocked={rowhash(r) for r in story+held}
    # Prepare fresh domains in parallel while retrieving exact continuation FineWeb.
    def fine():
        st=Stream(tok,state=s);r=st.take(STEPS*12)
        val=Stream(tok,split='validation').take(32)
        return [raw_row(z.tolist(),'fineweb') for z in r],[raw_row(z.tolist(),'fineweb') for z in val]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        ff=ex.submit(fine);fs=[ex.submit(prepare_pool,k,blocked) for k in SOURCES]
        fine_train,fine_dev=ff.result()
        new=[f.result() for f in fs]
    train={'fineweb':fine_train,'story_legacy':story,'qa':qa};manifest={'fineweb':{'revision':REV_DATA if 'REV_DATA' in globals() else '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9','cursor_sha256':hashlib.sha256(json.dumps(s,sort_keys=True,default=str).encode()).hexdigest()},'qa':{'source':'legacy pinned V4 SQuAD pool','data_sha256':digest(found[0])},'legacy_story':{'source':'legacy V4 story pool','data_sha256':digest(found[0])}}
    # Larger common legacy holdout + fresh story / new domain probes. Keep fresh story separate.
    evalrows=[]
    for kind,n in [('story',32),('raw',16),('qa',16),('instruction',16)]:evalrows += [r for r in held if r['kind']==kind][:n]
    evalrows+=fine_dev
    for kind,tr,dev,mf in new:
        train[kind]=tr;manifest[kind]=mf
        for r in dev:
            r=dict(r);r['kind']='story_fresh' if kind=='story' else kind;evalrows.append(r)
    write('data-manifest.json',manifest);write('prepared.json',dict(train=train,held=evalrows,base_index=base_idx))
    emit('data_ready',counts={k:len(v) for k,v in train.items()},held=len(evalrows),parent=str(p.name))
    return p
def arm(which,p):
    from model import Pixel2
    from losses import nested_loss
    device=0 if which=='control' else 1;d=torch.device('cuda',device);torch.cuda.set_device(d)
    torch.manual_seed(11886);random.seed(11886)
    data=json.loads((ROOT/'prepared.json').read_text());train=data['train'];held=data['held'];idx=data['base_index']
    ck=torch.load(p,map_location='cpu',weights_only=False)
    model=Pixel2().to(d);model.load_state_dict(ck['model'],strict=True);model.fast_head=True
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True);opt.load_state_dict(ck['optimizer'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40));scheduler.load_state_dict(ck['scheduler'])
    scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000);scaler.load_state_dict(ck['scaler'])
    del ck;gc.collect()
    def report(tag):
        q=evaluate(model,held,d,generate=True)
        write(which+'-'+tag+'.json',q)
        emit('evaluation',arm=which,tag=tag,metrics={k:{'scores':v['scores'],'qa_exact':v['qa_exact'],'qa_n':v['qa_n'],'nonempty':v['nonempty'],'repetitive':v['repetitive']} for k,v in q.items()})
        return q
    baseline=report('baseline');counts={k:0 for k in DOMAINS};tokens={k:0 for k in DOMAINS};pos={k:0 for k in DOMAINS};records=[];retries=0;start=time.monotonic()
    with (ROOT/(which+'-samples.jsonl')).open('w') as ledger:
        for i in range(STEPS):
            if remaining()<75:raise TimeoutError('insufficient time for matched updates and final evaluation')
            if which=='control':
                kinds=['fineweb','story','qa'];weights=[.75,.15,.10]
                rows=train['fineweb'][i*12:(i+1)*12]+[train['story_legacy'][((idx+i)*6+j)%len(train['story_legacy'])] for j in range(3)]+[train['qa'][((idx+i)*2)%len(train['qa'])]]
            else:
                kinds=DOMAINS;weights=[1/7]*7;rows=[]
                for j,k in enumerate(kinds):
                    n=2+int(j in ((2*i)%7,(2*i+1)%7))
                    for _ in range(n):
                        if k=='qa':r=train[k][(idx*2+pos[k])%len(train[k])]
                        else:r=train[k][pos[k]]
                        rows.append(r);pos[k]+=1
            assert len(rows)==16
            random.Random(731827+2*(idx+i)).shuffle(rows)
            x,y,m,_=pack(rows,d);groups=[torch.tensor([j for j,r in enumerate(rows) if r['kind']==k],device=d) for k in kinds]
            assert all(len(g)>0 for g in groups)
            model.train()
            for attempt in range(4):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    def objective(z):
                        return sum(weight*F.cross_entropy(z.index_select(0,g)[m.index_select(0,g)].float(),y.index_select(0,g)[m.index_select(0,g)]) for g,weight in zip(groups,weights))
                    loss=nested_loss(model(x),objective)
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):
                    scaler.update(new_scale=max(1.,scaler.get_scale()/2));retries+=1;continue
                scaler.step(opt);scaler.update()
                if scaler.get_scale()>8192:
                    state=scaler.state_dict();state['scale']=8192.;scaler.load_state_dict(state)
                scheduler.step();break
            else:raise FloatingPointError('retry limit')
            for r in rows:counts[r['kind']]+=1;tokens[r['kind']]+=len(r['ids'])-1-r['start']
            row=dict(arm=which,update=i+1,loss=float(loss.detach()),grad=float(norm),lr=scheduler.get_last_lr()[0],scale=scaler.get_scale(),retries=retries,tokens=sum(tokens.values()),elapsed_s=time.monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved(d)/2**30)
            records.append(row);ledger.write(json.dumps(dict(update=i+1,rows=[dict(kind=r['kind'],row_sha256=rowhash(r),ids=r['ids'],label_start=r['start']) for r in rows],metrics=row))+'\n');ledger.flush()
            if (i+1)%10==0:emit('update',**row)
    final=report('final')
    # Correct quality gate: additive CE delta exactly equals log(PPL ratio).
    # Development probes only: no final evaluation or long-run guarantee.
    gate={k:{name:final[k]['scores'][name]['ce']-baseline[k]['scores'][name]['ce'] for name in baseline[k]['scores']} for k in baseline}
    retain=all(v['story']<=math.log(1.30) and v['story_fresh']<=math.log(1.30) and v['fineweb']<=math.log(1.20) for v in gate.values())
    write(which+'-metrics.json',dict(updates=STEPS,rows=counts,supervised_tokens=tokens,retries=retries,history=records,ce_deltas=gate,retention_gate=retain,seconds=time.monotonic()-start))
    emit('arm_complete',arm=which,updates=STEPS,rows=counts,supervised_tokens=tokens,ce_deltas=gate,retention_gate=retain)
def kill_group(p):
    # Kill even after the leader exits; descendants may have inherited output handles.
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    end=time.monotonic()+3
    while p.poll() is None and time.monotonic()<end:time.sleep(.1)
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    try:p.wait(timeout=3)
    except subprocess.TimeoutExpired:raise RuntimeError('process group did not terminate')
def supervise(jobs,deadline,stall=120):
    # Regular files instead of blocking PIPE iteration; independently poll process
    # state, enforce hard deadline and heartbeat timeout. Always reap group.
    try:
        while jobs:
            if time.monotonic()>=deadline:raise TimeoutError('hard watchdog deadline')
            for k in list(jobs):
                p,path,offset,last=jobs[k]
                with path.open('r',errors='replace') as f:
                    f.seek(offset);chunk=f.read();offset=f.tell()
                if chunk:
                    print(chunk,end='',flush=True);last=time.monotonic()
                code=p.poll()
                if code is not None:
                    kill_group(p);emit('worker_exit',arm=k,returncode=code)
                    del jobs[k]
                    if code!=0:raise RuntimeError(k+' worker failed: '+str(code))
                elif time.monotonic()-last>stall:raise TimeoutError(k+' heartbeat timeout')
                else:jobs[k]=(p,path,offset,last)
            if jobs:time.sleep(.25)
    finally:
        for p,_,_,_ in jobs.values():kill_group(p)
def main():
    def on_term(signum,frame):raise TimeoutError('launcher termination requested')
    signal.signal(signal.SIGTERM,on_term)
    # Real regression self-test: failure must kill a group whose child keeps running.
    fp=ROOT/'watchdog-selftest.log'
    with fp.open('w') as out:
        p=subprocess.Popen([sys.executable,'-c','import subprocess,sys,time;subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]);sys.exit(7)'],stdout=out,stderr=out,start_new_session=True)
    t=time.monotonic()
    try:supervise({'injected':(p,fp,0,t)},t+10,5)
    except RuntimeError as e:assert 'worker failed: 7' in str(e)
    else:raise AssertionError('injected failure not detected')
    emit('watchdog_selftest_pass',seconds=time.monotonic()-t)
    fetch('src/pixel2/model.py','model.py');assert digest(ROOT/'model.py')=='a830764879fd51d28c59e1fa44469c6261637e690dfa82db35c0664634dd0eb3'
    fetch('src/pixel2/losses.py','losses.py')
    assert torch.cuda.device_count()==2
    p=prepare();assert remaining()>180,'not enough smoke time after data preparation'
    jobs={};env=dict(os.environ,PIXEL_SMOKE_DEADLINE=str(DEADLINE),OMP_NUM_THREADS='1')
    for k in ['control','balanced']:
        path=ROOT/(k+'-execution.log.txt')
        with path.open('w') as out:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'smoke.py'),'--arm',k,str(p)],stdout=out,stderr=out,env=env,start_new_session=True)
        jobs[k]=(proc,path,0,time.monotonic())
    supervise(jobs,DEADLINE-8)
    c=json.loads((ROOT/'control-metrics.json').read_text());b=json.loads((ROOT/'balanced-metrics.json').read_text())
    assert c['updates']==b['updates']==STEPS
    result=dict(parent_sha256=PARENT,step=STEP,matched_updates=STEPS,control=c,balanced=b,production_authorized=False,notes='Single-GPU independent arms, same parent and optimizer, equal updates not equal supervised tokens; combined mixture intervention not isolated; no production dataset writes; no long-run stability claim.')
    write('result.json',result);emit('complete',matched_updates=STEPS,control_retention=c['retention_gate'],balanced_retention=b['retention_gate'],production_authorized=False)
    shutil.rmtree(ROOT/'parent',ignore_errors=True)
if __name__=='__main__':
    try:
        if len(sys.argv)>1 and sys.argv[1]=='--arm':arm(sys.argv[2],Path(sys.argv[3]))
        else:main()
    except Exception as e:
        emit('fatal',error=repr(e),trace=traceback.format_exc());raise
