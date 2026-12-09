"""Balanced-only two-GPU DDP smoke. No production uploads or promotion."""
import os,sys,time,json,hashlib,math,random,struct,datetime,re,copy,shutil,subprocess,gc,signal,traceback,urllib.request,concurrent.futures
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import gzip, psutil
import torch.nn.functional as F
from transformers import AutoTokenizer
from datasets import load_dataset
from huggingface_hub import HfApi
ROOT=Path('/kaggle/working/pixel2-balanced-ddp-smoke');ROOT.mkdir(exist_ok=True)
CODE_REV='52e51624dfa26ac2299ef0ee47550770c2f5fca7'
PARENT='2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952'
STEP=11886
START=time.monotonic()
DEADLINE=float(os.environ.get('PIXEL_SMOKE_DEADLINE',str(START+565)))
STEPS=100
POOL=512
DOMAINS=['fineweb','story','qa','math','science','code','reasoning']
torch.set_num_threads(1)
def remaining():return DEADLINE-time.monotonic()
def event_record(stage,**kw):
    # Distinguish worker-lifetime timestamp from training-loop elapsed_s.
    record=dict(kw)
    record['stage']=stage
    record['worker_elapsed_s']=round(time.monotonic()-START,2)
    record.setdefault('elapsed_s',record['worker_elapsed_s'])
    return record
def emit(stage,**kw):print(json.dumps(event_record(stage,**kw),allow_nan=False),flush=True)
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
    api=HfApi();pins={'story':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','math':'e92b25a616738fe95dc186b64dfb19f9c8525594','code':'3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4','reasoning':'a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f','science':'214d71ee91966ed493468c6a2d4fa3dbc8d63d8b'};rev=pins[kind];info=api.dataset_info(repo,revision=rev,timeout=20);assert info.sha==rev
    assert rev and len(rev)==40
    kw=dict(split=split,streaming=True,revision=rev)
    # Stream the actual pinned JSON.gz shard, never execute the legacy dataset script.
    if kind=='science':
        names=sorted(s.rfilename for s in info.siblings if s.rfilename.startswith('data/v2/train-') and s.rfilename.endswith('.json.gz'))
        assert names and names[0]=='data/v2/train-00000-of-00020.json.gz',names[:3]
        def science_rows():
            url='https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+names[0]
            with urllib.request.urlopen(url,timeout=25) as response, gzip.GzipFile(fileobj=response) as gz:
                for line in gz:
                    yield json.loads(line)
        ds=science_rows()
    else:ds=load_dataset(repo,config,**kw) if config else load_dataset(repo,**kw)
    train=[];dev=[];seen=set();docs=set();scanned=0;rejected=0
    # 240 unique train rows / domain suffice for 100 steps x 2-3 rows.
    # Request 320 to guarantee all balanced steps without wrapping.
    for item in ds:
        if remaining()<200:raise TimeoutError('source preparation exceeded smoke budget: '+kind)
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
        target=dev if hold else train;limit=32 if hold else POOL
        for r in rr:
            if len(target)>=limit:break
            h=rowhash(r)
            if h in seen or h in blocked:continue
            seen.add(h);r['row_sha256']=h;r['document_sha256']=key;target.append(r)
        if len(train)>=POOL and len(dev)>=32:break
    assert len(train)>=POOL and len(dev)>=32,(kind,len(train),len(dev),scanned,rejected)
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
        st=Stream(tok,state=s);r=st.take(POOL)
        val=Stream(tok,split='validation').take(32)
        return [raw_row(z.tolist(),'fineweb') for z in r],[raw_row(z.tolist(),'fineweb') for z in val]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        ff=ex.submit(fine);fs=[ex.submit(prepare_pool,k,blocked) for k in SOURCES]
        fine_train,fine_dev=ff.result()
        new=[f.result() for f in fs]
    train={'fineweb':fine_train,'qa':qa};manifest={'fineweb':{'revision':REV_DATA if 'REV_DATA' in globals() else '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9','cursor_sha256':hashlib.sha256(json.dumps(s,sort_keys=True,default=str).encode()).hexdigest()},'qa':{'source':'legacy pinned V4 SQuAD pool','data_sha256':digest(found[0])},'legacy_story':{'source':'legacy V4 story pool','data_sha256':digest(found[0])}}
    # Larger common legacy holdout + fresh story / new domain probes. Keep fresh story separate.
    evalrows=[]
    for kind,n in [('story',32),('raw',16),('qa',16),('instruction',16)]:evalrows += [r for r in held if r['kind']==kind][:n]
    evalrows+=fine_dev
    for kind,tr,dev,mf in new:
        train[kind]=tr;manifest[kind]=mf
        for r in dev:
            r=dict(r);r['kind']='story_fresh' if kind=='story' else kind;evalrows.append(r)
    # Cross-rank rows are unique; remove any exact collisions across domains
    # and train/dev pools before training. SQuAD is legacy replay, not fresh data.
    held_hashes={rowhash(r) for r in evalrows};seen=set();required={k:0 for k in DOMAINS}
    for i in range(STEPS):
        for rank in (0,1):
            for j,k in enumerate(DOMAINS):required[k]+=2+int(j in ((4*i+2*rank)%7,(4*i+2*rank+1)%7))
    for k in DOMAINS:
        out=[]
        if k=='qa':
            start=(base_idx*2)%len(train[k]);train[k]=train[k][start:]+train[k][:start]
        for r in train[k]:
            h=rowhash(r)
            if h in held_hashes or h in seen:continue
            seen.add(h);out.append(r)
        assert len(out)>=required[k],(k,len(out),required[k])
        train[k]=out
        manifest[k]['selected_train_hashes']=[rowhash(r) for r in out[:required[k]]]
    write('data-manifest.json',manifest);write('prepared.json',dict(train=train,held=evalrows,base_index=base_idx,required=required))
    emit('data_ready',counts={k:len(v) for k,v in train.items()},held=len(evalrows),parent=str(p.name))
    return p

def ddp_worker(parent):
    from model import Pixel2
    from losses import nested_loss
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);d=torch.device('cuda',rank)
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))
    assert dist.get_world_size()==2
    def log(stage,**kw):
        if rank==0:emit(stage,**kw)
    data=json.loads((ROOT/'prepared.json').read_text());train=data['train'];held=data['held'];idx=data['base_index']
    original=torch.load(parent,map_location='cpu',weights_only=False)
    assert original['step']==STEP
    model=Pixel2().to(d);model.load_state_dict(original['model'],strict=True);model.fast_head=True
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True);opt.load_state_dict(original['optimizer'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40));scheduler.load_state_dict(original['scheduler'])
    scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000);scaler.load_state_dict(original['scaler'])
    rs=original['rank_states'][rank];torch.set_rng_state(rs['cpu']);torch.cuda.set_rng_state(rs['cuda'],d);random.setstate(rs['python'])
    base_total=original['total_tokens'];del original;gc.collect()
    ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
    def gather(obj):
        vals=[None,None];dist.all_gather_object(vals,obj);return vals
    def quality(tag):
        local=evaluate(model,held,d,generate=True,modes=(bool(rank),))
        a,b=gather(local);q={**a,**b}
        if rank==0:
            write(tag+'-evaluation.json',q)
            emit('evaluation',tag=tag,metrics={k:{a:v for a,v in m.items() if a!='samples'} for k,m in q.items()})
        return q
    def check_sync():
        # Hash ALL model parameters, not a selected embedding.
        h=hashlib.sha256()
        for v in model.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
        hh=gather(h.hexdigest());assert hh[0]==hh[1],hh
        return hh[0]
    log('ddp_ready',world_size=2,batch_per_rank=16,global_batch=32,sequence=128,weights={k:1/7 for k in DOMAINS},optimizer_reset=False,parent_step=STEP)
    baseline=quality('baseline')
    pos={k:0 for k in DOMAINS};counts={k:0 for k in DOMAINS};tokens={k:0 for k in DOMAINS};retries=0;records=[];start=time.monotonic()
    def batch_at(i,positions):
        # Every rank computes identical global cursor progression and selects disjoint rows.
        result=None
        for rr in (0,1):
            rows=[]
            for j,k in enumerate(DOMAINS):
                n=2+int(j in ((4*i+2*rr)%7,(4*i+2*rr+1)%7))
                rows.extend(train[k][positions[k]:positions[k]+n]);positions[k]+=n
            assert len(rows)==16
            if rr==rank:
                random.Random(731827+2*(idx+i)+rr).shuffle(rows);result=rows
        return result
    def update(rows,inject=False):
        x,y,m,_=pack(rows,d)
        groups=[torch.tensor([j for j,r in enumerate(rows) if r['kind']==k],device=d) for k in DOMAINS]
        assert all(len(g)>0 for g in groups)
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            def objective(z):
                return sum(F.cross_entropy(z.index_select(0,g)[m.index_select(0,g)].float(),y.index_select(0,g)[m.index_select(0,g)]) for g in groups)/7
            loss=nested_loss(ddp(x),objective)
        bad=(~torch.isfinite(loss)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
        if bad.item():raise FloatingPointError('nonfinite loss')
        scaler.scale(loss).backward()
        if inject and rank==0:next(v for v in model.parameters() if v.grad is not None).grad.reshape(-1)[0]=float('inf')
        scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)
        if bad.item():
            opt.zero_grad(set_to_none=True);scaler.update(new_scale=max(1.,scaler.get_scale()/2));return None
        scaler.step(opt);scaler.update()
        if scaler.get_scale()>8192:
            state=scaler.state_dict();state['scale']=8192.;scaler.load_state_dict(state)
        scheduler.step()
        mean=loss.detach().float().clone();dist.all_reduce(mean)
        return float(mean/2),float(norm)
    with (ROOT/f'samples-rank{rank}.jsonl').open('w') as ledger:
        for i in range(STEPS):
            if remaining()<105:raise TimeoutError('insufficient time for updates, final evaluation and checkpoint')
            rows=batch_at(i,pos);hashes=[rowhash(r) for r in rows]
            pair=gather(hashes);assert not set(pair[0])&set(pair[1]),'cross-rank row collision'
            if i==0:
                old=scaler.get_scale();before=model.emb.weight.detach().clone()
                assert update(rows,True) is None and torch.equal(before,model.emb.weight) and scaler.get_scale()==max(1.,old/2)
                del before;log('injected_overflow_pass',same_batch=True,scale=scaler.get_scale())
            for attempt in range(4):
                r=update(rows)
                if r is not None:break
                retries+=1
            if r is None:raise FloatingPointError('retry limit')
            for row in rows:counts[row['kind']]+=1;tokens[row['kind']]+=len(row['ids'])-1-row['start']
            global_tokens=sum(sum(x.values()) for x in gather(tokens))
            memory=gather(dict(rank=rank,allocated_gib=torch.cuda.memory_allocated(d)/2**30,reserved_gib=torch.cuda.max_memory_reserved(d)/2**30,rss_gib=psutil.Process().memory_info().rss/2**30))
            row=dict(update=i+1,step=STEP+i+1,loss=r[0],grad=r[1],lr=scheduler.get_last_lr()[0],scale=scaler.get_scale(),natural_retries=retries,global_supervised_tokens=global_tokens,elapsed_s=time.monotonic()-start,memory=memory)
            records.append(row);ledger.write(json.dumps(dict(update=i+1,rank=rank,rows=[dict(kind=t['kind'],row_sha256=rowhash(t),ids=t['ids'],label_start=t['start']) for t in rows],metrics=row))+'\n');ledger.flush()
            if (i+1)%10==0:
                if rank==0:
                    try:row['gpus']=subprocess.run(['nvidia-smi','--query-gpu=index,temperature.gpu,utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True).stdout.splitlines()
                    except Exception:row['gpus']=[]
                log('update',**row)
    elapsed=time.monotonic()-start
    final=quality('final')
    deltas={k:{n:final[k]['scores'][n]['ce']-baseline[k]['scores'][n]['ce'] for n in baseline[k]['scores']} for k in baseline}
    failures=[]
    for k,v in deltas.items():
        for domain,ratio in [('story',1.30),('story_fresh',1.30),('fineweb',1.20)]:
            if not math.isfinite(v[domain]) or v[domain]>math.log(ratio):failures.append(dict(mode=k,domain=domain,delta_ce=v[domain],ppl_ratio=math.exp(v[domain]),limit=ratio))
        if final[k]['n']!=baseline[k]['n'] or final[k]['nonempty']<max(10,baseline[k]['nonempty']-2) or final[k]['repetitive']>max(4,baseline[k]['repetitive']+2):failures.append(dict(mode=k,reason='generation coverage/repetition'))
    synced=check_sync();log('all_model_weights_sync_pass',sha256=synced)
    per_rank=gather(dict(rank=rank,rows=counts,supervised_tokens=tokens,rng={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(d),'python':random.getstate()}))
    total=sum(sum(v['supervised_tokens'].values()) for v in per_rank)
    if rank==0:
        cp=ROOT/'smoke-checkpoint.pt';tmp=cp.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rank_states=[v['rng'] for v in per_rank],step=STEP+STEPS,total_tokens=base_total+total,pool_positions=pos,prepared_sha256=digest(ROOT/'prepared.json'),data_manifest_sha256=digest(ROOT/'data-manifest.json'),parent_sha256=PARENT,smoke_only=True),tmp)
        os.replace(tmp,cp);sha=digest(cp);(ROOT/'smoke-checkpoint.pt.sha256').write_text(sha+'\n')
        saved=torch.load(cp,map_location='cpu',weights_only=False)
        assert saved['step']==STEP+STEPS and saved['pool_positions']==pos and saved['scheduler']==scheduler.state_dict() and saved['scaler']==scaler.state_dict()
        hh=hashlib.sha256()
        for v in saved['model'].values():hh.update(v.contiguous().numpy().tobytes())
        assert hh.hexdigest()==synced;del saved
        emit('local_checkpoint_verified',sha256=sha,bytes=cp.stat().st_size,step=STEP+STEPS,scope='local deserialization and all model bytes; no independent fresh-process replay or remote publication')
        for v in per_rank:v.pop('rng')
        report=dict(parent_sha256=PARENT,step=STEP+STEPS,updates=STEPS,rank_counts=per_rank,global_supervised_tokens=total,training_seconds=elapsed,tokens_per_second=total/elapsed,natural_retries=retries,injected_retry=1,ce_deltas=deltas,quality_failures=failures,retention_gate=not failures,model_sync_sha256=synced,local_checkpoint_sha256=sha,history=records,production_authorized=False,notes='Balanced-only DDP smoke. Fixed small prepared pools, not production streaming. No control arm; no claim of long-run retention or causal superiority.')
        write('result.json',report);emit('complete',updates=STEPS,step=STEP+STEPS,global_supervised_tokens=total,tokens_per_second=total/elapsed,quality_failures=failures,retention_gate=not failures,production_authorized=False)
    dist.barrier()
    dist.destroy_process_group()
    emit('rank_clean_exit',rank=rank)

def prepare_main():
    # CPU-only regression of the actual logger before loading the checkpoint.
    event=event_record('update',elapsed_s=12.5,update=10,step=STEP+10)
    assert event['elapsed_s']==12.5 and event['update']==10 and event['stage']=='update'
    assert 'worker_elapsed_s' in event and json.loads(json.dumps(event,allow_nan=False))==event
    emit('telemetry_selftest_pass',elapsed_s=12.5,update=10)
    fetch('src/pixel2/model.py','model.py');assert digest(ROOT/'model.py')=='a830764879fd51d28c59e1fa44469c6261637e690dfa82db35c0664634dd0eb3'
    fetch('src/pixel2/losses.py','losses.py')
    p=prepare();write('parent-path.json',{'path':str(p)})
    emit('preparation_complete',parent=str(p),remaining_s=remaining())
if __name__=='__main__':
    try:
        if sys.argv[1]=='--prepare':prepare_main()
        elif sys.argv[1]=='--ddp':ddp_worker(Path(sys.argv[2]))
        else:raise ValueError('invalid mode')
    except BaseException as e:
        emit('fatal',error=repr(e),trace=traceback.format_exc());sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
