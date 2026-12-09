import os,sys,time,json,hashlib,subprocess,shutil,urllib.request,threading,concurrent.futures,traceback,random,math
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
T0=time.monotonic()
DEADLINE=T0+1140
ROOT=Path('/kaggle/working/recovery-v4');ROOT.mkdir(exist_ok=True)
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
WORKER="import os,sys,time,json,hashlib,math,random,struct,datetime,re,copy\nfrom pathlib import Path\nimport torch\nimport torch.nn.functional as F\nimport torch.distributed as dist\nfrom torch.nn.parallel import DistributedDataParallel as DDP\nfrom transformers import AutoTokenizer\nfrom datasets import load_dataset\nfrom model import Pixel2\nfrom losses import nested_loss\nimport persistent_checkpoint as ck\nROOT=Path(sys.argv[1]);DEADLINE=float(sys.argv[2])\nrank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);d=torch.device('cuda',rank)\ntorch.set_num_threads(1)\nT0=time.monotonic()\ndef remaining():return DEADLINE-time.monotonic()\ndef emit(stage,**data):\n    if rank==0:print(json.dumps(dict(stage=stage,elapsed=round(time.monotonic()-T0,2),**data),allow_nan=False),flush=True)\ndef sig(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()\ndef check_rank(v,label):\n    vals=[None,None];dist.all_gather_object(vals,v);assert vals[0]==vals[1],(label,vals)\n    return v\ndef normalize(s):\n    return re.sub(r'\\b(a|an|the)\\b',' ',re.sub(r'[^\\w\\s]','',s.lower())).strip().split()\ntok=AutoTokenizer.from_pretrained('LiquidAI/LFM2.5-350M',revision='9921cd4d82c0e3986887aa4b376f9446729ef8a3')\nstops=sorted(set([0,2,7,tok.eos_token_id,tok.pad_token_id]))\nDATA='HuggingFaceFW/fineweb-edu';REV='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'\nclass Stream:\n    def __init__(self,tok,dev=False,state=None,split=None):\n        self.tok=tok;self.dev=dev;self.split=split or ('validation' if dev else 'train')\n        if self.split not in ('train','validation','test'):raise ValueError('Invalid dataset split')\n        self.ds=load_dataset(DATA,'sample-10BT',split='train',streaming=True,revision=REV)\n        self.docs=set();self.rows=set();self.pending=[]\n        if state:\n            self.docs=set(state['docs']);self.rows=set(state['rows']);self.pending=copy.deepcopy(state['pending']);self.ds.load_state_dict(copy.deepcopy(state['ds']))\n        self.it=iter(self.ds)\n    def state(self):\n        return {'docs':sorted(self.docs),'rows':sorted(self.rows),'pending':copy.deepcopy(self.pending),'ds':copy.deepcopy(self.ds.state_dict())}\n    def take(self,n):\n        rows=[]\n        while len(rows)<n:\n            if not self.pending:\n                doc=next(self.it)['text'];h=hashlib.sha256(doc.encode()).hexdigest()\n                bucket=int(h,16)%100\n                accepted=(self.split=='train' and bucket>=15) or (self.split=='validation' and bucket<10) or (self.split=='test' and 10<=bucket<15)\n                if not accepted or h in self.docs:continue\n                self.docs.add(h);ids=self.tok.encode(doc,add_special_tokens=False)+[self.tok.eos_token_id]\n                self.pending=[ids[i:i+129] for i in range(0,len(ids)-128,129)]\n                continue\n            ids=self.pending.pop(0);h=hashlib.sha256(struct.pack('<129I',*ids)).hexdigest()\n            if h in self.rows:continue\n            self.rows.add(h);rows.append(ids)\n        return torch.tensor(rows,dtype=torch.long)\n\ndef pack(rows,dev):\n    n=128\n    x=torch.full((len(rows),n),tok.pad_token_id,dtype=torch.long)\n    y=x.clone();m=torch.zeros_like(x,dtype=torch.bool);chat=torch.zeros_like(m)\n    for i,r in enumerate(rows):\n        ids=torch.tensor(r['ids']);k=len(ids)-1\n        x[i,:k]=ids[:-1];y[i,:k]=ids[1:];m[i,r['start']:k]=True\n        if r['kind']!='raw':chat[i,r['start']:k]=True\n    return [z.to(dev) for z in (x,y,m,chat)]\n@torch.no_grad()\ndef evaluate(model,held,d,generate=True,limit=None,modes=(False,True)):\n    model.eval()\n    if limit:held=held[:limit]\n    selected=[]\n    for kind,n in [('qa',24),('raw',8),('instruction',8),('story',12),('retrieval',24)]:\n        selected.extend([r for r in held if r['kind']==kind][:n])\n    report={}\n    for pro in modes:\n        k='pro' if pro else 'flash';sums={}\n        for start in range(0,len(held),8):\n            batch=held[start:start+8];x,y,m,_=pack(batch,d)\n            with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=d.type=='cuda'):z=model.one(x,pro)[0].float()\n            for j,r in enumerate(batch):\n                mask=m[j];v=z[j,mask];yy=y[j,mask]\n                vals=sums.setdefault(r['kind'],[0.,0,0])\n                vals[0]+=float(F.cross_entropy(v,yy,reduction='sum'));vals[1]+=int((v.argmax(-1)==yy).sum());vals[2]+=int(mask.sum())\n        scores={name:dict(ce=v[0]/v[2],accuracy=v[1]/v[2],tokens=v[2],perplexity=math.exp(min(40,v[0]/v[2]))) for name,v in sums.items()}\n        samples=[]\n        if generate:\n            for r in selected:\n                if remaining()<35:break\n                x=torch.tensor([r['prefix']],device=d);out=[];stopmass=None\n                for step in range(16 if r['kind'] in ('qa','retrieval') else 32):\n                    with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=d.type=='cuda'):z=model.one(x,pro)[0][0,-1].float()\n                    if step==0:stopmass=float(z.softmax(-1)[stops].sum())\n                    t=int(z.argmax())\n                    if t in stops:break\n                    out.append(t);x=torch.cat([x,torch.tensor([[t]],device=d)],dim=1)\n                pred=tok.decode(out,skip_special_tokens=True);words=normalize(pred);repetitive=len(words)>=4 and len(set(words))/len(words)<.4\n                exact=r['kind'] in ('qa','retrieval') and bool(words) and any(words==normalize(a) for a in r['answers'])\n                samples.append(dict(kind=r['kind'],prompt=r['prompt'],text=pred,reference=r['answer'][:400],stop_mass=stopmass,nonempty=bool(pred.strip()),exact=exact,repetitive=repetitive))\n        qa=[x for x in samples if x['kind']=='qa'];retr=[x for x in samples if x['kind']=='retrieval'];lang=[x for x in samples if x['kind']!='retrieval']\n        report[k]=dict(scores=scores,samples=samples,qa_exact=sum(x['exact'] for x in qa),qa_n=len(qa),retrieval_exact=sum(x['exact'] for x in retr),retrieval_n=len(retr),nonempty=sum(x['nonempty'] for x in lang),n=len(lang),repetitive=sum(x['repetitive'] for x in lang))\n    return report\n\ndef capture_rng():\n    states=[None,None]\n    dist.all_gather_object(states,{'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(d),'python':random.getstate()})\n    return states\ndef set_rng(states):\n    rs=states[rank];torch.set_rng_state(rs['cpu']);torch.cuda.set_rng_state(rs['cuda'],d);random.setstate(rs['python'])\ndef restore_cursor(cursor,pending):\n    state=copy.deepcopy(cursor);state['pending']=copy.deepcopy(pending)\n    return Stream(tok,state=state)\ndef fixed_eval(model,rows):\n    return evaluate(model,rows,d,generate=False)\ndef main():\n    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=180))\n    try:\n        spec=json.loads((ROOT/'data.json').read_text());train=spec['train'];held=spec['held']\n        torch.manual_seed(42);random.seed(42)\n        original=torch.load(sys.argv[3],map_location='cpu',weights_only=False)\n        assert original['step']==8787 and original['identity']['kind']=='recovery-v3-ce-mixed-new-lineage'\n        assert original['metrics']['supervised_tokens_new']==1330518\n        base_tokens=8387*4096+original['metrics']['supervised_tokens_new']\n        model=Pixel2().to(d);model.load_state_dict(original['model'],strict=True);model.fast_head=True\n        opt=torch.optim.AdamW(model.parameters(),lr=2e-4,fused=True)\n        def orig_lr(tokens):\n            if tokens<2500000:return max(.001,tokens/2500000)\n            if tokens<225000000:return 1.\n            return 1.-.9*min(1.,max(0.,(tokens-225000000)/25000000))\n        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/20))\n        scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)\n        opt.load_state_dict(original['optimizer']);scheduler.load_state_dict(original['scheduler']);scaler.load_state_dict(original['scaler'])\n        set_rng(original['rank_states'])\n        stream=restore_cursor(original['dataset_cursor'],original['pending_data'])\n        # Verify real cursor replay before any training: both ranks and independent restored cursor.\n        original_cursor_sha=sig({'cursor':original['dataset_cursor'],'pending':original['pending_data']})\n        expected=stream.take(16)\n        assert sig({'cursor':original['dataset_cursor'],'pending':original['pending_data']})==original_cursor_sha,'input checkpoint cursor mutated'\n        state1=stream.state();check_rank(sig(state1),'actual cursor')\n        stream=restore_cursor(original['dataset_cursor'],original['pending_data'])\n        actual=stream.take(16)\n        expected_sha=hashlib.sha256(expected.numpy().tobytes()).hexdigest();actual_sha=hashlib.sha256(actual.numpy().tobytes()).hexdigest()\n        emit('cursor_replay_diagnostic',expected_sha=expected_sha,actual_sha=actual_sha,pending_rows=len(original['pending_data']),input_immutable=sig({'cursor':original['dataset_cursor'],'pending':original['pending_data']})==original_cursor_sha)\n        assert torch.equal(expected,actual),f'cursor replay mismatch: {expected_sha} != {actual_sha}'\n        assert sig({'cursor':original['dataset_cursor'],'pending':original['pending_data']})==original_cursor_sha\n        assert sig(stream.state())==sig(state1),'restored stream state diverged after equal batch'\n        stream=restore_cursor(original['dataset_cursor'],original['pending_data'])\n        emit('original_state_restored',step=8787,optimizer_entries=len(opt.state),scheduler_last_epoch=scheduler.last_epoch,scale=scaler.get_scale(),cursor_replay=True,next_rows_sha=hashlib.sha256(actual.numpy().tobytes()).hexdigest())\n        del original,expected,actual\n        # V4 uses task-balanced CE and a changed mixture. Start a new optimizer lineage.\n        del opt,scheduler,scaler\n        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True)\n        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/20))\n        scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=1000)\n        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)\n        # Original FineWeb held-out validation uses actual worker split.\n        val=Stream(tok,split='validation').take(32)\n        valrows=[dict(ids=r.tolist(),start=0,prefix=r[:24].tolist(),kind='fineweb',answer='',answers=[],prompt='') for r in val]\n        # Each rank runs a distinct baseline mode is not necessary: use same fixed rows for comparable metrics.\n        local_baseline=evaluate(model,held+valrows,d,generate=True,modes=(bool(rank),))\n        gathered=[None,None];dist.all_gather_object(gathered,local_baseline);baseline={**gathered[0],**gathered[1]}\n        emit('baseline',metrics=baseline)\n        model.train()\n        idx=0;updates=0;retries=0;supervised=0;start=time.monotonic()\n        identity={'kind':'recovery-v4-contextual-balanced-ce','external_parent_sha':'d09dedebdcb6d35bd2b267eccf93ea0741d1148fda1e2f5fd21ae54d8abc09fa','external_parent_step':8787,'model_source_revision':'52e51624dfa26ac2299ef0ee47550770c2f5fca7','objective':'task-balanced CE: 40% FineWeb, 20% story/instruction, 20% QA, 20% randomized context retrieval; router auxiliary retained','batch_per_rank':16,'seq':128,'revisions':spec['revisions'],'optimizer_reset':True,'supervised_token_accounting':'base production 34353152 + V3 1330518 + actual V4 supervised tokens','data_sha256':hashlib.sha256((ROOT/'data.json').read_bytes()).hexdigest()}\n        qa_train=[r for r in train if r['kind']=='qa']\n        ret_train=[r for r in train if r['kind']=='retrieval']\n        replay_train=[r for r in train if r['kind'] in ('story','instruction')]\n        assert min(len(qa_train),len(ret_train),len(replay_train))>=500\n        chain=ROOT/'experimental-generations'\n        parent=None\n        def build_batch(i):\n            rows=stream.take(8)[rank*4:(rank+1)*4]\n            raw=[dict(ids=r.tolist(),start=0,kind='fineweb') for r in rows]\n            def pick(pool,n,offset=0):\n                return [pool[(i*n*2+rank*n+j+offset)%len(pool)] for j in range(n)]\n            mix=raw+pick(replay_train,4)+pick(qa_train,4)+pick(ret_train,4)\n            x,y,m,_=pack(mix,d)\n            return x,y,m\n        def update(batch,inject=False):\n            x,y,m=batch;model.train();opt.zero_grad(set_to_none=True)\n            with torch.autocast('cuda',dtype=torch.float16):\n                def balanced(z):\n                    value=0.\n                    for start,weight in ((0,.4),(4,.2),(8,.2),(12,.2)):\n                        mask=m[start:start+4];v=z[start:start+4];yy=y[start:start+4]\n                        value=value+weight*F.cross_entropy(v[mask].float(),yy[mask])\n                    return value\n                loss=nested_loss(ddp(x),balanced)\n            bad=(~torch.isfinite(loss)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)\n            if bad.item():raise FloatingPointError('nonfinite loss')\n            scaler.scale(loss).backward()\n            if inject and rank==0:\n                next(p for p in model.parameters() if p.grad is not None).grad.reshape(-1)[0]=float('inf')\n            scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)\n            bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)\n            if bad.item():\n                opt.zero_grad(set_to_none=True);scaler.update(new_scale=max(1.,scaler.get_scale()/2));return None\n            scaler.step(opt);scaler.update();scheduler.step()\n            n=m.sum().long();dist.all_reduce(n)\n            mean=loss.detach().float().clone();dist.all_reduce(mean)\n            return float(mean/2),float(norm),int(n)\n        def persist():\n            nonlocal parent\n            cursor=stream.state();pending=cursor.pop('pending')\n            check_rank(sig({'cursor':cursor,'pending':pending}),'save cursor')\n            rng=capture_rng()\n            entry=None\n            if rank==0:\n                payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),step=8787+updates,total_tokens=base_tokens+supervised,dataset_cursor=cursor,pending_data=pending,rank_states=rng,sampling_state=[{'python':r['python'],'numpy_state':'not_used'} for r in rng],identity=identity,metrics={'pilot_updates':updates,'supervised_tokens_new':supervised,'mixed_index':idx},parent_checkpoint=parent)\n                entry=ck.write_generation(chain,payload,identity)\n            box=[entry];dist.broadcast_object_list(box,src=0);entry=box[0];parent=entry['sha256']\n            emit('checkpoint_saved',step=entry['step'],sha=parent,bytes=entry['bytes'],supervised_tokens_new=supervised)\n            return entry\n        def restore_new():\n            nonlocal stream,idx,updates,supervised,parent\n            saved,entry=ck.load_latest(chain)\n            check_rank(entry['sha256'],'checkpoint sha')\n            assert saved['identity']==identity\n            model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler']);set_rng(saved['rank_states'])\n            stream=restore_cursor(saved['dataset_cursor'],saved['pending_data'])\n            updates=saved['step']-8787;idx=saved['metrics']['mixed_index'];supervised=saved['metrics']['supervised_tokens_new'];parent=entry['sha256']\n            del saved\n        # Inject once, then retry the identical batch without consuming another cursor position.\n        b=build_batch(idx);before=model.emb.weight.detach().clone();old=scaler.get_scale()\n        assert update(b,True) is None and torch.equal(before,model.emb.weight)\n        assert scaler.get_scale()==max(1.,old/2)\n        r=update(b);assert r is not None;updates+=1;idx+=1;supervised+=r[2]\n        emit('synchronized_overflow_pass',scale=scaler.get_scale(),same_batch_retry=True)\n        # Full-state replay using the production checkpoint writer, including real stream and scheduler.\n        entry=persist()\n        b=build_batch(idx);batchhash=hashlib.sha256(b[0].cpu().numpy().tobytes()).hexdigest()\n        r=update(b);assert r is not None;ref=model.emb.weight.detach().clone()\n        restore_new()\n        b2=build_batch(idx);assert hashlib.sha256(b2[0].cpu().numpy().tobytes()).hexdigest()==batchhash\n        r2=update(b2);assert r2 is not None\n        delta=float((model.emb.weight-ref).abs().max());assert abs(r[0]-r2[0])<1e-4 and delta<1e-5\n        updates+=1;idx+=1;supervised+=r2[2]\n        emit('full_state_replay_pass',loss_delta=abs(r[0]-r2[0]),embedding_delta=delta,cursor=True,scheduler=True)\n        del b,b2,before,ref\n        # Run capped mixed-data training. No remote publication, no production restart.\n        while updates<650:\n            flag=torch.tensor(int(remaining()<180),device=d);dist.all_reduce(flag,op=dist.ReduceOp.MAX)\n            if flag.item():break\n            batch=build_batch(idx)\n            for attempt in range(4):\n                r=update(batch)\n                if r is not None:break\n                retries+=1\n            if r is None:raise RuntimeError('repeated nonfinite gradient on same batch')\n            updates+=1;idx+=1;supervised+=r[2]\n            if updates%25==0:\n                emit('update',updates=updates,loss=r[0],grad=r[1],lr=scheduler.get_last_lr()[0],retries=retries,supervised_tokens=supervised,tokens_per_s=supervised/max(1,time.monotonic()-start),peak_gib=torch.cuda.max_memory_allocated(d)/2**30)\n        assert updates>=300,'insufficient training coverage'\n        entry=persist()\n        # Confirm latest generation is readable by both ranks; preserve the two generation outputs.\n        restore_new();emit('final_checkpoint_verified',sha=parent,updates=updates)\n        model.eval()\n        # Separate Flash and Pro evaluations, one per GPU, to avoid duplicated decoding.\n        local_final=evaluate(model,held+valrows,d,generate=True,modes=(bool(rank),))\n        gathered=[None,None];dist.all_gather_object(gathered,local_final);final={**gathered[0],**gathered[1]}\n        if rank==0:\n            gates={}\n            for mode in ('flash','pro'):\n                old=baseline[mode]['scores'];new=final[mode]['scores'];g=final[mode]\n                gates[mode]={'fineweb_ce_nonregression':new['fineweb']['ce']<=old['fineweb']['ce']*1.05,'story_ce_nonregression':new['story']['ce']<=old['story']['ce']*1.10,'qa_exact_at_least_20pct':g['qa_n']==24 and g['qa_exact']/24>=.2,'retrieval_exact_at_least_50pct':g['retrieval_n']==24 and g['retrieval_exact']/24>=.5,'generation_nonempty_at_least_90pct':g['n']==52 and g['nonempty']/52>=.9,'repetition_at_most_20pct':g['n']==52 and g['repetitive']/52<=.2}\n            quality=all(all(v.values()) for v in gates.values())\n            emit('complete',updates=updates,retries=retries,supervised_tokens=supervised,baseline=baseline,final=final,quality_gates=gates,quality_pass=quality,local_checkpoint_replay=True,remote_parent_verified=True,remote_new_checkpoint_verified=False,production_ready=False,elapsed_training_seconds=time.monotonic()-start,notes='V4 task-balanced CE; new optimizer lineage; exact V3 checkpoint independently retrieved and hashed, V4 output still needs independent verification. Synthetic context retrieval is not a substitute for real QA.')\n    finally:dist.destroy_process_group()\nif __name__=='__main__':main()\n"

PARENT='sekhar826/pixel-2-unified-foundation-recovery-v3'
PARENT_SHA='d09dedebdcb6d35bd2b267eccf93ea0741d1148fda1e2f5fd21ae54d8abc09fa'
FILENAME='checkpoint-step-000000008787-d09dedebdcb6.pt'
def remote_parent():
    target=ROOT/'remote-parent';target.mkdir(exist_ok=True)
    # Force independent Kaggle output retrieval, rather than trusting mounted bytes.
    result=subprocess.run(['kaggle','kernels','output',PARENT,'-p',str(target),'--file-pattern',r'.*(checkpoint-step-000000008787-d09dedebdcb6[.]pt|data[.]json|manifest[.]json)$'],capture_output=True,text=True,timeout=240)
    if result.returncode!=0:raise RuntimeError('independent parent download failed: '+result.stderr[-800:])
    p=list(target.rglob(FILENAME));d=list(target.rglob('data.json'));m=list(target.rglob('manifest.json'))
    assert len(p)==1 and len(d)==1 and len(m)==1,(len(p),len(d),len(m))
    assert digest(p[0])==PARENT_SHA
    man=json.loads(m[0].read_text());assert man['generations'][0]['step']==8787 and man['generations'][0]['sha256']==PARENT_SHA
    emit('remote_parent_verified',step=8787,sha=PARENT_SHA,bytes=p[0].stat().st_size,data_sha=digest(d[0]))
    return p[0],d[0]
def extra_qa(held):
    rev='7b6d24c440a36b6815f21b70d25016731768db1f'
    # Use official train only; exclude normalized held-out questions, dedup prompt and cap per document.
    ds=load_dataset('rajpurkar/squad',revision=rev,split='train',streaming=True).shuffle(seed=826,buffer_size=2000)
    held_q=set()
    for r in held:
        if r['kind']=='qa':held_q.add(' '.join(normalize(r['prompt'].split('\nQuestion: ')[-1].split('\nAnswer briefly.')[0])))
    rows=[];seen=set();doc_counts={}
    for ex in ds:
        q=ex['question'];key=' '.join(normalize(q));ans=ex['answers']['text']
        if key in seen or key in held_q or not ans:continue
        ctx=ex['context'];h=hashlib.sha256(ctx.encode()).hexdigest()
        if doc_counts.get(h,0)>=3:continue
        start=int(ex['answers']['answer_start'][0]);left=max(0,start-125);right=min(len(ctx),start+len(ans[0])+125)
        p='Answer using the passage. Passage: '+ctx[left:right]+'\nQuestion: '+q+'\nAnswer briefly.'
        r=chat_row(p,ans[0],'qa',ans)
        if r is None:continue
        # Do not train on a truncated answer.
        if len(r['ids'])>=129:continue
        rows.append(r);seen.add(key);doc_counts[h]=doc_counts.get(h,0)+1
        if len(rows)>=3600:break
        if remaining()<250:raise TimeoutError('QA data budget')
    assert len(rows)==3600
    emit('extra_qa_ready',count=len(rows),documents=len(doc_counts),revision=rev)
    return rows
def retrieval(seed,n,held=False):
    rng=random.Random(seed);rows=[];seen=set()
    names=['Mira','Arun','Nina','Leo','Tara','Sam','Maya','Ravi','Lina','Noah','Anya','Omar','Iris','Rosa','Kiran','Zara']
    # Train/eval use same concepts but fresh randomized assignments and prompt forms.
    domains=[('color',['red','blue','green','yellow','orange','purple','white','black']),('object',['book','key','lamp','cup','coin','pen','bag','clock']),('city',['Delhi','Paris','Rome','Tokyo','London','Berlin','Oslo','Cairo']),('number',['12','24','31','45','53','67','72','89'])]
    while len(rows)<n:
        attribute,vals=rng.choice(domains);ns=rng.sample(names,4);vs=rng.sample(vals,4);j=rng.randrange(4)
        facts=' '.join(f'{name} has {attribute} {value}.' for name,value in zip(ns,vs))
        if held:
            prompt=f'Read these facts: {facts} Which {attribute} belongs to {ns[j]}? Reply only with the value.'
        else:
            template=rng.choice([0,1,2])
            prompt=[f'{facts} What is the {attribute} of {ns[j]}? Answer only.',f'Use these facts: {facts} Give {ns[j]}’s {attribute}.',f'Records: {facts} Question: what {attribute} does {ns[j]} have?'][template]
        if prompt in seen:continue
        r=chat_row(prompt,vs[j],'retrieval')
        if r is None:continue
        seen.add(prompt);rows.append(r)
    return rows
def build_data(source):
    data=json.loads(source.read_text())
    train=data['train'];held=data['held']
    assert len(train)==3400 and len(held)==360
    # Keep V3 held-out order and data exactly, append separately seeded synthetic tests.
    qa=extra_qa(held);retr=retrieval(826,5200);retrheld=retrieval(184826,128,True)
    # Avoid identical fact sets plus target even with different prompt wording.
    def fingerprint(r):
        p=r['prompt'];facts=re.findall(r'(\w+) has (\w+) (\w+)[.]',p)
        return (tuple(sorted(facts)),r['answer'])
    valkeys=set(map(fingerprint,retrheld));retr=[r for r in retr if fingerprint(r) not in valkeys]
    train=[r for r in train if r['kind']!='qa']+qa+retr
    held=held+retrheld
    random.Random(826).shuffle(train)
    revisions=dict(data['revisions'],retrieval='generated-v4-seeds-826-184826',parent_data_sha=digest(source))
    (ROOT/'data.json').write_text(json.dumps(dict(train=train,held=held,revisions=revisions)))
    emit('data_ready',train=len(train),held=len(held),kinds={k:sum(r['kind']==k for r in train) for k in ('qa','retrieval','story','instruction')})
def main():
    emit('start',gpus=[torch.cuda.get_device_name(i) for i in range(2)],hard_timeout_seconds=1200,production_restart=False)
    fetch('src/pixel2/persistent_checkpoint.py','persistent_checkpoint.py')
    worker=ROOT/'worker.py';worker.write_text(WORKER);compile(WORKER,str(worker),'exec')
    p,source=remote_parent()
    build_data(source)
    env=dict(os.environ,OMP_NUM_THREADS='1',PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
    proc=subprocess.Popen([sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(worker),str(ROOT),str(DEADLINE),str(p)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
    import signal
    def stop():
        if proc.poll() is None:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    timer=threading.Timer(max(1,remaining()),stop);timer.start()
    try:
        for line in proc.stdout:
            print(line,end='',flush=True)
            try:
                e=json.loads(line)
                if isinstance(e,dict) and 'stage' in e:
                    stage=e.pop('stage');e.pop('elapsed',None);emit(stage,**e)
            except (ValueError,TypeError):pass
        code=proc.wait(timeout=20);emit('worker_exit',returncode=code)
        if code!=0:raise RuntimeError('distributed recovery worker failed')
    finally:
        timer.cancel();stop()
        shutil.rmtree(ROOT/'remote-parent',ignore_errors=True)
try:main()
except Exception as e:
    emit('fatal',error=repr(e),trace=traceback.format_exc());raise
