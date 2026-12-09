import os,sys,time,json,subprocess,signal,psutil
from pathlib import Path
root=Path('/kaggle/working/pixel2-throughput-v2');root.mkdir(exist_ok=True)
worker=root/'worker.py'
SOURCE=(
    "\"\"\"Throughput experiment only. Exact full-vocabulary supervised-position CE, no production promotion.\"\"\"\n"
    "import os,sys,time,json,hashlib,random,math,datetime,gc,traceback,subprocess,urllib.request,copy\n"
    "from pathlib import Path\n"
    "import torch\n"
    "import torch.nn.functional as F\n"
    "import torch.distributed as dist\n"
    "from torch.nn.parallel import DistributedDataParallel as DDP\n"
    "ROOT=Path('/kaggle/working/pixel2-throughput-v2');ROOT.mkdir(exist_ok=True)\n"
    "PARENT='2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952'\n"
    "REV='52e51624dfa26ac2299ef0ee47550770c2f5fca7'\n"
    "DEADLINE=float(os.environ['PIXEL_SMOKE_DEADLINE'])\n"
    "DOMAINS=['fineweb','story','qa','math','science','code','reasoning']\n"
    "torch.set_num_threads(1)\n"
    "def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)\n"
    "def digest(p):\n"
    "    h=hashlib.sha256()\n"
    "    with open(p,'rb') as f:\n"
    "        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)\n"
    "    return h.hexdigest()\n"
    "def bounded(cmd,seconds):\n"
    "    timeout=min(seconds,int(DEADLINE-time.monotonic()-180))\n"
    "    if timeout<3:raise TimeoutError('insufficient preparation time')\n"
    "    result=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)\n"
    "    if result.returncode:\n"
    "        raise RuntimeError('Kaggle CLI failed: '+cmd[1]+' '+cmd[2]+' rc='+str(result.returncode))\n"
    "def locate(name,extra=None):\n"
    "    paths=list(Path('/kaggle/input').rglob(name))\n"
    "    if extra is not None:paths+=list(extra.rglob(name))\n"
    "    paths=sorted(set(paths))\n"
    "    if len(paths)>1:\n"
    "        # Identical copies are safe, conflicting inputs are not.\n"
    "        assert len({digest(x) for x in paths})==1,('conflicting inputs',name)\n"
    "    return paths[0] if paths else None\n"
    "def rowhash(r):\n"
    "    import struct\n"
    "    return hashlib.sha256(struct.pack('<'+str(len(r['ids']))+'I',*r['ids'])).hexdigest()\n"
    "def prepare():\n"
    "    for name in ['model.py','losses.py']:\n"
    "        with urllib.request.urlopen('https://raw.githubusercontent.com/bala2006/pixel/'+REV+'/src/pixel2/'+name,timeout=20) as r:(ROOT/name).write_bytes(r.read())\n"
    "    assert digest(ROOT/'model.py')=='a830764879fd51d28c59e1fa44469c6261637e690dfa82db35c0664634dd0eb3'\n"
    "    name='checkpoint-step-000000011886-2b25421bccdf.pt'\n"
    "    parent=locate(name)\n"
    "    if parent is None or digest(parent)!=PARENT:\n"
    "        remote=ROOT/'parent';remote.mkdir(exist_ok=True)\n"
    "        slug='sekhar826/pixel-2-session1-ce-checkpoints/3'\n"
    "        for filename in ('manifest.json',name,name+'.sha256'):\n"
    "            bounded(['kaggle','datasets','download','-d',slug,'-f',filename,'-p',str(remote),'--unzip','-o'],110)\n"
    "        manifest=json.loads((remote/'manifest.json').read_text())\n"
    "        entry=next(x for x in manifest['generations'] if x['file']==name)\n"
    "        assert entry['step']==11886 and entry['sha256']==PARENT\n"
    "        parent=remote/name\n"
    "        assert (remote/(name+'.sha256')).read_text().strip()==PARENT\n"
    "        emit('checkpoint_fallback_downloaded',dataset=slug,bytes=parent.stat().st_size)\n"
    "    assert digest(parent)==PARENT and parent.stat().st_size==1971392075\n"
    "    emit('parent_verified',step=11886,sha256=PARENT,bytes=parent.stat().st_size)\n"
    "    data=locate('prepared.json');mf=locate('data-manifest.json')\n"
    "    if data is None or mf is None:\n"
    "        output=ROOT/'balanced-output';output.mkdir(exist_ok=True)\n"
    "        for filename in ('prepared.json','data-manifest.json'):\n"
    "            bounded(['kaggle','kernels','output','sekhar826/pixel-2-balanced-ddp-smoke-v2','-p',str(output),'--file-pattern',r'.*'+filename.replace('.','\\.')+r'$'],55)\n"
    "        data=locate('prepared.json',output);mf=locate('data-manifest.json',output)\n"
    "        emit('prepared_fallback_downloaded',notebook='sekhar826/pixel-2-balanced-ddp-smoke-v2')\n"
    "    assert data is not None and mf is not None,'prepared data or manifest missing'\n"
    "    spec=json.loads(data.read_text());manifest=json.loads(mf.read_text())\n"
    "    assert all(len(spec['train'][k])>=512 for k in DOMAINS)\n"
    "    assert len(spec['held'])==272\n"
    "    assert sum(spec['required'].values())==3200\n"
    "    expected={'story':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','math':'e92b25a616738fe95dc186b64dfb19f9c8525594','code':'3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4','science':'214d71ee91966ed493468c6a2d4fa3dbc8d63d8b','reasoning':'a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f','fineweb':'87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'}\n"
    "    for kind,rev in expected.items():assert manifest[kind]['revision']==rev,(kind,manifest[kind])\n"
    "    seen=set();held={rowhash(r) for r in spec['held']}\n"
    "    for k in DOMAINS:\n"
    "        rows=spec['train'][k];hashes=[rowhash(r) for r in rows]\n"
    "        assert len(hashes)==len(set(hashes)) and not set(hashes)&seen and not set(hashes)&held,k\n"
    "        seen.update(hashes)\n"
    "        selected=manifest[k]['selected_train_hashes']\n"
    "        assert len(selected)==spec['required'][k] and hashes[:len(selected)]==selected,k\n"
    "        assert all(r['kind']==k and 0<=r['start']<len(r['ids'])-1<=128 and min(r['ids'])>=0 and max(r['ids'])<65536 for r in rows),k\n"
    "    emit('data_verified',data_sha256=digest(data),manifest_sha256=digest(mf),selected_rows=sum(spec['required'].values()),held=len(spec['held']),scope='manifest row hashes, source revisions and schema; not an independent whole-file expected SHA')\n"
    "    (ROOT/'inputs.json').write_text(json.dumps(dict(parent=str(parent),data=str(data),data_sha256=digest(data),manifest_sha256=digest(mf),parent_sha256=PARENT)))\n"
    "    emit('prepare_complete',data_sha256=digest(data),parent_sha256=PARENT,torch=torch.__version__,cuda=torch.version.cuda)\n"
    "sys.path.insert(0,str(ROOT))\n"
    "def worker():\n"
    "    from model import Pixel2\n"
    "    from losses import nested_loss\n"
    "    rank=int(os.environ['LOCAL_RANK']);d=torch.device('cuda',rank);torch.cuda.set_device(d)\n"
    "    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))\n"
    "    assert dist.get_world_size()==2\n"
    "    def log(stage,**kw):\n"
    "        if rank==0:emit(stage,**kw)\n"
    "    inputs=json.loads((ROOT/'inputs.json').read_text())\n"
    "    spec=json.loads(Path(inputs['data']).read_text());train=spec['train']\n"
    "    original=torch.load(inputs['parent'],map_location='cpu',weights_only=False)\n"
    "    assert original['step']==11886\n"
    "    class BenchModel(Pixel2):\n"
    "        def loss_one(self,ids,index,target,weight,pro):\n"
    "            x=self.up(self.emb(ids));aux=0.\n"
    "            for b in self.blocks:\n"
    "                x,p=b(x,pro);aux=aux+len(p)*p.square().sum()-1.\n"
    "            h=self.norm(x).flatten(0,1).index_select(0,index)\n"
    "            z=F.linear(F.linear(h,self.up.weight.T),self.emb.weight).float()\n"
    "            ce=(F.cross_entropy(z,target,reduction='none')*weight).sum()\n"
    "            return ce,aux/len(self.blocks)\n"
    "        def forward(self,ids,index=None,target=None,weight=None):\n"
    "            if index is None:return super().forward(ids)\n"
    "            f,af=self.loss_one(ids,index,target,weight,False)\n"
    "            p,ap=self.loss_one(ids,index,target,weight,True)\n"
    "            return .45*f+.55*p+.01*(af+ap)\n"
    "    model=BenchModel().to(d);model.fast_head=True\n"
    "    ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)\n"
    "    def gather(v):\n"
    "        out=[None,None];dist.all_gather_object(out,v);return out\n"
    "    def reset():\n"
    "        model.load_state_dict(original['model'],strict=True)\n"
    "        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True);opt.load_state_dict(copy.deepcopy(original['optimizer']))\n"
    "        scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000);scaler.load_state_dict(original['scaler'])\n"
    "        opt.zero_grad(set_to_none=True)\n"
    "        torch.cuda.empty_cache()\n"
    "        return opt,scaler\n"
    "    def make_batch(batch,i,pos):\n"
    "        for rr in (0,1):\n"
    "            rows=[]\n"
    "            base,extra=divmod(batch,7)\n"
    "            for j,k in enumerate(DOMAINS):\n"
    "                n=base+int(j in [(i*extra*2+rr*extra+t)%7 for t in range(extra)])\n"
    "                pool=train[k];start=pos[k]\n"
    "                rows.extend(pool[(start+t)%len(pool)] for t in range(n));pos[k]+=n\n"
    "            if rr==rank:chosen=rows\n"
    "        random.Random(731827+2*i+rank).shuffle(chosen)\n"
    "        # Pad value from tokenizer is not assumed; recover from the same pinned tokenizer.\n"
    "        x=torch.full((batch,128),pad,dtype=torch.long);y=x.clone();m=torch.zeros_like(x,dtype=torch.bool)\n"
    "        for j,r in enumerate(chosen):\n"
    "            t=torch.tensor(r['ids']);n=len(t)-1\n"
    "            x[j,:n]=t[:-1];y[j,:n]=t[1:];m[j,r['start']:n]=True\n"
    "        groups=[torch.tensor([j for j,r in enumerate(chosen) if r['kind']==k],dtype=torch.long) for k in DOMAINS]\n"
    "        weights=torch.zeros_like(x,dtype=torch.float32)\n"
    "        for g in groups:\n"
    "            count=int(m[g].sum());assert count>0\n"
    "            weights[g]=m[g].float()/(7*count)\n"
    "        index=m.flatten().nonzero().flatten();target=y.flatten()[index];w=weights.flatten()[index]\n"
    "        n=int(index.numel())\n"
    "        return dict(x=x.to(d),y=y.to(d),m=m.to(d),groups=[g.to(d) for g in groups],index=index.to(d),target=target.to(d),weight=w.to(d),n=n)\n"
    "    from transformers import AutoTokenizer\n"
    "    pad=AutoTokenizer.from_pretrained('LiquidAI/LFM2.5-350M',revision='9921cd4d82c0e3986887aa4b376f9446729ef8a3').pad_token_id\n"
    "    def loss(b,mode):\n"
    "        with torch.autocast('cuda',dtype=torch.float16):\n"
    "            if mode=='masked':\n"
    "                return ddp(b['x'],b['index'],b['target'],b['weight'])\n"
    "            def objective(z):\n"
    "                if mode=='weighted':\n"
    "                    zz=z.flatten(0,1).index_select(0,b['index'])\n"
    "                    return (F.cross_entropy(zz,b['target'],reduction='none')*b['weight']).sum()\n"
    "                return sum(F.cross_entropy(z.index_select(0,g)[b['m'].index_select(0,g)].float(),b['y'].index_select(0,g)[b['m'].index_select(0,g)]) for g in b['groups'])/7\n"
    "            return nested_loss(ddp(b['x']),objective)\n"
    "    log('environment',torch=torch.__version__,cuda=torch.version.cuda,gpus=[torch.cuda.get_device_name(i) for i in range(2)],capability=torch.cuda.get_device_capability(d),ddp=True)\n"
    "    # Compare objective and complete gradient vector on identical inputs, same parent.\n"
    "    b=make_batch(16,0,{k:0 for k in DOMAINS});opt,scaler=reset()\n"
    "    ref_loss=loss(b,'baseline');scaler.scale(ref_loss).backward()\n"
    "    ref_value=float(ref_loss.detach());del ref_loss\n"
    "    ref_grads={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}\n"
    "    opt.zero_grad(set_to_none=True)\n"
    "    for mode in ['weighted','masked']:\n"
    "        value=loss(b,mode);scaler.scale(value).backward()\n"
    "        a2=b2=dot=diff=0.;missing=[];present={n for n,p in model.named_parameters() if p.grad is not None}\n"
    "        missing=list(set(ref_grads)^present)\n"
    "        for n,p in model.named_parameters():\n"
    "            if n not in ref_grads or p.grad is None:continue\n"
    "            a=ref_grads[n].float();bb=p.grad.detach().cpu().float()\n"
    "            a2+=float(a.square().sum());b2+=float(bb.square().sum());dot+=float((a*bb).sum());diff+=float((a-bb).square().sum())\n"
    "        rel=math.sqrt(diff/max(a2,1e-20));cos=dot/max(math.sqrt(a2*b2),1e-20)\n"
    "        check=dict(mode=mode,baseline_loss=ref_value,candidate_loss=float(value.detach()),absolute_loss_delta=abs(float(value.detach())-ref_value),gradient_relative_l2=rel,gradient_cosine=cos,missing=missing)\n"
    "        checks=gather(check);log('gradient_parity',ranks=checks)\n"
    "        assert all(not c['missing'] and c['absolute_loss_delta']<.005 and c['gradient_relative_l2']<.03 and c['gradient_cosine']>.999 for c in checks),checks\n"
    "        opt.zero_grad(set_to_none=True);del value\n"
    "    del ref_grads,b,opt,scaler;gc.collect()\n"
    "    # All timed cases reset the identical parent. Short synthetic replay of exact prepared data.\n"
    "    # No checkpoint promotion and no inference about long-term convergence.\n"
    "    results=[]\n"
    "    for mode,batch in [('baseline',16),('weighted',16),('masked',16),('masked',24),('masked',32),('masked',40),('masked',48)]:\n"
    "        if time.monotonic()>DEADLINE-65:log('sweep_truncated',reason='deadline');break\n"
    "        if batch>16 and results[-1]['max_reserved_gib']*batch/results[-1]['batch_per_rank']>13.5:\n"
    "            log('sweep_truncated',reason='conservative projected peak exceeds 13.5 GiB',next_batch=batch);break\n"
    "        opt,scaler=reset();pos={k:0 for k in DOMAINS};torch.cuda.reset_peak_memory_stats(d)\n"
    "        warm=3;measure=10;count=0;times=[];retries=0\n"
    "        def step(b):\n"
    "            nonlocal retries\n"
    "            for attempt in range(4):\n"
    "                opt.zero_grad(set_to_none=True);v=loss(b,mode)\n"
    "                bad=(~torch.isfinite(v)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)\n"
    "                if bad.item():raise FloatingPointError('nonfinite forward')\n"
    "                scaler.scale(v).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)\n"
    "                bad=(~torch.isfinite(norm)).int();dist.all_reduce(bad,op=dist.ReduceOp.MAX)\n"
    "                if bad.item():\n"
    "                    opt.zero_grad(set_to_none=True);scaler.update(new_scale=max(1.,scaler.get_scale()/2));retries+=1;continue\n"
    "                scaler.step(opt);scaler.update();return float(v.detach())\n"
    "            raise FloatingPointError('retry limit')\n"
    "        log('case_start',mode=mode,batch_per_rank=batch,warmup=warm,measured_updates=measure)\n"
    "        for i in range(warm):step(make_batch(batch,i,pos))\n"
    "        torch.cuda.synchronize(d);dist.barrier();start=time.monotonic()\n"
    "        for i in range(warm,warm+measure):\n"
    "            t=time.monotonic();b=make_batch(batch,i,pos);last_loss=step(b);count+=b['n'];times.append(time.monotonic()-t)\n"
    "        torch.cuda.synchronize(d);dist.barrier();elapsed=time.monotonic()-start\n"
    "        stats=gather(dict(rank=rank,tokens=count,seconds=elapsed,peak_allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved(d)/2**30,retries=retries,step_seconds=times))\n"
    "        t=max(s['seconds'] for s in stats);total=sum(s['tokens'] for s in stats)\n"
    "        report=dict(mode=mode,batch_per_rank=batch,global_batch=batch*2,updates=measure,supervised_tokens=total,padded_tokens=batch*2*128*measure,seconds=t,supervised_tps=total/t,padded_tps=batch*2*128*measure/t,max_reserved_gib=max(s['peak_reserved_gib'] for s in stats),last_loss=last_loss,ranks=stats)\n"
    "        results.append(report);log('case_complete',**report)\n"
    "        if rank==0:(ROOT/'results.json').write_text(json.dumps(results,indent=2))\n"
    "        del opt,scaler,b;gc.collect()\n"
    "    assert results and results[0]['mode']=='baseline'\n"
    "    log('complete',cases=len(results),best=max(results,key=lambda x:x['supervised_tps']),production_authorized=False)\n"
    "    dist.barrier();dist.destroy_process_group();emit('rank_clean_exit',rank=rank)\n"
    "if __name__=='__main__':\n"
    "    try:\n"
    "        if sys.argv[1]=='--prepare':prepare()\n"
    "        elif sys.argv[1]=='--ddp':worker()\n"
    "        else:raise ValueError('mode')\n"
    "    except BaseException as e:\n"
    "        emit('fatal',error=repr(e),trace=traceback.format_exc());sys.stdout.flush();sys.stderr.flush();os._exit(1)\n"
    "    sys.stdout.flush();sys.stderr.flush();os._exit(0)\n"
    "\n"
)
compile(SOURCE,str(worker),'exec');worker.write_text(SOURCE)
deadline=time.monotonic()+550
env=dict(os.environ,PIXEL_SMOKE_DEADLINE=str(deadline),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
def emit(stage,**kw):
    print(json.dumps(dict(stage=stage,**kw)),flush=True)
def clean(p):
    children=[]
    try:children=psutil.Process(p.pid).children(recursive=True)
    except psutil.Error:pass
    for child in reversed(children):
        try:child.terminate()
        except psutil.Error:pass
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:p.wait(timeout=3)
    except subprocess.TimeoutExpired:pass
    for child in reversed(children):
        try:
            if child.is_running():child.kill()
        except psutil.Error:pass
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    p.wait(timeout=3)
def run_phase(name,cmd,phase_deadline,stall=120):
    path=root/(name+'-execution.log.txt')
    with path.open('wb') as out:
        p=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    offset=0;pending='';last=time.monotonic();start=last
    try:
        while True:
            with path.open('rb') as f:
                f.seek(offset);chunk=f.read(262144);offset=f.tell()
            if chunk:
                last=time.monotonic();pending+=chunk.decode('utf-8',errors='replace')
                lines=pending.split('\n');pending=lines.pop()
                for line in lines:
                    print(line,flush=True)
                    try: e=json.loads(line)
                    except ValueError:continue
                    if isinstance(e,dict) and e.get('stage')=='fatal':
                        raise RuntimeError(name+' emitted fatal: '+str(e.get('error')))
            rc=p.poll()
            if rc is not None and not chunk:
                if pending:print(pending,flush=True)
                emit('phase_exit',phase=name,returncode=rc,elapsed_s=time.monotonic()-start)
                if rc:raise RuntimeError(name+' exited '+str(rc))
                return
            if time.monotonic()>=phase_deadline:raise TimeoutError(name+' absolute deadline')
            if time.monotonic()-last>stall:raise TimeoutError(name+' no output heartbeat')
            time.sleep(.25)
    finally:clean(p)
# The fatal-event path must end a live process, not wait for its full deadline.
t=time.monotonic()
try:run_phase('watchdog-test',[sys.executable,'-u','-c','import json,time; print(json.dumps({"stage":"fatal","error":"injected"}),flush=True); time.sleep(60)'],t+10,5)
except RuntimeError as e:
    assert 'emitted fatal' in str(e)
else:raise AssertionError('fatal detector failed')
emit('watchdog_fatal_test_pass',seconds=time.monotonic()-t)
run_phase('prepare',[sys.executable,'-u',str(worker),'--prepare'],min(deadline-240,time.monotonic()+230),120)
run_phase('ddp',[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2',str(worker),'--ddp'],deadline,120)
assert (root/'results.json').is_file()
r=json.loads((root/'results.json').read_text())
emit('notebook_complete',cases=len(r),production_authorized=False)
