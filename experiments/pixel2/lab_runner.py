"""One bounded optimization notebook: isolated cases, adaptive search, private evidence."""
import argparse,hashlib,json,math,os,signal,statistics,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from pixel2.datasets import DOMAINS,BalancedCursor
from pixel2.research.recorder import atomic_json

PARENT="2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952"
NAME="checkpoint-step-000000011886-2b25421bccdf.pt"
REVISIONS={"story":"f54c09fd23315a6f9c86f9dc80f725de7d8f9c64","math":"e92b25a616738fe95dc186b64dfb19f9c8525594","code":"3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4","science":"214d71ee91966ed493468c6a2d4fa3dbc8d63d8b","reasoning":"a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f","fineweb":"87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"}
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()
def find_one(name,roots,expected=None):
    matches=sorted({p for root in roots if root.exists() for p in root.rglob(name) if p.is_file()})
    if not matches:return None
    if expected:
        matches=[p for p in matches if digest(p)==expected]
        if not matches:return None
    elif len({digest(p) for p in matches})!=1:raise ValueError("Conflicting "+name)
    return matches[0]
def download_attempt(cmd,timeout,label):
    # Do not expose CLI output: it may contain signed URLs.
    emit("input_retrieval_start",method=label,timeout_seconds=timeout)
    start=time.monotonic()
    try:
        subprocess.run(cmd,check=True,timeout=timeout,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except (OSError,subprocess.SubprocessError) as exc:
        emit("input_retrieval_failed",method=label,error_type=type(exc).__name__,elapsed_s=time.monotonic()-start)
        return False
    emit("input_retrieval_complete",method=label,elapsed_s=time.monotonic()-start)
    return True

def retrieve_parent(roots,tmp,deadline):
    parent=find_one(NAME,roots,PARENT)
    if parent is not None and parent.stat().st_size==1971392075:
        emit("parent_found",method="mounted_or_local",bytes=parent.stat().st_size)
        return parent
    for label,cap in (("dataset_v3",300),("smoke_output",240)):
        budget=min(cap,int(deadline-time.monotonic()-120))
        if budget<15:break
        p=tmp/label;p.mkdir(exist_ok=True)
        if label=="dataset_v3":
            cmd=["kaggle","datasets","download","-d","sekhar826/pixel-2-session1-ce-checkpoints/3","-f",NAME,"-p",str(p),"--unzip","-o"]
        else:
            cmd=["kaggle","kernels","output","sekhar826/pixel-2-balanced-ddp-smoke-v2","-p",str(p),"--file-pattern",r".*/parent/"+NAME.replace(".","\\.")+r"$"]
        download_attempt(cmd,budget,label)
        parent=find_one(NAME,[p],PARENT)
        if parent is not None and parent.stat().st_size==1971392075:
            emit("parent_found",method=label,bytes=parent.stat().st_size)
            return parent
        import shutil
        shutil.rmtree(p)
    raise RuntimeError("Exact parent unavailable from both bounded retrieval routes")

def prepare(root,source,deadline):
    tmp=Path("/tmp/pixel2-lab-inputs");tmp.mkdir(exist_ok=True)
    roots=[Path("/kaggle/input"),tmp]
    emit("input_preflight",mount_present=roots[0].exists())
    parent=retrieve_parent(roots,tmp,min(deadline-540,time.monotonic()+670))
    data=find_one("prepared.json",roots)
    if data is None or not (data.parent/"data-manifest.json").is_file():
        p=tmp/"prepared";p.mkdir(exist_ok=True)
        for f in ("prepared.json","data-manifest.json"):
            budget=min(100,int(deadline-time.monotonic()-540))
            if budget<10:raise TimeoutError("Insufficient prepared-data retrieval budget")
            if not download_attempt(["kaggle","kernels","output","sekhar826/pixel-2-balanced-ddp-smoke-v2","-p",str(p),"--file-pattern",r".*"+f.replace(".","\\.")+r"$"],budget,"smoke_"+f):
                raise RuntimeError("Prepared artifact retrieval failed: "+f)
        data=find_one("prepared.json",[p])
    if data is None:raise FileNotFoundError("Prepared pool")
    mf=data.parent/"data-manifest.json";spec=json.loads(data.read_text());manifest=json.loads(mf.read_text())
    if len(spec["held"])!=272 or sum(spec["required"].values())!=3200:raise ValueError("Unexpected prepared pool")
    from pixel2.datasets import row_hash
    for k,revision in REVISIONS.items():
        if manifest[k]["revision"]!=revision:raise ValueError("Source revision mismatch: "+k)
    for k in DOMAINS:
        hashes=[row_hash(r) for r in spec["train"][k]]
        expected=manifest[k]["selected_train_hashes"]
        if len(hashes)<512 or len(expected)!=spec["required"][k] or hashes[:len(expected)]!=expected:raise ValueError("Row manifest mismatch: "+k)
    BalancedCursor(spec["train"],16,2,731827,spec["base_index"],spec["held"])
    info=dict(parent=str(parent),parent_sha256=PARENT,data=str(data),data_sha256=digest(data),manifest_sha256=digest(mf),source=source,pool_counts={k:len(spec["train"][k]) for k in DOMAINS},held=len(spec["held"]),scope="Full parent SHA and prepared manifest row hashes; prepared whole-file SHA recorded, not independently pinned")
    atomic_json(root/"inputs.json",info);emit("inputs_verified",**info)
    return root/"inputs.json"

def case(id,mode="baseline",batch=16,**kw):
    return {**dict(id=id,mode=mode,batch=batch,warm=3,measure=12,bucket=25),**kw}
def changed(base,id,**kw):return {**base,"id":id,**kw}
def safe_result(report):
    return all(r["peak_reserved_gib"]<=13.5 and r["peak_allocated_gib"]<=13.0 and r["retries"]==0 for r in report["ranks"]) and report["supervised_tps"]>0
def choose(reports):return max((r for r in reports if safe_result(r)),key=lambda r:r["supervised_tps"])

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--seconds",type=int,default=2550);a=p.parse_args()
    if not 60<=a.seconds<=2550:raise ValueError("Lab budget")
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False);start=time.monotonic();deadline=start+a.seconds
    source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip();inputs=prepare(root,source,deadline)
    worker=Path(__file__).with_name("lab_worker.py").resolve();attempts=[];reports=[];parity={}
    def journal():atomic_json(root/"attempts.json",attempts)
    def launch(cfg,kind="benchmark",limit=165,reserve=370):
        d=root/(cfg["id"]+"-"+kind);d.mkdir(exist_ok=False)
        rec=dict(case=cfg,kind=kind,started_utc=datetime.now(timezone.utc).isoformat(),state="NOT_RUN")
        attempts.append(rec);journal()
        budget=min(limit,int(deadline-time.monotonic()-reserve))
        if budget<35:
            rec.update(reason="global_deadline");journal();return None
        env=dict(os.environ,OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
        cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2",str(worker),"--inputs",str(inputs),"--case",json.dumps(cfg),"--output",str(d)]
        if kind!="benchmark":cmd+=["--"+kind]
        rec.update(state="RUNNING",budget_seconds=budget);journal();emit("case_start",case=cfg,kind=kind,budget=budget)
        s=time.monotonic();last_output=s;offset=0;next_telemetry=s;proc=None
        log=d/"execution.log.txt"
        try:
            with log.open("wb") as f:proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            while True:
                now=time.monotonic()
                with log.open("rb") as f:
                    f.seek(offset);chunk=f.read(262144);offset=f.tell()
                if chunk:last_output=now;print(chunk.decode("utf-8",errors="replace"),end="",flush=True)
                rc=proc.poll()
                if rc is not None:
                    with log.open("rb") as f:f.seek(offset);print(f.read().decode("utf-8",errors="replace"),end="",flush=True)
                    rec["returncode"]=rc
                    if rc:raise RuntimeError("case_exit_"+str(rc))
                    break
                if now-s>=budget:raise TimeoutError("case_deadline")
                if now-last_output>=110:raise TimeoutError("case_heartbeat_stall")
                if now>=next_telemetry:
                    try:
                        sample=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw","--format=csv,noheader,nounits"],text=True,timeout=4)
                        with (d/"gpu-telemetry.jsonl").open("a") as f:f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),elapsed_s=now-s,raw_csv=sample))+"\n")
                    except (OSError,subprocess.SubprocessError):pass
                    next_telemetry=now+5
                time.sleep(.25)
            file=d/("parity.json" if kind=="parity" else "result.json")
            result=json.loads(file.read_text());rec.update(state="COMPLETE",result=str(file.relative_to(root)))
            return result
        except (OSError,RuntimeError,TimeoutError,ValueError) as exc:
            rec.update(state="FAILED",reason=str(exc));emit("case_failed",case=cfg["id"],kind=kind,reason=str(exc));return None
        finally:
            if proc is not None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:pass
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait(timeout=3)
            rec.update(elapsed_s=time.monotonic()-s,ended_utc=datetime.now(timezone.utc).isoformat());journal()
    def screen(cfg,requires_parity=False):
        if requires_parity:
            check=launch(changed(cfg,cfg["id"],batch=16),"parity",limit=200)
            parity[cfg["id"]]=bool(check and check["passed"])
            if not parity[cfg["id"]]:return None
        r=launch(cfg)
        if r:
            reports.append(r);atomic_json(root/"results.json",reports)
        return r
    baseline=screen(case("baseline"))
    if not baseline or not safe_result(baseline):raise RuntimeError("Baseline failed; no promotion")
    for mode in ("weighted","masked"):screen(case(mode,mode),True)
    if parity.get("masked"):screen(case("chunked","masked",chunked=True),True)
    best=choose(reports)["case"]
    screen(changed(best,"fused-gate",fused=True),True)
    best=choose(reports)["case"]
    # Keep larger batch choices sequential; stop only this sweep at first unsafe case.
    for batch in (24,32,40,48):
        r=screen(changed(best,"batch-"+str(batch),batch=batch))
        if not r or not safe_result(r):break
    best=choose(reports)["case"]
    for bucket in (12,50,100):
        screen(changed(best,"bucket-"+str(bucket),bucket=bucket))
    best=choose(reports)["case"];screen(changed(best,"prefetch",prefetch=True))
    best=choose(reports)["case"]
    # Confirm joint candidate at a common B16, then repeat baseline and winner at their measured batch sizes.
    confirm=launch(changed(best,"combined",batch=16),"parity",limit=200,reserve=210)
    baseline_repeat=launch(changed(baseline["case"],"baseline-repeat",measure=20),reserve=150)
    winner_repeat=launch(changed(best,"winner-repeat",measure=20),reserve=120)
    confirmed=bool(confirm and confirm["passed"] and baseline_repeat and safe_result(baseline_repeat) and winner_repeat and safe_result(winner_repeat))
    faster=bool(confirmed and winner_repeat["supervised_tps"]>baseline_repeat["supervised_tps"])
    selection=dict(candidate=best,parity_at_batch16=bool(confirm and confirm["passed"]),repeated_baseline=baseline_repeat,repeated_candidate=winner_repeat,confirmed=confirmed,faster_than_repeated_baseline=faster,production_authorized=False)
    atomic_json(root/"selection.json",selection);emit("selection",**selection)
    if confirmed:
        launch(changed(best,"profile",warm=2,measure=3),"profile",limit=100,reserve=180)
        launch(changed(best,"checkpoint-candidate",warm=2,measure=12),"save",limit=270,reserve=10)
    atomic_json(root/"summary.json",dict(state="EXPLORATORY_COMPLETE" if confirmed else "INCONCLUSIVE",source=source,elapsed_s=time.monotonic()-start,selection=selection,attempts=len(attempts),not_run=["grouped GEMM","GQA/mixer sharing","causal convolution","segmented sequence packing","production streaming","independent remote restore","matched-token quality"],production_authorized=False))
    emit("lab_complete",confirmed=confirmed,faster=faster,attempts=len(attempts),production_authorized=False)
if __name__=="__main__":main()
