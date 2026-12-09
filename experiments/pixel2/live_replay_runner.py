"""Consolidated qualification: measured memory, quality, durable release, replay.
No production training or pool wraparound. All deadline failures are retained.
"""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from lab_runner import prepare,case,changed,safe_result
from pixel2.research.recorder import atomic_json
from pixel2.research.qualification_release import publish,INTERVAL
from pixel2.quality_guard import retention_failures

DATA_SHA="710763ca0bd2e9934a7cb4d4df7e6d3aacc2bcf8d6b6c4d52c4fb8df4e9a0379"
MANIFEST_SHA="5c6558072e84ae45970d6a040b3fd73a18d1254c8521f2d8c3351816ae273588"
DATASET="sekhar826/pixel-2-live-replay-v12-evidence"
PRIOR=Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v2/observed-results.json"
def prior_reports(path,inputs):
    prior=json.loads(Path(path).read_text())
    if prior["kernel_id"]!=150752625 or prior["version"]!=2 or prior["source"]!="cd0a0c0aa6ec07b1b997985dda674d5a2818763c" or len(prior["cases"])!=8:raise ValueError("Prior screening identity mismatch")
    if any(prior["inputs"][k]!=inputs[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Prior screening inputs differ")
    return prior["cases"]
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def matched_updates(batch):
    if 1344%(2*batch):raise ValueError("Incompatible matched-data batch")
    return 1344//(2*batch)
def next_deadline(start,last,end):
    # Both notebook-clock boundaries and elapsed time from last verified release.
    return min(end,(start if last is None else last)+INTERVAL)
def run():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--seconds",type=int,default=2500);a=p.parse_args()
    if not 900<=a.seconds<=3300:raise ValueError("Qualification session budget")
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    start=float(os.environ.get("PIXEL_NOTEBOOK_START",str(time.monotonic())));end=start+a.seconds
    work=Path("/tmp/pixel2-qualification-releases");work.mkdir(exist_ok=False)
    source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    inputs=prepare(root,source,min(start+1100,end))
    inp=json.loads(inputs.read_text())
    if inp["data_sha256"]!=DATA_SHA or inp["manifest_sha256"]!=MANIFEST_SHA:raise ValueError("Prepared pool differs from measured V2")
    parent=dict(step=11886,dataset="sekhar826/pixel-2-session1-ce-checkpoints/3",sha256=inp["parent_sha256"],kind="previously durable parent, bytes reverified this run")
    seq=0;last=None;receipts=[];attempts=[];reports=[];checkpoint=None
    def release():
        nonlocal seq,last
        due=next_deadline(start,last,end-30)
        if due-time.monotonic()<20:raise TimeoutError("No safe release budget")
        seq+=1
        emit("release_start",sequence=seq,due_elapsed_s=due-start,has_candidate=bool(checkpoint))
        receipt,remote=publish(root,work,DATASET,seq,parent,due,checkpoint)
        last=receipt["verified_monotonic"];receipts.append(receipt)
        emit("release_verified",sequence=seq,elapsed_s=last-start,verification=receipt["verification"],checkpoint_kind=receipt["checkpoint_kind"],sha256=receipt["checkpoint_sha256"])
        return remote
    def launch(cfg,kind,deadline,cap=100,resume=None,expected=None):
        d=root/(cfg["id"]+"-"+kind);d.mkdir(exist_ok=False)
        budget=min(cap,int(deadline-time.monotonic()))
        rec=dict(case=cfg,kind=kind,budget_s=budget,state="NOT_RUN")
        attempts.append(rec);atomic_json(root/"attempts.json",attempts)
        if budget<35:rec["reason"]="release_or_session_deadline";atomic_json(root/"attempts.json",attempts);return None,d
        worker=Path(__file__).with_name("recovery_worker.py" if kind=="replay" else ("live_replay_worker.py" if kind=="live" else "lab_worker.py"))
        env=dict(os.environ,OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
        if cfg.get("deterministic"):env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        if cfg.get("allocator"):env["PYTORCH_CUDA_ALLOC_CONF"]=cfg["allocator"]
        cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2",str(worker),"--inputs",str(inputs),"--case",json.dumps(cfg),"--output",str(d)]
        if kind in ("parity","profile"):cmd+=["--"+kind]
        if kind in ("quality","replay","live"):cmd+=["--seconds",str(budget-5)]
        if resume:cmd+=["--resume",str(resume)]
        if expected:cmd+=["--expected",str(expected)]
        rec["state"]="RUNNING";atomic_json(root/"attempts.json",attempts)
        emit("case_start",case=cfg,kind=kind,budget_s=budget)
        log=d/"execution.log.txt";t=time.monotonic();offset=0;heartbeat=t;next_gpu=t;proc=None
        try:
            with log.open("wb") as f:proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            while True:
                now=time.monotonic()
                with log.open("rb") as f:f.seek(offset);chunk=f.read(262144);offset=f.tell()
                if chunk:heartbeat=now;print(chunk.decode("utf-8",errors="replace"),end="",flush=True)
                rc=proc.poll()
                if rc is not None:
                    with log.open("rb") as f:f.seek(offset);print(f.read().decode("utf-8",errors="replace"),end="",flush=True)
                    rec["returncode"]=rc
                    if rc:raise RuntimeError("worker exit "+str(rc))
                    break
                if now-t>=budget or now>=deadline:raise TimeoutError("case deadline")
                if now-heartbeat>110:raise TimeoutError("case heartbeat")
                if now>=next_gpu:
                    try:
                        sample=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw","--format=csv,noheader,nounits"],text=True,timeout=4)
                        with (d/"gpu-telemetry.jsonl").open("a") as f:f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),elapsed_s=now-t,raw_csv=sample))+"\n")
                    except (OSError,subprocess.SubprocessError):pass
                    next_gpu=now+5
                time.sleep(.25)
            file=d/{"benchmark":"result.json","parity":"parity.json","profile":"result.json","quality":"quality-summary.json","live":"quality-summary.json","replay":"replay.json"}[kind]
            result=json.loads(file.read_text());rec.update(state="COMPLETE",result=str(file.relative_to(root)))
            return result,d
        except (OSError,RuntimeError,TimeoutError,ValueError) as exc:
            rec.update(state="FAILED",reason=str(exc));emit("case_failed",case=cfg["id"],kind=kind,reason=str(exc))
            return None,d
        finally:
            if proc is not None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:pass
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait(timeout=3)
            rec["elapsed_s"]=time.monotonic()-t;atomic_json(root/"attempts.json",attempts)
    def summary(state,**kw):
        atomic_json(root/"summary.json",dict(state=state,source=source,attempts=len(attempts),receipts=receipts,production_authorized=False,scope="bounded nonproduction recovery and live-data pilot",**kw))
    try:
        historical=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v6/observed-results.json").read_text())
        v11=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v11/observed-results.json").read_text())
        if any(historical["inputs"][k]!=inp[k] or v11["inputs"][k]!=inp[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Prior input identity differs")
        from pixel2.research.qualification_release import cli,verify_expanded
        from pixel2.persistent_checkpoint import load_latest
        def retrieve(label,dataset,version,sha,step):
            old=work/label;old.mkdir()
            cli(["datasets","download","-d",dataset+"/"+str(version),"-p",str(old),"--unzip","-o"],min(next_deadline(start,last,end)-90,time.monotonic()+240),240)
            mf=json.loads((old/"release/release-manifest.json").read_text());verify_expanded(old/"release",mf)
            if mf["sequence"]!=version or mf["checkpoint_sha256"]!=sha:raise ValueError("Historical checkpoint identity mismatch")
            path=old/"release/checkpoint";state,entry=load_latest(path)
            if entry["sha256"]!=sha or entry["step"]!=step:raise ValueError("Wrong historical state")
            del state
            emit("prior_checkpoint_verified",label=label,sha256=sha,step=step)
            return path
        # V11 failed QA; only use its checkpoint for diagnostic recovery, not production.
        v11sha="a4e003a7108fa82c6fafa2750637f40cc7d5a19e42c83f6a71901b4b0c027126"
        original=retrieve("v11","sekhar826/pixel-2-live-durability-v8-evidence",2,v11sha,11925)
        parent=dict(kind="diagnostic_candidate",sha256=v11sha,dataset="sekhar826/pixel-2-live-durability-v8-evidence/2",step=11925,original_parent=parent)
        summary("V11_DIAGNOSTIC_VERIFIED");release()
        c=case("reference","masked",24,chunked=True,deterministic=True,purpose="reference",updates=1,train_seconds=120)
        res,d=launch(c,"live",next_deadline(start,last,end)-500,cap=390,resume=original)
        ready=d/"checkpoint-ready.json";expected=d/"expected-live-replay.json"
        if not res:
            if ready.is_file():
                partial=json.loads(ready.read_text());checkpoint=d/"checkpoints"/partial["checkpoint"]["file"]
                summary("DIAGNOSTIC_PARTIAL",partial=partial)
            else:summary("DIAGNOSTIC_INCONCLUSIVE")
            release();emit("qualification_complete",exact_live_replay_pass=False,quality_pass=False,production_authorized=False);return
        checkpoint=d/"checkpoints"/res["checkpoint"]["file"]
        summary("REFERENCE_SAVED",reference=res)
        restored=release()
        parent=dict(kind="diagnostic_candidate",sha256=receipts[-1]["checkpoint_sha256"],dataset=DATASET+"/"+str(receipts[-1]["dataset_version"]),step=res["step"],original_parent=parent);checkpoint=None
        if not expected.is_file():raise RuntimeError("Missing uninterrupted reference record")
        c=case("verify","masked",24,chunked=True,deterministic=True,purpose="verify",updates=1,train_seconds=120)
        vr,vd=launch(c,"live",next_deadline(start,last,end)-100,cap=300,resume=restored,expected=expected)
        exact=bool(vr and vr.get("live_exact_replay_pass"))
        summary("LIVE_REPLAY_PASS" if exact else "LIVE_REPLAY_INCONCLUSIVE",reference=res,verify=vr,exact_live_replay_pass=exact)
        release()
        if not exact:
            emit("qualification_complete",exact_live_replay_pass=False,quality_pass=False,production_authorized=False);return
        # Quality must branch from the earlier V6 quality-passing state.
        v6sha="183052813e272e3c87b71f855e7094b52846dd33a373cbf8f1067f585dcb609f"
        base=retrieve("v6","sekhar826/pixel-2-convergence-replay-v4-evidence",3,v6sha,11914)
        parent=dict(kind="quality_candidate_reference",sha256=v6sha,dataset="sekhar826/pixel-2-convergence-replay-v4-evidence/3",step=11914,original_parent=parent)
        summary("QUALITY_PARENT_VERIFIED",exact_live_replay_pass=exact);release()
        # Fixed update budget, not a timed speed comparison. Try lower LR once.
        c=case("quality-lr-half","masked",24,chunked=True,deterministic=True,purpose="quality",updates=28,train_seconds=180,lr_multiplier=.5,reference_replay=False)
        qr,qd=launch(c,"live",next_deadline(start,last,end)-500,cap=390,resume=base)
        ready=qd/"checkpoint-ready.json"
        if ready.is_file():
            partial=json.loads(ready.read_text());checkpoint=qd/"checkpoints"/partial["checkpoint"]["file"]
        passed=bool(qr and qr.get("retention_pass") and qr.get("natural_retries")==0)
        summary("BOUNDED_QUALIFICATION_PASS" if passed else "QUALITY_INCONCLUSIVE",reference=res,verify=vr,exact_live_replay_pass=exact,quality=qr,quality_pass=passed,sustained_15_30_min="NOT_RUN")
        release()
        emit("qualification_complete",exact_live_replay_pass=exact,quality_pass=passed,sustained_15_30_min="NOT_RUN",production_authorized=False)
    except BaseException as e:
        # Fail closed. Never continue training after missed/failed publication.
        atomic_json(root/"failure.json",dict(error_type=type(e).__name__,reason=str(e),last_verified_release=receipts[-1] if receipts else None,production_authorized=False))
        emit("fatal",error_type=type(e).__name__,reason=str(e));raise
if __name__=="__main__":run()
