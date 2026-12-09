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
DATASET="sekhar826/pixel-2-live-durability-v8-evidence"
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
        worker=Path(__file__).with_name("recovery_worker.py" if kind=="replay" else ("live_durability_worker.py" if kind=="live" else "lab_worker.py"))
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
        if any(historical["inputs"][k]!=inp[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Prior input identity differs")
        cfg=historical["arms"][-1]["case"]
        inp["historical_source"]=historical["source"];atomic_json(inputs,inp)
        # Independently retrieve the exact verified V6 candidate, not rerun its training.
        from pixel2.research.qualification_release import cli,verify_expanded
        from pixel2.persistent_checkpoint import load_latest
        old=work/"v6";old.mkdir()
        cli(["datasets","download","-d","sekhar826/pixel-2-convergence-replay-v4-evidence/3","-p",str(old),"--unzip","-o"],min(start+720,end-180),240)
        mf=json.loads((old/"release/release-manifest.json").read_text());verify_expanded(old/"release",mf)
        prior_sha="183052813e272e3c87b71f855e7094b52846dd33a373cbf8f1067f585dcb609f"
        if mf["sequence"]!=3 or mf["checkpoint_sha256"]!=prior_sha:raise ValueError("Historical checkpoint identity mismatch")
        original=old/"release/checkpoint";state,entry=load_latest(original)
        if entry["sha256"]!=prior_sha or entry["step"]!=11914:raise ValueError("Wrong historical state")
        del state
        parent=dict(kind="verified_candidate",sha256=prior_sha,dataset="sekhar826/pixel-2-convergence-replay-v4-evidence/3",step=11914,original_parent=parent)
        summary("HISTORICAL_CANDIDATE_VERIFIED")
        release()
        # V7 already proved historical replay; don't spend another GPU case on it.
        prior=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v7/observed-results.json").read_text())
        if not prior["replay"]["exact_replay_pass"]:raise ValueError("Historical recovery not qualified")
        atomic_json(root/"historical-replay.json",prior["replay"])
        emit("historical_replay_reused",exact_replay_pass=True,source="qualification/v7")
        current=original;segments=[];expected=None
        # First small checkpoint proves the save path before more training.
        for idx,seconds in enumerate((45,180,180,180,180)):
            cutoff=next_deadline(start,last,end)-500
            if cutoff-time.monotonic()<180:
                emit("live_segment_skipped",reason="insufficient release reserve",segment=idx+1);break
            c=case("live-segment-"+str(idx+1),"masked",24,chunked=True,deterministic=True,train_seconds=seconds)
            res,d=launch(c,"live",cutoff,cap=390,resume=current,expected=expected)
            if not res:
                # Even if evaluation or replay failed, salvage the fully written
                # experimental generation; never continue from an unqualified one.
                ready=d/"checkpoint-ready.json"
                if ready.is_file():
                    partial=json.loads(ready.read_text());checkpoint=d/"checkpoints"/partial["checkpoint"]["file"]
                    summary("LIVE_PARTIAL_CHECKPOINT",segments=segments,partial=partial);release()
                else:
                    summary("LIVE_PILOT_INCONCLUSIVE",segments=segments);release()
                emit("qualification_complete",streaming_pilot_pass=False,segments=len(segments),production_authorized=False);return
            checkpoint=d/"checkpoints"/res["checkpoint"]["file"];segments.append(res)
            summary("LIVE_SEGMENT_COMPLETE",segments=segments)
            current=release()
            parent=dict(kind="verified_candidate",sha256=receipts[-1]["checkpoint_sha256"],dataset=DATASET+"/"+str(receipts[-1]["dataset_version"]),step=res["step"],original_parent=parent)
            checkpoint=None
            expected=d/"expected-live-replay.json"
            if not res["retention_pass"] or res["natural_retries"]!=0 or not expected.is_file():
                emit("live_quality_or_replay_gate_failed",segment=idx+1,retention_pass=res["retention_pass"],natural_retries=res["natural_retries"]);break
        passed=len(segments)>=2 and all(s["retention_pass"] and s["natural_retries"]==0 for s in segments) and all(s["live_exact_replay_pass"] is True for s in segments[1:])
        duration=sum(s["training_seconds"] for s in segments)
        summary("LIVE_PILOT_COMPLETE" if passed else "LIVE_PILOT_INCONCLUSIVE",segments=segments,cumulative_training_seconds=duration,sustained_15_30_min="NOT_RUN: segmented training")
        release()
        emit("qualification_complete",streaming_pilot_pass=passed,segments=len(segments),cumulative_training_seconds=duration,production_authorized=False)
    except BaseException as e:
        # Fail closed. Never continue training after missed/failed publication.
        atomic_json(root/"failure.json",dict(error_type=type(e).__name__,reason=str(e),last_verified_release=receipts[-1] if receipts else None,production_authorized=False))
        emit("fatal",error_type=type(e).__name__,reason=str(e));raise
if __name__=="__main__":run()
