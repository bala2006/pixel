"""Consolidated qualification: measured memory, quality, durable release, replay.
No production training or pool wraparound. All deadline failures are retained.
"""
import argparse,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from datetime import datetime,timezone
from lab_runner import prepare,case,changed,safe_result
from pixel2.research.recorder import atomic_json
from pixel2.research.flat_release import publish,INTERVAL
from pixel2.quality_guard import retention_failures
from pixel2.research.parent_quality import validate_parent_quality

DATA_SHA="710763ca0bd2e9934a7cb4d4df7e6d3aacc2bcf8d6b6c4d52c4fb8df4e9a0379"
MANIFEST_SHA="5c6558072e84ae45970d6a040b3fd73a18d1254c8521f2d8c3351816ae273588"
DATASET="sekhar826/pixel-2-guarded-foundation-v4-evidence"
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
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--seconds",type=int,default=28560);a=p.parse_args()
    if not 900<=a.seconds<=28560:raise ValueError("Guarded session budget")
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    start=float(os.environ.get("PIXEL_NOTEBOOK_START",str(time.monotonic())));end=start+a.seconds
    work=Path("/tmp/pixel2-qualification-releases");work.mkdir(exist_ok=False)
    source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    inputs=prepare(root,source,min(start+800,end))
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
        emit("release_verified",sequence=seq,elapsed_s=last-start,verification=receipt["verification"],checkpoint_kind=receipt["checkpoint_kind"],sha256=receipt["checkpoint_sha256"],publication_seconds=receipt["publication_seconds"],parts=receipt["parts"],download_attempts=receipt["download_attempts"])
        return remote
    def launch(cfg,kind,deadline,cap=100,resume=None,expected=None):
        d=root/(cfg["id"]+"-"+kind);d.mkdir(exist_ok=False)
        budget=min(cap,int(deadline-time.monotonic()))
        rec=dict(case=cfg,kind=kind,budget_s=budget,state="NOT_RUN")
        attempts.append(rec);atomic_json(root/"attempts.json",attempts)
        if budget<35:rec["reason"]="release_or_session_deadline";atomic_json(root/"attempts.json",attempts);return None,d
        if kind!="live":raise ValueError("V13 launcher is live-only")
        env=dict(os.environ,OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
        if cfg.get("deterministic"):env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        if cfg.get("allocator"):env["PYTORCH_CUDA_ALLOC_CONF"]=cfg["allocator"]
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("guarded_v4_rank_launcher.py")),"--inputs",str(inputs),"--case",json.dumps(cfg),"--output",str(d)]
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
            result=json.loads(file.read_text())
            # A successful exit must be observed by the direct launcher, not inferred from a marker inside Python.
            records=[]
            for line in log.read_text(errors="replace").splitlines():
                try:records.append(json.loads(line))
                except ValueError:pass
            if not any(isinstance(x,dict) and x.get("stage")=="rank_processes_exited" and x.get("returncodes")==[0,0] for x in records):raise RuntimeError("Missing actual rank process exit confirmation")
            rec.update(state="COMPLETE",result=str(file.relative_to(root)),rank_returncodes=[0,0])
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
        atomic_json(root/"summary.json",dict(state=state,source=source,attempts=len(attempts),receipts=receipts,production_authorized=True,scope="guarded segmented foundation; no unconditional promotion",**kw))
    try:
        prior=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/guarded-foundation/v3/observed-results.json").read_text())
        if any(prior["inputs"][k]!=inp[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Prior input identity differs")
        from pixel2.research.qualification_release import cli,verify_expanded
        from pixel2.persistent_checkpoint import load_latest
        from pixel2.evaluation.qa_panel import panel_sha
        training_source=prior["source"]
        # Keep the historical trajectory identity; execution source is separately
        # recorded. V4 worker only changes the time reserve and source attribution.
        inp["training_source"]=training_source
        atomic_json(inputs,inp)
        old=work/"v18";current=None;chosen=None
        for version,idx,step,sha in ((6,4,12125,"b64d5bf1bc7b1079f160ea39134bafcfc91fc5d1b26ddd012288cf081d37932c"),(5,3,12062,"f0a379b70b9b2bd3e5573c01b3769d715f8289a9722d5440715204deab693209")):
            phase="download"
            try:
                shutil.rmtree(old,ignore_errors=True);old.mkdir()
                cli(["datasets","download","-d","sekhar826/pixel-2-guarded-foundation-v3-evidence/"+str(version),"-p",str(old),"--unzip","-o"],min(start+680,end-180),240)
                phase="expanded_manifest_bytes"
                mf=json.loads((old/"release/release-manifest.json").read_text());verify_expanded(old/"release",mf)
                phase="release_identity"
                if mf["sequence"]!=version or mf["checkpoint_sha256"]!=sha:raise ValueError("V18 release identity")
                phase="checkpoint_load_and_identity"
                path=old/"release/checkpoint";state,entry=load_latest(path)
                if entry["sha256"]!=sha or entry["step"]!=step or state["identity"]["source"]!=training_source:raise ValueError("V18 checkpoint identity")
                phase="buffered_cursor"
                if state["dataset_cursor"]["schema"]!="buffered-raw-offset-v2" or not state["dataset_cursor"]["queue"]:raise ValueError("Missing buffered iterator")
                del state
                phase="quality_summary_payload"
                q=json.loads((old/"release/evidence"/("segment-%03d-live"%idx)/"quality-summary.json").read_text())
                validate_parent_quality(q,prior["segments"][idx-1],step,sha)
                phase="exact_replay_reference"
                ref=old/"release/evidence"/("segment-%03d-live"%idx)/"expected-live-replay.json"
                if json.loads(ref.read_text())!=prior["reference_records"][idx]["records"]:raise ValueError("V18 reference mismatch")
                phase="frozen_qa_panel"
                panel=root/"qa-panel.json";qa_baseline=root/"qa-baseline.json";expected=root/"initial-expected-live-replay.json"
                for name,out in (("qa-panel.json",panel),("qa-baseline.json",qa_baseline)):
                    shutil.copyfile(old/"release/evidence"/name,out)
                shutil.copyfile(ref,expected)
                if panel_sha(json.loads(panel.read_text()))!="9f759feb4242b1039f90fe62178aaf60a9d3ee49881cbb2065c69b1377f49101":raise ValueError("QA panel identity")
                current=path;chosen=dict(version=version,step=step,sha256=sha)
                emit("resume_parent_verified",**chosen,verification="FULL_BYTES_VERIFIED",training_source=training_source,execution_source=source)
                break
            except (OSError,ValueError,KeyError,RuntimeError,TimeoutError,subprocess.SubprocessError) as e:
                emit("resume_parent_rejected",version=version,phase=phase,error_type=type(e).__name__,reason=str(e) if phase=="quality_summary_payload" and isinstance(e,ValueError) and str(e) in {"quality_event_envelope","quality_payload_mismatch","quality_checkpoint_identity","quality_gate_not_passed"} else None)
        if current is None:raise RuntimeError("Neither V18 checkpoint could be verified")
        parent=dict(kind="verified_candidate",sha256=chosen["sha256"],dataset="sekhar826/pixel-2-guarded-foundation-v3-evidence/"+str(chosen["version"]),step=chosen["step"],original_parent=parent)
        atomic_json(root/"resume-parent.json",chosen)
        summary("V18_PARENT_VERIFIED",resume=chosen);release()
        previous_local=None;previous_remote=None
        segments=[]
        for idx in range(1,101):
            # Reserve extra time for remote processing; adapt only from verified candidate publications.
            pub=[r["publication_seconds"] for r in receipts if r["checkpoint_kind"]=="candidate"]
            reserve=min(640,max(540,int(max(pub,default=480)+110)))
            due=next_deadline(start,last,end-30);cutoff=due-reserve
            if cutoff-time.monotonic()<240:
                if idx==1 or end-time.monotonic()>INTERVAL:raise TimeoutError("Insufficient safe checkpoint budget")
                break
            if shutil.disk_usage(work).free<12*2**30:raise RuntimeError("Insufficient free disk for safe checkpoint staging")
            c=case("segment-%03d"%idx,"masked",24,chunked=True,deterministic=True,purpose="guarded",updates=100000,fixed_updates=False,train_seconds=115,reference_updates=1,qa_panel=str(panel),qa_baseline=str(qa_baseline))
            res,d=launch(c,"live",cutoff,cap=350,resume=current,expected=expected)
            ready=d/"checkpoint-ready.json"
            if ready.is_file():
                partial=json.loads(ready.read_text());checkpoint=d/"checkpoints"/partial["checkpoint"]["file"]
            if not res:
                summary("WORKER_FAILED",segments=segments,partial=partial if ready.is_file() else None)
                release()
                raise RuntimeError("Guarded worker failed; evidence preserved")
            if not checkpoint or not res["retention_pass"] or res["natural_retries"]!=0 or res["live_exact_replay_pass"] is not True:
                summary("QUALITY_OR_RECOVERY_GATE_FAILED",segments=segments,rejected=res)
                release()
                raise RuntimeError("Guarded gate failed; no continuation")
            expected_new=d/"expected-live-replay.json"
            if not expected_new.is_file():raise RuntimeError("Missing reference")
            refs=json.loads(expected_new.read_text())
            if len(refs)!=c["reference_updates"] or [x["step"] for x in refs]!=list(range(res["step"]+1,res["step"]+1+len(refs))):raise ValueError("Reference identity mismatch")
            segments.append(res);summary("SEGMENT_READY",segments=segments,accepted_step=res["step"])
            remote=release()
            # Preserve all prior immutable remote versions. Retain latest local and
            # restored checkpoint only, prune large old files AFTER verified release.
            if previous_local is not None:previous_local.unlink(missing_ok=True)
            if previous_remote is not None:shutil.rmtree(previous_remote)
            if idx==1:shutil.rmtree(old)
            previous_local=checkpoint;previous_remote=remote
            parent=dict(kind="verified_candidate",sha256=receipts[-1]["checkpoint_sha256"],dataset=DATASET+"/"+str(receipts[-1]["dataset_version"]),step=res["step"])
            current=remote;checkpoint=None;expected=expected_new
            summary("SEGMENT_VERIFIED",segments=segments,accepted_step=res["step"],latest_verified_release=receipts[-1])
            emit("guarded_progress",segment=idx,step=res["step"],training_seconds=sum(x["training_seconds"] for x in segments),new_supervised_tokens=sum(x["supervised_tokens"] for x in segments),verified_releases=len(receipts),elapsed_s=time.monotonic()-start)
        if len(segments)<1:raise RuntimeError("Initial recovery not verified")
        # No new updates after last verified segment. Final evidence-only release
        # references exact final weights and verifies final reports before timeout.
        summary("SESSION_BUDGET_COMPLETE",segments=segments,accepted_step=segments[-1]["step"],training_seconds=sum(x["training_seconds"] for x in segments),new_supervised_tokens=sum(x["supervised_tokens"] for x in segments),latest_verified_release=receipts[-1],session_elapsed_s=time.monotonic()-start)
        release()
        emit("guarded_session_complete",segments=len(segments),step=segments[-1]["step"],training_seconds=sum(x["training_seconds"] for x in segments),new_supervised_tokens=sum(x["supervised_tokens"] for x in segments),elapsed_s=time.monotonic()-start,production_authorized=True)
    except BaseException as e:
        # Fail closed. Never continue training after missed/failed publication.
        atomic_json(root/"failure.json",dict(error_type=type(e).__name__,reason=str(e),last_verified_release=receipts[-1] if receipts else None,production_authorized=True))
        emit("fatal",error_type=type(e).__name__,reason=str(e));raise
if __name__=="__main__":run()
