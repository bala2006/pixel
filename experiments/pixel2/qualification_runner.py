"""Consolidated qualification: measured memory, quality, durable release, replay.
No production training or pool wraparound. All deadline failures are retained.
"""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from lab_runner import prepare,case,changed,safe_result
from pixel2.research.recorder import atomic_json
from pixel2.research.qualification_release import publish,INTERVAL,digest,cli
from pixel2.quality_guard import retention_failures

DATA_SHA="710763ca0bd2e9934a7cb4d4df7e6d3aacc2bcf8d6b6c4d52c4fb8df4e9a0379"
MANIFEST_SHA="5c6558072e84ae45970d6a040b3fd73a18d1254c8521f2d8c3351816ae273588"
DATASET="sekhar826/pixel-2-qualification-v4-evidence"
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
def replay_differences(expected,observed):
    if observed is None:return ["missing_observed"]
    diff=[]
    for k in sorted(set(expected)|set(observed)):
        if expected.get(k)==observed.get(k):continue
        if k in ("pre","post") and isinstance(expected.get(k),list) and isinstance(observed.get(k),list) and len(expected[k])==len(observed[k]):
            for i,(a,b) in enumerate(zip(expected[k],observed[k])):
                diff.extend(k+".rank"+str(i)+"."+j for j in sorted(set(a)|set(b)) if a.get(j)!=b.get(j))
        else:diff.append(k)
    return diff

def compare_quality(control,candidate,control_eval,candidate_eval,matched=True):
    ratios={k:1.20 for k in control_eval["flash"]["scores"] if k in control_eval["pro"]["scores"]}
    differences=retention_failures(control_eval,candidate_eval,ratios)
    same=control["rows_sha256"]==candidate["rows_sha256"] and control["supervised_tokens"]==candidate["supervised_tokens"]
    passed=bool((same or not matched) and control["retention_pass"] and candidate["retention_pass"] and not differences and candidate["natural_retries"]==0)
    return dict(matched_rows_and_tokens=same,matched_required=matched,quality_pass=passed,relative_quality_failures=differences,thresholds=ratios,control=control,candidate=candidate)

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
    def launch(cfg,kind,deadline,cap=100,resume=None):
        d=root/(cfg["id"]+"-"+kind);d.mkdir(exist_ok=False)
        budget=min(cap,int(deadline-time.monotonic()))
        rec=dict(case=cfg,kind=kind,budget_s=budget,state="NOT_RUN")
        attempts.append(rec);atomic_json(root/"attempts.json",attempts)
        if budget<35:rec["reason"]="release_or_session_deadline";atomic_json(root/"attempts.json",attempts);return None,d
        worker=Path(__file__).with_name("qualification_worker.py" if kind in ("quality","replay") else "lab_worker.py")
        env=dict(os.environ,OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
        if cfg.get("allocator"):env["PYTORCH_CUDA_ALLOC_CONF"]=cfg["allocator"]
        if cfg.get("deterministic"):env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2",str(worker),"--inputs",str(inputs),"--case",json.dumps(cfg),"--output",str(d)]
        if kind in ("parity","profile"):cmd+=["--"+kind]
        if kind in ("quality","replay"):cmd+=["--seconds",str(budget-5)]
        if resume:cmd+=["--resume",str(resume)]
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
            file=d/{"benchmark":"result.json","parity":"parity.json","profile":"result.json","quality":"quality-summary.json","replay":"replay.json"}[kind]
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
        atomic_json(root/"summary.json",dict(state=state,source=source,attempts=len(attempts),receipts=receipts,production_authorized=False,streaming="NOT_RUN: finite prepared pool",sustained_15_30_min="NOT_RUN: finite prepared pool",**kw))
    try:
        # Prior results are immutable; retain measured screening and V3 outcomes.
        reports=prior_reports(PRIOR,inp)
        atomic_json(root/"prior-screening-results.json",dict(cases=reports,scope="historical, not repeated"))
        prior3=PRIOR.parent.parent/"v3"/"observed-results.json"
        previous=json.loads(prior3.read_text())
        if previous["kernel_id"]!=150752625 or previous["version"]!=3 or any(previous["inputs"][k]!=inp[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Prior V3 identity mismatch")
        atomic_json(root/"prior-v3-summary.json",dict(comparisons=previous["comparisons"],arms=previous["arms"],completion=previous["completion"]))
        summary("PRIOR_RESULTS_REUSED");release()
        # Retrieve the exact old comparison (no weights in v5) for diagnosis.
        prior_dir=work/"prior-v3";prior_dir.mkdir()
        try:
            cli(["datasets","download","-d","sekhar826/pixel-2-qualification-v3-evidence/5","-p",str(prior_dir),"--unzip","-o"],min(next_deadline(start,last,end)-200,time.monotonic()+100),100)
            mf=json.loads((prior_dir/"release/release-manifest.json").read_text())
            name="evidence/restore-comparison.json";f=prior_dir/"release"/name
            if digest(f)!=mf["files"][name]:raise ValueError("Prior comparison member checksum")
            old=json.loads(f.read_text())
            diff=replay_differences(old["expected"],old["observed"])
            atomic_json(root/"prior-replay-diagnosis.json",dict(differences=diff,scope="V3 archived comparison; member checked against remote manifest"))
            emit("prior_replay_diagnosis",differences=diff)
        except (OSError,ValueError,KeyError,RuntimeError,TimeoutError,subprocess.SubprocessError) as ex:
            emit("prior_replay_diagnosis_unavailable",error_type=type(ex).__name__)
        # Corrected scheduler restoration affects fresh arms too. Rebuild a control
        # instead of comparing against a trajectory with the old restore bug.
        ctrl=case("control-b16","baseline",16,updates=42)
        control,cd=launch(ctrl,"quality",next_deadline(start,last,end)-180,cap=240)
        if not control:
            summary("CONTROL_INCONCLUSIVE");release();return
        control_eval=json.loads((cd/"after-evaluation.json").read_text())
        summary("CONTROL_EVALUATED",control=control);release()
        # Matched rows and tokens, no wrap. B16 isolates objective; B24 and B32
        # test batch scaling. B32 unscaled isolates multiplier vs prior hypothesis.
        configs=[case("chunked-b16","masked",16,chunked=True,updates=42),
                 case("chunked-b24","masked",24,chunked=True,updates=28,lr_multiplier=1.5),
                 case("chunked-b32-unscaled","masked",32,chunked=True,updates=21),
                 case("chunked-b32-sqrt","masked",32,chunked=True,updates=21,lr_multiplier=2**.5),
                 case("chunked-b32-linear","masked",32,chunked=True,updates=21,lr_multiplier=2.0)]
        comparisons=[]
        for cfg in configs:
            if min(end,next_deadline(start,last,end))-time.monotonic()<420:
                if end-time.monotonic()<650:break
                release()
            result,qd=launch(cfg,"quality",next_deadline(start,last,end)-180,cap=200)
            if result:
                q=compare_quality(control,result,control_eval,json.loads((qd/"after-evaluation.json").read_text()))
                comparisons.append(q);emit("convergence_comparison",case=cfg["id"],quality_pass=q["quality_pass"],matched=q["matched_rows_and_tokens"],failures=q["relative_quality_failures"],tps=result["supervised_tps"])
            atomic_json(root/"convergence-comparisons.json",comparisons)
        summary("MATCHED_TOKEN_EVALUATED",comparisons=comparisons);release()
        # Same optimizer update count, twice the rows. Diagnostic only, NOT an
        # alternative matched-data pass; reuse the common non-wrapping pool.
        if end-time.monotonic()>1000:
            cfg=case("chunked-b32-matched-updates","masked",32,chunked=True,updates=42)
            result,qd=launch(cfg,"quality",next_deadline(start,last,end)-180,cap=240)
            if result:
                q=compare_quality(control,result,control_eval,json.loads((qd/"after-evaluation.json").read_text()),matched=False)
                atomic_json(root/"matched-update-diagnostic.json",q)
                emit("matched_update_diagnostic",quality_pass=q["quality_pass"],matched_rows=q["matched_rows_and_tokens"],failures=q["relative_quality_failures"],tps=result["supervised_tps"])
            release()
        eligible=[q for q in comparisons if q["quality_pass"]]
        if not eligible:
            summary("NO_MATCHED_TOKEN_QUALITY_WINNER",comparisons=comparisons);release();return
        winner=max(eligible,key=lambda q:q["candidate"]["supervised_tps"])
        cand=changed(winner["candidate"]["case"],"selected-recovery",save=True)
        # Separate full-state rerun of the winner with identical settings.
        # Reserve the verified ~500s full publication window.
        candidate,qd=launch(cand,"quality",next_deadline(start,last,end)-520,cap=300)
        if not candidate or not candidate.get("checkpoint"):
            summary("RECOVERY_CANDIDATE_INCONCLUSIVE",selected=cand,comparisons=comparisons);release();return
        checkpoint=qd/"checkpoints"/candidate["checkpoint"]["file"]
        q=compare_quality(control,candidate,control_eval,json.loads((qd/"after-evaluation.json").read_text()))
        atomic_json(root/"selected-quality-comparison.json",q)
        summary("RECOVERY_CANDIDATE_SAVED",selected=cand,quality=q)
        remote=release()
        replay,rd=launch(cand,"replay",next_deadline(start,last,end)-180,cap=140,resume=remote)
        expected=json.loads((qd/"expected-replay.json").read_text())
        differences=replay_differences(expected,replay)
        replay_pass=not differences
        atomic_json(root/"restore-comparison.json",dict(expected=expected,observed=replay,differences=differences,exact_replay_pass=replay_pass))
        emit("restore_comparison",differences=differences,exact_replay_pass=replay_pass)
        parent=dict(kind="verified_candidate",sha256=receipts[-1]["checkpoint_sha256"],dataset=DATASET+"/"+str(receipts[-1]["dataset_version"]),step=candidate["step"],original_parent=parent)
        checkpoint=None
        summary("BOUNDED_QUALIFICATION_COMPLETE" if q["quality_pass"] and replay_pass else "QUALIFICATION_INCONCLUSIVE",selected=cand,quality=q,exact_replay_pass=replay_pass,comparisons=comparisons)
        release()
        emit("qualification_complete",quality_pass=q["quality_pass"],exact_replay_pass=replay_pass,production_authorized=False)
    except BaseException as e:
        # Fail closed. Never continue training after missed/failed publication.
        atomic_json(root/"failure.json",dict(error_type=type(e).__name__,reason=str(e),last_verified_release=receipts[-1] if receipts else None,production_authorized=False))
        emit("fatal",error_type=type(e).__name__,reason=str(e));raise
if __name__=="__main__":run()
