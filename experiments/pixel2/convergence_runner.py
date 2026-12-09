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
DATASET="sekhar826/pixel-2-convergence-replay-v4-evidence"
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
    def launch(cfg,kind,deadline,cap=100,resume=None):
        d=root/(cfg["id"]+"-"+kind);d.mkdir(exist_ok=False)
        budget=min(cap,int(deadline-time.monotonic()))
        rec=dict(case=cfg,kind=kind,budget_s=budget,state="NOT_RUN")
        attempts.append(rec);atomic_json(root/"attempts.json",attempts)
        if budget<35:rec["reason"]="release_or_session_deadline";atomic_json(root/"attempts.json",attempts);return None,d
        worker=Path(__file__).with_name("convergence_worker.py" if kind in ("quality","replay") else "lab_worker.py")
        env=dict(os.environ,OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
        if cfg.get("deterministic"):env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        if cfg.get("allocator"):env["PYTORCH_CUDA_ALLOC_CONF"]=cfg["allocator"]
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
        # Read historical comparison and exact replay fields from the already verified
        # final evidence version. No download of the 1.94GB candidate for diagnosis.
        historical=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v3/observed-results.json").read_text())
        if any(historical["inputs"][k]!=inp[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Historical input identity differs")
        control=historical["arms"][0];control_eval=historical["quality"][1]["scores"]
        atomic_json(root/"historical-control.json",dict(summary=control,evaluation=control_eval))
        from pixel2.research.qualification_release import cli
        old=work/"historical";old.mkdir()
        try:
            cli(["datasets","download","-d","sekhar826/pixel-2-qualification-v3-evidence/5","-p",str(old),"--unzip","-o"],min(start+600,end-180),120)
            mf=json.loads((old/"release/release-manifest.json").read_text())
            from pixel2.research.qualification_release import verify_expanded
            verify_expanded(old/"release",mf)
            if mf["sequence"]!=5 or mf["checkpoint_sha256"]!="515a7935da16d6a441c55a9a59ac1950c78c7ad02cf4214831d10bd9c548b8e5":raise ValueError("Wrong historical release")
            oldcmp=json.loads((old/"release/evidence/restore-comparison.json").read_text())
            diff=[k for k in set(oldcmp["expected"])|set(oldcmp["observed"] or {}) if oldcmp["expected"].get(k)!=(oldcmp["observed"] or {}).get(k)]
            atomic_json(root/"historical-replay-comparison.json",dict(comparison=oldcmp,differing_fields=sorted(diff)))
            emit("historical_replay_diagnosis",differing_fields=sorted(diff),expected_model_sha256=oldcmp["expected"].get("model_sha256"),observed_model_sha256=(oldcmp["observed"] or {}).get("model_sha256"))
        except (OSError,ValueError,KeyError,RuntimeError,TimeoutError,subprocess.SubprocessError) as exc:
            emit("historical_replay_unavailable",error_type=type(exc).__name__)
        release()
        ratios={k:1.20 for k in control_eval["flash"]["scores"] if k in control_eval["pro"]["scores"]}
        comparisons=[]
        # Fixed 1344-row budget. B16 isolates kernel at identical update count;
        # B24/B32 scaled learning-rate trials are exploratory, not a proof of equivalence.
        configs=[case("chunked-b16","masked",16,chunked=True,updates=42),case("chunked-b24","masked",24,chunked=True,updates=28),case("chunked-b32-lr2","masked",32,chunked=True,updates=21,lr_factor=2.),case("chunked-b24-lr15","masked",24,chunked=True,updates=28,lr_factor=1.5)]
        def compare_arm(cfg,res,d):
            actual=json.loads((d/"after-evaluation.json").read_text())
            matched=res["rows_sha256"]==control["rows_sha256"] and res["supervised_tokens"]==control["supervised_tokens"]
            failures=retention_failures(control_eval,actual,ratios)
            return dict(case=cfg,result=res,matched_rows_and_tokens=matched,quality_failures=failures,quality_pass=matched and res["retention_pass"] and not failures and res["natural_retries"]==0,thresholds=ratios)
        for cfg in configs:
            cutoff=next_deadline(start,last,end)-150
            if cutoff-time.monotonic()<160:
                release();cutoff=next_deadline(start,last,end)-150
            res,d=launch(cfg,"quality",cutoff,cap=200)
            if res:comparisons.append(compare_arm(cfg,res,d))
            atomic_json(root/"convergence-comparisons.json",comparisons)
            emit("convergence_comparison",case=cfg["id"],result=comparisons[-1] if res else None)
        # Extra matched-update arm, deliberately different token budget; not ranked
        # as matched-token quality. 42 B32 updates use 2688 rows without pool wrap.
        cutoff=next_deadline(start,last,end)-150
        if cutoff-time.monotonic()<180:release();cutoff=next_deadline(start,last,end)-150
        more,md=launch(case("chunked-b32-matched-updates","masked",32,chunked=True,updates=42),"quality",cutoff,cap=200)
        if more:atomic_json(root/"matched-update-arm.json",dict(result=more,scope="42 updates; different token budget; not matched-token ranking"))
        passing=sorted((x for x in comparisons if x["quality_pass"]),key=lambda x:x["result"]["supervised_tps"],reverse=True)
        summary("CONVERGENCE_TESTED",comparisons=comparisons,matched_update=more,selected=passing[0]["case"] if passing else None)
        release()
        if not passing:
            emit("qualification_complete",quality_pass=False,exact_replay_pass=False,production_authorized=False);return
        # Qualify the fastest quality-passing configuration under deterministic
        # algorithms, fixed SDPA backend and stable DDP gradient layout.
        cfg=changed(passing[0]["case"],"deterministic-candidate",deterministic=True,save=True)
        cutoff=next_deadline(start,last,end)-520
        candidate,qd=launch(cfg,"quality",cutoff,cap=300)
        if not candidate:
            summary("DETERMINISTIC_ARM_INCONCLUSIVE",comparisons=comparisons);release();return
        checkpoint=qd/"checkpoints"/candidate["checkpoint"]["file"]
        det=compare_arm(cfg,candidate,qd)
        summary("DETERMINISTIC_CANDIDATE",comparisons=comparisons,deterministic=det)
        remote=release()
        replay,rd=launch(cfg,"replay",next_deadline(start,last,end)-150,cap=150,resume=remote)
        expected=json.loads((qd/"expected-replay.json").read_text())
        replay_pass=bool(replay and replay==expected)
        differences=sorted(k for k in set(expected)|set(replay or {}) if expected.get(k)!=(replay or {}).get(k))
        atomic_json(root/"restore-comparison.json",dict(expected=expected,observed=replay,exact_replay_pass=replay_pass,differing_fields=differences))
        emit("replay_diagnosis",exact_replay_pass=replay_pass,differing_fields=differences)
        summary("BOUNDED_QUALIFICATION_COMPLETE" if det["quality_pass"] and replay_pass else "QUALIFICATION_INCONCLUSIVE",comparisons=comparisons,deterministic=det,exact_replay_pass=replay_pass,differing_fields=differences)
        parent=dict(kind="verified_candidate",sha256=receipts[-1]["checkpoint_sha256"],dataset=DATASET+"/"+str(receipts[-1]["dataset_version"]),step=candidate["step"],original_parent=parent)
        checkpoint=None;release()
        emit("qualification_complete",quality_pass=det["quality_pass"],exact_replay_pass=replay_pass,production_authorized=False)
    except BaseException as e:
        # Fail closed. Never continue training after missed/failed publication.
        atomic_json(root/"failure.json",dict(error_type=type(e).__name__,reason=str(e),last_verified_release=receipts[-1] if receipts else None,production_authorized=False))
        emit("fatal",error_type=type(e).__name__,reason=str(e));raise
if __name__=="__main__":run()
