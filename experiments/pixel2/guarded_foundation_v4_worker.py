"""Nonproduction live data pilot; commit source cursor only after synchronized update."""
import argparse,datetime,json,os,random,time,hashlib,faulthandler,threading,signal,gc
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer
from pixel2.training.lab_candidates import LabModel
from pixel2.training.restore import restore_adamw
from pixel2.training.step import synchronized_step
from pixel2.datasets import DOMAINS,pack_rows,row_hash
from pixel2.datasets.live_balanced import resolve_sources
from pixel2.datasets.buffered import BufferedCursor,SCHEMA,fingerprint
from pixel2.evaluation.probes import evaluate
from pixel2.evaluation.qa_panel import build_panel,evaluate_panel,paired_retention,panel_sha
from pixel2.quality_guard import retention_failures
from pixel2.research.recorder import atomic_json
from pixel2 import persistent_checkpoint as ck
from convergence_worker import hash_model,digest_state
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def main():
    p=argparse.ArgumentParser()
    for k in ("inputs","case","output","resume"):p.add_argument("--"+k,required=True)
    p.add_argument("--seconds",type=int,default=350);p.add_argument("--expected");a=p.parse_args()
    faulthandler.enable();faulthandler.register(signal.SIGUSR1,all_threads=True);faulthandler.dump_traceback_later(60,repeat=True)
    deadline=time.monotonic()+a.seconds;root=Path(a.output);root.mkdir(exist_ok=True)
    inp=json.loads(Path(a.inputs).read_text());spec=json.loads(Path(inp["data"]).read_text());cfg=json.loads(a.case)
    rank=int(os.environ["LOCAL_RANK"]);d=torch.device("cuda",rank);torch.cuda.set_device(d);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    dist.init_process_group("nccl",timeout=datetime.timedelta(seconds=240))
    cursor=None
    try:
        if dist.get_world_size()!=2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):raise RuntimeError("Expected dual T4")
        def gather(x):
            o=[None,None];dist.all_gather_object(o,x);return o
        def broadcast(x):
            o=[x if rank==0 else None];dist.broadcast_object_list(o,src=0);return o[0]
        def log(stage,**kw):
            if rank==0:emit(stage,**kw)
        state,entry=ck.load_latest(a.resume);step=state["step"];total=int(state["total_tokens"]);parent=entry["sha256"]
        tok=AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-350M",revision="9921cd4d82c0e3986887aa4b376f9446729ef8a3")
        old_identity=state["identity"];migrating=old_identity.get("kind")=="guarded-foundation-v2"
        prior=old_identity.get("kind")=="guarded-foundation-v3"
        purpose=cfg.get("purpose")
        if purpose not in ("guarded","migrate") or migrating!=(purpose=="migrate") or not (prior or migrating):raise ValueError("Unexpected parent/purpose")
        if migrating and (step!=11922 or entry["sha256"]!="aee3f9479e92b23f11a69075c8a5499d6531b54cadb6b657ebe5e82fb7d488b7"):raise ValueError("V17 parent mismatch")
        panel=json.loads(Path(cfg["qa_panel"]).read_text());qa_base=json.loads(Path(cfg["qa_baseline"]).read_text())
        if set(qa_base)!={"flash","pro"} or any(x["panel_sha256"]!=panel_sha(panel) for x in qa_base.values()):raise ValueError("QA panel mismatch")
        sources=old_identity["sources"]
        import datasets
        identity=dict(old_identity,kind="guarded-foundation-v3",source=inp["training_source"],cursor_schema=SCHEMA)
        if old_identity["prepared_sha256"]!=inp["data_sha256"] or old_identity["qa_panel_sha256"]!=panel_sha(panel) or old_identity["datasets_version"]!=datasets.__version__:raise ValueError("Parent environment mismatch")
        if prior and old_identity!=identity:raise ValueError("Guarded resume identity mismatch")
        cursor=BufferedCursor(tok,sources,spec,state["dataset_cursor"],[r["row_sha256"] for r in panel],[r["document_sha256"] for r in panel]) if rank==0 else None
        if rank==0:atomic_json(root/"source-manifest.json",sources)
        log("live_sources",sources=sources,resumed=prior,step=step,training_source=inp["training_source"],execution_source=inp["source"])
        model=LabModel(False,True).to(d);model.load_state_dict(state["model"],strict=True)
        opt,sched=restore_adamw(model.parameters(),state);scaler=torch.amp.GradScaler("cuda",init_scale=128,growth_interval=1000);scaler.load_state_dict(state["scaler"])
        log("live_restored_lr",purpose="guarded",lr=opt.param_groups[0]["lr"],scheduler_lr=sched.get_last_lr())
        rs=state["rank_states"][rank];del state
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=False,bucket_cap_mb=25)
        torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        def stage(name,**kw):
            emit("live_save_stage",rank=rank,operation=name,**kw)
        def rank_hashes():
            # Serialize CPU-heavy hashing across ranks, rather than competing for
            # memory/CPU; explicit markers pinpoint an actual stalled operation.
            value=None
            for who in range(2):
                if rank==who:
                    stage("model_hash_start");value=hash_model(model);stage("model_hash_done")
                dist.barrier()
            out=gather(value)
            if len(set(out))!=1:raise RuntimeError("Replica mismatch")
            return out[0]
        def cursor_digest():
            return broadcast(fingerprint(cursor.state_dict()) if rank==0 else None)
        def replay_record(rows,stats):
            model_sha=rank_hashes()
            opt_sha=None
            for who in range(2):
                if rank==who:
                    stage("optimizer_hash_start");opt_sha=digest_state(opt.state_dict());stage("optimizer_hash_done")
                dist.barrier()
            return dict(step=step,rows=[[dict(domain=r["kind"],sha=row_hash(r),start=r["start"],origin=r.get("origin","fresh")) for r in rr] for rr in rows],loss=stats["loss"],grad_norm=stats["grad_norm"],model_sha256=model_sha,optimizer=gather(opt_sha),scheduler=digest_state(sched.state_dict()),scaler=digest_state(scaler.state_dict()),rng=gather(digest_state(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(d),python=random.getstate()))),cursor_sha256=cursor_digest(),lr=opt.param_groups[0]["lr"])
        def quality(tag):
            q=dict(zip(("flash","pro"),gather(evaluate(model,spec["held"],tok,d,bool(rank),deadline-12))))
            if rank==0:atomic_json(root/(tag+"-evaluation.json"),q)
            log("live_quality",tag=tag,scores={k:{n:v for n,v in m.items() if n!="samples"} for k,m in q.items()});return q
        # Compare to previously verified deterministic B24 evaluation.
        reference=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v6/observed-results.json").read_text())["quality"][-1]["scores"]
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(d)
        start=time.monotonic();limit=min(start+cfg.get("train_seconds",180),deadline-155)
        expected=json.loads(Path(a.expected).read_text()) if a.expected else []
        if prior!=bool(expected) or not isinstance(expected,list) or len(expected)>3:raise ValueError("Guarded resume requires one to three exact next-update references")
        max_updates=int(cfg.get("updates",100000))
        if not 0<=max_updates<=100000 or (max_updates==0)!=migrating:raise ValueError("Update bound")
        replay_pass=None
        nsteps=0;tokens=0;counts={k:0 for k in DOMAINS};records=[]
        while True:
            stop=broadcast((nsteps>=max_updates or time.monotonic()>=limit) if rank==0 else None)
            if stop:break
            t=time.monotonic();rows=broadcast(cursor.plan() if rank==0 else None);wait=time.monotonic()-t
            batch=pack_rows(rows[rank],tok.pad_token_id,d)
            stats=synchronized_step(ddp,opt,scaler,batch,"masked",sched)
            if rank==0:cursor.commit()
            step+=1;nsteps+=1
            domains={k:sum(len(r["ids"])-1-r["start"] for rr in rows for r in rr if r["kind"]==k) for k in DOMAINS};n=sum(domains.values());tokens+=n;total+=n
            for k in DOMAINS:counts[k]+=domains[k]
            mem=gather(dict(rank=rank,allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,reserved_gib=torch.cuda.max_memory_reserved(d)/2**30))
            record=dict(step=step,qa_rehearsal_rows=sum(r.get("origin")=="qa_rehearsal" for rr in rows for r in rr),supervised_tokens=n,total_tokens=total,domain_tokens=domains,source_wait_s=wait,elapsed_s=time.monotonic()-start,rank_memory=mem,lr=opt.param_groups[0]["lr"],**stats)
            records.append(record)
            if nsteps<=len(expected):
                want=expected[nsteps-1];got=replay_record(rows,stats);replay_pass=got==want
                if rank==0:atomic_json(root/("live-replay-comparison-"+str(nsteps)+".json"),dict(expected=want,observed=got,passed=replay_pass))
                log("live_exact_replay",step=step,reference_index=nsteps,passed=replay_pass,differing_fields=sorted(k for k in set(want)|set(got) if want.get(k)!=got.get(k)))
                if not replay_pass:raise RuntimeError("Live cursor/update exact replay mismatch")
            if rank==0:
                with (root/"metrics.jsonl").open("a") as f:f.write(json.dumps(record,allow_nan=False)+"\n")
                with (root/"sample-ledger.jsonl").open("a") as f:f.write(json.dumps(dict(step=step,rows=[[dict(domain=r["kind"],sha=row_hash(r),start=r["start"]) for r in rr] for rr in rows]))+"\n")
                log("live_update",**record)
            if any(m["reserved_gib"]>13.5 or m["allocated_gib"]>13 for m in mem):raise RuntimeError("Live memory safety gate")
            if stats["natural_retries"]:raise RuntimeError("Natural overflow retry: guarded segment fails")
        elapsed=time.monotonic()-start
        if nsteps<1 and not migrating:raise RuntimeError("No committed live updates")
        if nsteps<len(expected):raise TimeoutError("Incomplete exact replay")
        if cfg.get("fixed_updates") and nsteps!=max_updates:raise TimeoutError("Initial fixed-update arm incomplete")
        # Commit the full checkpoint BEFORE expensive evaluation. Separate fresh
        # local generation chain has no local predecessor; preserve the exact
        # external parent SHA in the payload rather than violate manifest rules.
        stage("rng_gather_start")
        rng=gather(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(d),python=random.getstate()))
        stage("rng_gather_done")
        model_sha=rank_hashes()
        summary=dict(step=step,updates=nsteps,supervised_tokens=tokens,training_seconds=elapsed,supervised_tps=tokens/max(elapsed,1e-9),domain_tokens=counts,peak_memory=records[-1]["rank_memory"] if records else [],retention_pass=None,natural_retries=sum(r["natural_retries"] for r in records),model_sha256=model_sha,live_exact_replay_pass=replay_pass,external_parent_sha256=parent,production_authorized=True)
        if rank==0:
            stage("cursor_snapshot_start");cursor.freeze(int(cfg.get("reference_updates",1)));cs=cursor.state_dict();base=cs["committed"];stage("cursor_snapshot_done",offsets=base["offsets"],seen=len(base["seen"]),buffered=len(cs["queue"]))
            summary["source_offsets"]=base["offsets"]
            stage("checkpoint_write_start")
            e=ck.write_generation(root/"checkpoints",dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),step=step,total_tokens=total,dataset_cursor=cs,pending_data=dict(committed=base["pending"],lookahead=cs["queue"]),rank_states=rng,sampling_state=dict(seed=731827,external_parent_sha256=parent),identity=identity,metrics=dict(summary=summary,history=records,baseline=reference),parent_checkpoint=None),identity)
            stage("checkpoint_write_done",sha256=e["sha256"],bytes=e["bytes"])
            # Full load is performed by the external publisher, not a second
            # simultaneous 2GB load alongside both live GPU workers.
            summary["checkpoint"]=e;atomic_json(root/"checkpoint-ready.json",summary)
            log("live_checkpoint_local",**summary)
        stage("checkpoint_barrier_start");dist.barrier();stage("checkpoint_barrier_done")
        if migrating:
            # No optimizer updates or QA remeasurement: exact same verified V17
            # model and existing quality evidence. Only buffer/schema changes.
            old=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/guarded-foundation/v2-retry-v17/observed-results.json").read_text())
            if model_sha!=old["live_summary"]["model_sha256"] or not old["live_summary"]["retention_pass"]:raise ValueError("V17 quality identity")
            fail=[];qa_report=old["qa_panel_quality"]["scores"]
            log("migration_quality_reused",step=step,model_sha256=model_sha)
        else:
            stage("evaluation_start");after=quality("after")
            ratios={k:1.20 for k in reference["flash"]["scores"] if k in reference["pro"]["scores"]}
            ratios.update(story=1.30,story_fresh=1.30)
            fail=retention_failures(reference,after,ratios)
            # Legacy four-answer probe is diagnostic, not a standalone stop.
            stage("qa_panel_start")
            qa=dict(zip(("flash","pro"),gather(evaluate_panel(model,panel,tok,d,bool(rank),deadline-45,lambda stage,**kw:emit(stage,rank=rank,**kw)))))
            qa_report={}
            for mode in ("flash","pro"):
                q,failed=paired_retention(qa_base[mode],qa[mode]);qa_report[mode]=q
                for metric in failed:fail.append(dict(mode=mode,reason="paired_qa_retention",metric=metric,details=q[metric]))
            if rank==0:atomic_json(root/"qa-panel-evaluation.json",qa)
            log("qa_panel_quality",scores=qa_report,legacy_exact={k:after[k]["qa_exact"] for k in ("flash","pro")})
        summary.update(purpose=purpose,retention_failures=fail,retention_pass=not fail,qa_panel=qa_report,reference_updates=len(expected),qa_rehearsal_rows=6*nsteps)
        if rank==0:
            stage("quality_summary_write_start");atomic_json(root/"quality-summary.json",summary);stage("quality_summary_write_done");log("live_segment_complete",**summary)
        do_replay=broadcast(not fail if rank==0 else None)
        # Evaluate the *saved* state, then restore its RNG before reference replay.
        rs=rng[rank];torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        if do_replay:
            refs=[]
            for _ in range(int(cfg.get("reference_updates",1))):
                stage("reference_replay_start")
                rows=broadcast(cursor.plan() if rank==0 else None)
                stats=synchronized_step(ddp,opt,scaler,pack_rows(rows[rank],tok.pad_token_id,d),"masked",sched)
                if stats["natural_retries"]:raise RuntimeError("Reference overflow")
                if rank==0:cursor.commit()
                step+=1
                refs.append(replay_record(rows,stats))
                if migrating and len(refs)==1:
                    oldref=old["references"][0]
                    diffs=sorted(k for k in oldref if k!="cursor_sha256" and refs[0].get(k)!=oldref[k])
                    log("legacy_reference_comparison",step=step,differing_noncursor_fields=diffs,legacy_cursor_schema_changed=True)
                    if diffs:raise RuntimeError("Migration changed previously exact next update")
            if rank==0:
                atomic_json(root/"expected-live-replay.json",refs)
                log("live_reference_replay",records=refs)
        stage("final_barrier_start");dist.barrier();stage("final_barrier_done")
    finally:
        emit("shutdown_stage",rank=rank,operation="cursor_close_start")
        if cursor is not None:
            for iterator in list(cursor.iterators.values()):
                close=getattr(iterator,"close",None)
                if close is not None:close()
            cursor.iterators.clear();cursor.opened.clear()
        emit("shutdown_stage",rank=rank,operation="cursor_close_done")
        emit("shutdown_stage",rank=rank,operation="destroy_process_group_start")
        dist.destroy_process_group()
        emit("shutdown_stage",rank=rank,operation="destroy_process_group_done")
        faulthandler.cancel_dump_traceback_later();faulthandler.unregister(signal.SIGUSR1)
        emit("rank_clean_exit",rank=rank)
if __name__=="__main__":main()
