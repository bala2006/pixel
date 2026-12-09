"""Nonproduction live data pilot; commit source cursor only after synchronized update."""
import argparse,datetime,json,os,random,time,hashlib
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer
from pixel2.training.lab_candidates import LabModel
from pixel2.training.restore import restore_adamw
from pixel2.training.step import synchronized_step
from pixel2.datasets import DOMAINS,pack_rows,row_hash
from pixel2.datasets.live_balanced import LiveCursor,resolve_sources
from pixel2.evaluation.probes import evaluate
from pixel2.quality_guard import retention_failures
from pixel2.research.recorder import atomic_json
from pixel2 import persistent_checkpoint as ck
from convergence_worker import fingerprints,hash_model
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def main():
    p=argparse.ArgumentParser()
    for k in ("inputs","case","output","resume"):p.add_argument("--"+k,required=True)
    p.add_argument("--seconds",type=int,default=350);a=p.parse_args()
    deadline=time.monotonic()+a.seconds;root=Path(a.output);root.mkdir(exist_ok=True)
    inp=json.loads(Path(a.inputs).read_text());spec=json.loads(Path(inp["data"]).read_text());cfg=json.loads(a.case)
    rank=int(os.environ["LOCAL_RANK"]);d=torch.device("cuda",rank);torch.cuda.set_device(d);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    dist.init_process_group("nccl",timeout=datetime.timedelta(seconds=120))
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
        prior=state["identity"].get("kind")=="live-balanced-pilot-v7"
        sources=broadcast((state["identity"]["sources"] if prior else resolve_sources()) if rank==0 else None)
        identity=dict(kind="live-balanced-pilot-v7",sources=sources,source=inp["source"],prepared_sha256=inp["data_sha256"],batch=24,mode="masked",chunked=True,deterministic=True,production_authorized=False)
        if prior and state["identity"]!=identity:raise ValueError("Stream resume identity mismatch")
        cursor=LiveCursor(tok,sources,spec,state["dataset_cursor"] if prior else None) if rank==0 else None
        if rank==0:atomic_json(root/"source-manifest.json",sources)
        log("live_sources",sources=sources,resumed=prior,step=step)
        model=LabModel(False,True).to(d);model.load_state_dict(state["model"],strict=True)
        opt,sched=restore_adamw(model.parameters(),state);scaler=torch.amp.GradScaler("cuda",init_scale=128,growth_interval=1000);scaler.load_state_dict(state["scaler"])
        rs=state["rank_states"][rank];del state
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=False,bucket_cap_mb=25)
        torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        def quality(tag):
            q=dict(zip(("flash","pro"),gather(evaluate(model,spec["held"],tok,d,bool(rank),deadline-12))))
            if rank==0:atomic_json(root/(tag+"-evaluation.json"),q)
            log("live_quality",tag=tag,scores={k:{n:v for n,v in m.items() if n!="samples"} for k,m in q.items()});return q
        # Compare to previously verified deterministic B24 evaluation.
        reference=json.loads((Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v6/observed-results.json").read_text())["quality"][-1]["scores"]
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(d)
        start=time.monotonic();limit=min(start+cfg.get("train_seconds",180),deadline-65)
        nsteps=0;tokens=0;counts={k:0 for k in DOMAINS};records=[]
        while True:
            stop=broadcast(time.monotonic()>=limit if rank==0 else None)
            if stop:break
            t=time.monotonic();rows=broadcast(cursor.plan() if rank==0 else None);wait=time.monotonic()-t
            batch=pack_rows(rows[rank],tok.pad_token_id,d)
            stats=synchronized_step(ddp,opt,scaler,batch,"masked",sched)
            if rank==0:cursor.commit()
            step+=1;nsteps+=1
            domains={k:sum(len(r["ids"])-1-r["start"] for rr in rows for r in rr if r["kind"]==k) for k in DOMAINS};n=sum(domains.values());tokens+=n;total+=n
            for k in DOMAINS:counts[k]+=domains[k]
            mem=gather(dict(rank=rank,allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,reserved_gib=torch.cuda.max_memory_reserved(d)/2**30))
            record=dict(step=step,supervised_tokens=n,total_tokens=total,domain_tokens=domains,source_wait_s=wait,elapsed_s=time.monotonic()-start,rank_memory=mem,lr=opt.param_groups[0]["lr"],**stats)
            records.append(record)
            if rank==0:
                with (root/"metrics.jsonl").open("a") as f:f.write(json.dumps(record,allow_nan=False)+"\n")
                with (root/"sample-ledger.jsonl").open("a") as f:f.write(json.dumps(dict(step=step,rows=[[dict(domain=r["kind"],sha=row_hash(r),start=r["start"]) for r in rr] for rr in rows]))+"\n")
                log("live_update",**record)
            if any(m["reserved_gib"]>13.5 or m["allocated_gib"]>13 for m in mem):raise RuntimeError("Live memory safety gate")
        elapsed=time.monotonic()-start
        if nsteps<1:raise RuntimeError("No committed live updates")
        after=quality("after");fail=retention_failures(reference,after,dict(story=1.30,story_fresh=1.30,fineweb=1.20))
        rng=gather(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(d),python=random.getstate()))
        hashes=gather(hash_model(model))
        if len(set(hashes))!=1:raise RuntimeError("Replica mismatch")
        summary=dict(step=step,updates=nsteps,supervised_tokens=tokens,training_seconds=elapsed,supervised_tps=tokens/elapsed,domain_tokens=counts,peak_memory=records[-1]["rank_memory"],retention_failures=fail,retention_pass=not fail,natural_retries=sum(r["natural_retries"] for r in records),model_sha256=hashes[0],production_authorized=False)
        if rank==0:
            cs=cursor.state_dict();summary["source_offsets"]=cs["offsets"]
            e=ck.write_generation(root/"checkpoints",dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),step=step,total_tokens=total,dataset_cursor=cs,pending_data=cs["pending"],rank_states=rng,sampling_state=dict(seed=731827),identity=identity,metrics=dict(summary=summary,history=records,baseline=reference,final=after),parent_checkpoint=parent),identity)
            _,verified=ck.load_latest(root/"checkpoints")
            if verified!=e:raise ValueError("Live checkpoint verification")
            del _
            summary["checkpoint"]=e;atomic_json(root/"quality-summary.json",summary);log("live_segment_complete",**summary)
        dist.barrier()
    finally:dist.destroy_process_group()
if __name__=="__main__":main()
