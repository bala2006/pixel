"""Shared, bounded prepared-data DDP candidate; production mode is deliberately disabled.

Invoke via torch.distributed.run. Inputs must be locally retrieved, pinned and
authenticated before launch. This does not publish or promote checkpoints.
"""
from __future__ import annotations
import argparse,datetime,hashlib,json,math,os,random,time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .objectives import BalancedModel
from .step import synchronized_step
from ..datasets import DOMAINS,BalancedCursor,pack_rows,row_hash
from ..evaluation.probes import evaluate
from ..quality_guard import retention_failures
from ..research.recorder import AttemptRecorder,atomic_json
from .. import persistent_checkpoint as ck

PARENT_SHA="2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952"
TOKENIZER_REV="9921cd4d82c0e3986887aa4b376f9446729ef8a3"
def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()
def validate_config(c):
    if c.get("schema_version")!=1 or c.get("mode") not in ("smoke","benchmark") or c.get("production_authorized") is not False:
        raise ValueError("Only bounded, nonproduction experiments are enabled")
    if c.get("world_size")!=2 or c.get("sequence_length")!=128 or c.get("precision")!="fp16":
        raise ValueError("Expected validated experimental topology")
    if c.get("objective") not in ("baseline","weighted","masked") or type(c.get("max_updates")) is not int or not 1<=c["max_updates"]<=100:
        raise ValueError("Unsupported objective or budget")
    if type(c.get("batch_per_rank")) is not int or not 7<=c["batch_per_rank"]<=48 or c.get("parent_step")!=11886 or c.get("parent_sha256")!=PARENT_SHA:
        raise ValueError("Unsupported batch or parent")
    if c.get("learning_rate")!=.0001 or set(c.get("domain_weights",{}))!=set(DOMAINS) or any(not math.isclose(v,1/7,rel_tol=1e-12) for v in c["domain_weights"].values()):
        raise ValueError("Objective or optimizer identity changed")
    return c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("config","prepared","prepared-sha256","parent","output","attempt"):p.add_argument("--"+k,required=True)
    p.add_argument("--seconds",type=int,default=400)
    p.add_argument("--restore-local",action="store_true",help="Restore from an independently verified local candidate chain; creates a new attempt.")
    p.add_argument("--checkpoint-root",required=True)
    args=p.parse_args()
    if not 1<=args.seconds<=480:raise ValueError("Prepared-pilot runtime cap is 480 seconds")
    deadline=time.monotonic()+args.seconds
    c=validate_config(json.loads(Path(args.config).read_text()))
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for this entrypoint")
    rank=int(os.environ["LOCAL_RANK"]);device=torch.device("cuda",rank);torch.cuda.set_device(device)
    dist.init_process_group("nccl",timeout=datetime.timedelta(seconds=90))
    recorder=None
    def gather(v):
        result=[None]*2;dist.all_gather_object(result,v);return result
    try:
        if dist.get_world_size()!=2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):raise RuntimeError("Expected dual T4")
        if digest(args.prepared)!=args.prepared_sha256 or digest(args.parent)!=PARENT_SHA:raise ValueError("Input SHA mismatch")
        spec=json.loads(Path(args.prepared).read_text())
        if len(spec["held"])!=272:raise ValueError("Unexpected prepared dev size")
        source_root=Path(__file__).resolve().parents[1]
        identity=dict(schema_version=1,kind="balanced-prepared-candidate",parent_sha256=PARENT_SHA,prepared_sha256=args.prepared_sha256,config=c,source_sha256={str(x.relative_to(source_root)):digest(x) for x in sorted(source_root.rglob("*.py"))},tokenizer_revision=TOKENIZER_REV)
        cp_root=Path(args.checkpoint_root)
        if args.restore_local:
            state,previous=ck.load_latest(cp_root)
            if state["identity"]!=identity:raise ValueError("Candidate restore identity mismatch")
            if ck._read_manifest(cp_root)["generations"][0]!=previous:raise ValueError("Fallback recovery requires explicit manifest repair")
            parent=previous["sha256"]
            start_step=int(state["step"])
            cursor_state=state["dataset_cursor"]
        else:
            if (cp_root/"manifest.json").exists():raise ValueError("Fresh chain required")
            state=torch.load(args.parent,map_location="cpu",weights_only=False)
            if state["step"]!=11886:raise ValueError("Wrong parent step")
            parent=None;start_step=11886;cursor_state=None
        cursor=BalancedCursor(spec["train"],c["batch_per_rank"],2,c["seed"],spec["base_index"],spec["held"],cursor_state)
        if start_step!=11886+cursor.step:raise ValueError("Step/cursor mismatch")
        if cursor.step>=c["max_updates"]:raise ValueError("No candidate updates remaining")
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-350M",revision=TOKENIZER_REV)
        model=BalancedModel().to(device);model.fast_head=True;model.load_state_dict(state["model"],strict=True)
        opt=torch.optim.AdamW(model.parameters(),lr=c["learning_rate"],fused=True);opt.load_state_dict(state["optimizer"])
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40));scheduler.load_state_dict(state["scheduler"])
        scaler=torch.amp.GradScaler("cuda",init_scale=128,growth_interval=1000);scaler.load_state_dict(state["scaler"])
        rs=state["rank_states"][rank];torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],device);random.setstate(rs["python"])
        total=int(state["total_tokens"])
        baseline=state["metrics"]["baseline"] if args.restore_local else None
        previous_counts=state["metrics"]["domain_supervised_tokens"] if args.restore_local else {k:0 for k in DOMAINS}
        del state
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
        if rank==0:
            recorder=AttemptRecorder(args.output,"balanced-prepared",args.attempt,dict(parent_sha256=PARENT_SHA,prepared_sha256=args.prepared_sha256,start_step=start_step,scope="prepared candidate only",production_authorized=False))
            recorder.write("config.json",c);recorder.write("model-manifest.json",identity)
            recorder.write("data-manifest.json",dict(prepared_sha256=args.prepared_sha256,pool_identity=cursor.identity,counts={k:len(spec["train"][k]) for k in DOMAINS},held=len(spec["held"]),source="verified caller-supplied prepared artifact; retain original source manifest separately"))
            recorder.write("environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,world_size=2,gpus=[torch.cuda.get_device_name(i) for i in range(2)]))
        def quality(tag):
            report=evaluate(model,spec["held"],tok,device,bool(rank),deadline-30)
            reports=gather(report);result=dict(zip(("flash","pro"),reports))
            if rank==0:
                atomic_json(recorder.path/(tag+"-evaluation.json"),result)
                recorder.event("evaluation",tag=tag,metrics={k:{a:v for a,v in m.items() if a!="samples"} for k,m in result.items()})
            return result
        if baseline is None:baseline=quality("baseline")
        counts=dict(previous_counts);training_start=time.monotonic();new_tokens=0
        while cursor.step<c["max_updates"]:
            if time.monotonic()>deadline-100:raise TimeoutError("Insufficient pilot budget for evaluation and checkpoint")
            planned=cursor.plan();rows=planned.rank_rows[rank]
            batch=pack_rows(rows,tok.pad_token_id,device)
            metrics=synchronized_step(ddp,opt,scaler,batch,c["objective"],scheduler,inject_first=(cursor.step==0 and c["mode"]=="smoke"))
            cursor.commit(planned)
            batch_counts=gather(batch["counts"])
            n=sum(sum(x.values()) for x in batch_counts);new_tokens+=n;total+=n
            for k in DOMAINS:counts[k]+=sum(x[k] for x in batch_counts)
            step=11886+cursor.step
            stats=gather(dict(rank=rank,allocated_gib=torch.cuda.memory_allocated(device)/2**30,reserved_gib=torch.cuda.max_memory_reserved(device)/2**30))
            if rank==0:
                recorder.event("update",step=step,global_supervised_tokens=new_tokens,domain_supervised_tokens=counts.copy(),training_elapsed_s=time.monotonic()-training_start,rank_memory=stats,**metrics)
                if cursor.step%10==0:print(json.dumps(dict(stage="update",step=step,tokens=new_tokens,loss=metrics["loss"])),flush=True)
                # Row hashes + masks are sufficient for identifying prepared inputs; original rows remain private.
                with (recorder.path/"sample-ledger.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(dict(step=step,ranks=[[dict(domain=r["kind"],row_sha256=row_hash(r),label_start=r["start"]) for r in rs] for rs in planned.rank_rows]))+"\n")
        seconds=time.monotonic()-training_start
        final=quality("final")
        failures=retention_failures(baseline,final,dict(story=1.30,story_fresh=1.30,fineweb=1.20))
        h=hashlib.sha256()
        for value in model.state_dict().values():h.update(value.detach().cpu().contiguous().numpy().tobytes())
        hashes=gather(h.hexdigest())
        if len(set(hashes))!=1:raise RuntimeError("Model replicas diverged")
        rank_states=gather(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device),python=random.getstate()))
        if rank==0:
            entry=ck.write_generation(cp_root,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),step=11886+cursor.step,total_tokens=total,dataset_cursor=cursor.state_dict(),pending_data=[],rank_states=rank_states,sampling_state={"seed":c["seed"],"base_index":spec["base_index"]},identity=identity,metrics=dict(baseline=baseline,domain_supervised_tokens=counts),parent_checkpoint=parent),identity)
            saved,verified=ck.load_latest(cp_root)
            assert verified==entry and saved["dataset_cursor"]==cursor.state_dict();del saved
            recorder.write("checkpoints.json",dict(state="LOCAL_ONLY",generations=[entry],production_authorized=False))
            result=dict(updates=11886+cursor.step-start_step,step=11886+cursor.step,new_supervised_tokens=new_tokens,training_seconds=seconds,supervised_tps=new_tokens/seconds,retention_pass=not failures,quality_failures=failures,model_sync_sha256=hashes[0],local_checkpoint_sha256=entry["sha256"],production_authorized=False)
            recorder.write("evaluation-summary.json",result)
            recorder.finish("COMPLETE",**result);print(json.dumps(dict(stage="complete",**result)),flush=True)
        dist.barrier()
    except BaseException as e:
        if recorder is not None and not recorder.finished:recorder.finish("FAILED",error_type=type(e).__name__)
        raise
    finally:
        dist.destroy_process_group()
if __name__=="__main__":main()
