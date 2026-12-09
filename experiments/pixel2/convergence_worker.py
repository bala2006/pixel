"""Matched-data quality arm and independent checkpoint replay; prepared pool only."""
import argparse,copy,datetime,hashlib,json,os,random,time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pixel2.training.lab_candidates import LabModel
from pixel2.training.step import synchronized_step
from pixel2.datasets import BalancedCursor,DOMAINS,pack_rows,row_hash
from pixel2.evaluation.probes import evaluate
from pixel2.quality_guard import retention_failures
from pixel2.research.recorder import atomic_json
from pixel2 import persistent_checkpoint as ck

def hash_model(model):
    h=hashlib.sha256()
    for v in model.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def digest_state(value):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            y=x.detach().cpu().contiguous()
            h.update(str(y.dtype).encode());h.update(str(tuple(y.shape)).encode());h.update(y.numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(repr(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            h.update(str(len(x)).encode())
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(value);return h.hexdigest()
def fingerprints(model,opt,sched,scaler,cur,d):
    return dict(model=hash_model(model),optimizer=digest_state(opt.state_dict()),scheduler=digest_state(sched.state_dict()),scaler=digest_state(scaler.state_dict()),cursor=cur.state_dict(),rng=digest_state(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(d),python=random.getstate())))
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def main():
    p=argparse.ArgumentParser()
    for k in ("inputs","case","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--resume");p.add_argument("--seconds",type=int,default=240);a=p.parse_args()
    deadline=time.monotonic()+a.seconds;root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    inputs=json.loads(Path(a.inputs).read_text());c=json.loads(a.case)
    spec=json.loads(Path(inputs["data"]).read_text())
    rank=int(os.environ["LOCAL_RANK"]);d=torch.device("cuda",rank);torch.cuda.set_device(d);torch.set_num_threads(1)
    if c.get("deterministic"):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    dist.init_process_group("nccl",timeout=datetime.timedelta(seconds=180))
    try:
        if dist.get_world_size()!=2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):raise RuntimeError("Expected dual T4")
        def gather(v):
            out=[None,None];dist.all_gather_object(out,v);return out
        def log(stage,**kw):
            if rank==0:emit(stage,**kw)
        identity=dict(kind="qualification-candidate",source=inputs["source"],parent_sha256=inputs["parent_sha256"],prepared_sha256=inputs["data_sha256"],case=c)
        state,entry=ck.load_latest(a.resume) if a.resume else (torch.load(inputs["parent"],map_location="cpu",weights_only=False),None)
        if entry and state["identity"]!=identity:raise ValueError("Resume identity mismatch")
        cur=BalancedCursor(spec["train"],c["batch"],2,731827,spec["base_index"],spec["held"],state["dataset_cursor"] if entry else None)
        if state["step"]!=11886+cur.step:raise ValueError("Step mismatch")
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-350M",revision="9921cd4d82c0e3986887aa4b376f9446729ef8a3")
        model=LabModel(False,c.get("chunked",False)).to(d);model.load_state_dict(state["model"],strict=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,fused=True);opt.load_state_dict(state["optimizer"])
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40));sched.load_state_dict(state["scheduler"])
        if not entry and c.get("lr_factor",1.)!=1.:
            factor=c["lr_factor"]
            if factor not in (1.5,2.):raise ValueError("Unsupported exploratory LR factor")
            for group in opt.param_groups:
                group["lr"]*=factor;group["initial_lr"]*=factor
            sched.base_lrs=[lr*factor for lr in sched.base_lrs]
            sched._last_lr=[g["lr"] for g in opt.param_groups]
        scaler=torch.amp.GradScaler("cuda",init_scale=128,growth_interval=1000);scaler.load_state_dict(state["scaler"])
        rs=state["rank_states"][rank];torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        total=int(state["total_tokens"]);initial_total=total
        del state;ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=not c.get("deterministic",False),bucket_cap_mb=25)
        # Restore RNG after DDP construction, not before it.
        torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        def replay_record(stats,rows,pre):
            post=gather(fingerprints(model,opt,sched,scaler,cur,d))
            return dict(step=11886+cur.step,row_identity=rows,loss=stats["loss"],grad_norm=stats["grad_norm"],scale=scaler.get_scale(),lr=opt.param_groups[0]["lr"],pre=pre,post=post)
        if a.resume:replay_pre=gather(fingerprints(model,opt,sched,scaler,cur,d))
        def quality(tag):
            r=evaluate(model,spec["held"],tok,d,bool(rank),deadline-15)
            result=dict(zip(("flash","pro"),gather(r)))
            if rank==0:atomic_json(root/(tag+"-evaluation.json"),result);log("quality",tag=tag,scores={k:{n:v for n,v in m.items() if n!="samples"} for k,m in result.items()})
            return result
        if not a.resume:
            # Reuse the identical verified parent dev evaluation unless deterministic
            # kernels change the evaluation configuration; run actual final eval.
            if c.get("deterministic"):before=quality("before")
            else:
                prior=Path(__file__).resolve().parents[2]/"research/pixel2/runs/qualification/v3/observed-results.json"
                evidence=json.loads(prior.read_text())
                if any(evidence["inputs"][k]!=inputs[k] for k in ("parent_sha256","data_sha256","manifest_sha256")):raise ValueError("Prior parent eval mismatch")
                before=evidence["quality"][0]["scores"]
                if rank==0:atomic_json(root/"before-evaluation.json",before)
                log("parent_evaluation_reused",source="qualification/v3")
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(d)
        plan_hashes=[];metrics=[];train_start=time.monotonic()
        steps=1 if a.resume else c["updates"]
        for i in range(steps):
            if time.monotonic()>deadline-40:raise TimeoutError("Quality arm deadline")
            plan=cur.plan();batch=pack_rows(plan.rank_rows[rank],tok.pad_token_id,d)
            stats=synchronized_step(ddp,opt,scaler,batch,c["mode"],sched,inject_first=(not a.resume and i==0 and c.get("inject",False)))
            cur.commit(plan);torch.cuda.synchronize(d)
            if c.get("empty_cache_every",0) and cur.step%c["empty_cache_every"]==0:torch.cuda.empty_cache()
            n=sum(len(r["ids"])-1-r["start"] for rows in plan.rank_rows for r in rows);total+=n
            rows=[dict(domain=r["kind"],sha=row_hash(r),start=r["start"]) for rr in plan.rank_rows for r in rr]
            plan_hashes.extend(rows)
            mem=gather(dict(rank=rank,allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,reserved_gib=torch.cuda.max_memory_reserved(d)/2**30,inactive_split_gib=torch.cuda.memory_stats(d).get("inactive_split_bytes.all.current",0)/2**30))
            report=dict(step=11886+cur.step,tokens=n,total_tokens=total,lr=opt.param_groups[0]["lr"],rank_memory=mem,domain_supervised_tokens={k:sum(len(r["ids"])-1-r["start"] for rr in plan.rank_rows for r in rr if r["kind"]==k) for k in DOMAINS},rows=rows,**stats)
            metrics.append(report)
            if rank==0:
                with (root/"metrics.jsonl").open("a") as f:f.write(json.dumps(report,allow_nan=False)+"\n")
                log("update",**{k:v for k,v in report.items() if k!="rows"})
            if any(m["reserved_gib"]>13.5 or m["allocated_gib"]>13 for m in mem):raise RuntimeError("Memory safety gate exceeded")
        training_seconds=time.monotonic()-train_start
        hashes=gather(hash_model(model))
        if len(set(hashes))!=1:raise RuntimeError("Model replicas differ")
        if a.resume:
            record=replay_record(metrics[-1],plan_hashes,replay_pre)
            if rank==0:atomic_json(root/"replay.json",record)
            log("resume_complete",record=record);return
        after=quality("after")
        failures=retention_failures(before,after,dict(story=1.30,story_fresh=1.30,fineweb=1.20))
        rank_states=gather(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(d),python=random.getstate()))
        if rank==0:
            summary=dict(case=c,step=11886+cur.step,supervised_tokens=total-initial_total,training_seconds=training_seconds,supervised_tps=(total-initial_total)/training_seconds,rows_sha256=hashlib.sha256(json.dumps(sorted(plan_hashes,key=lambda r:(r["domain"],r["sha"],r["start"])),sort_keys=True).encode()).hexdigest(),retention_failures=failures,retention_pass=not failures,model_sha256=hashes[0],peak_memory=metrics[-1]["rank_memory"],natural_retries=sum(m["natural_retries"] for m in metrics),production_authorized=False)
            if c.get("save"):
                e=ck.write_generation(root/"checkpoints",dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),step=11886+cur.step,total_tokens=total,dataset_cursor=cur.state_dict(),pending_data=[],rank_states=rank_states,sampling_state=dict(seed=731827,base_index=spec["base_index"]),identity=identity,metrics=dict(summary=summary,history=metrics,baseline=before,final=after),parent_checkpoint=None),identity)
                s,verified=ck.load_latest(root/"checkpoints")
                if verified!=e or s["dataset_cursor"]!=cur.state_dict():raise ValueError("Local checkpoint verify")
                del s;summary["checkpoint"]=e
            atomic_json(root/"quality-summary.json",summary);log("quality_complete",**summary)
        dist.barrier()
        # Compute next update on uninterrupted state for comparison with a new process.
        if c.get("save"):
            pre=gather(fingerprints(model,opt,sched,scaler,cur,d))
            plan=cur.plan();batch=pack_rows(plan.rank_rows[rank],tok.pad_token_id,d);stats=synchronized_step(ddp,opt,scaler,batch,c["mode"],sched);cur.commit(plan)
            hashes=gather(hash_model(model));rows=[dict(domain=r["kind"],sha=row_hash(r),start=r["start"]) for rr in plan.rank_rows for r in rr]
            record=replay_record(stats,rows,pre)
            if rank==0:atomic_json(root/"expected-replay.json",record)
            log("uninterrupted_replay",record=record)
    finally:dist.destroy_process_group()
if __name__=="__main__":main()
