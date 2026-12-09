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
from pixel2.training.restore_state import restore_training_state

def hash_model(model):
    h=hashlib.sha256()
    for v in model.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def hash_tree(obj):
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,torch.Tensor):
            t=x.detach().cpu().contiguous();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(repr(k).encode());add(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(str(len(x)).encode())
            for a in x:add(a)
        else:h.update(repr(x).encode())
    add(obj);return h.hexdigest()
def replay_state(model,opt,sched,scaler,cur,d):
    return dict(model_sha256=hash_model(model),optimizer_sha256=hash_tree(opt.state_dict()),scheduler_sha256=hash_tree(sched.state_dict()),scaler_sha256=hash_tree(scaler.state_dict()),cursor_sha256=hash_tree(cur.state_dict()),rng_sha256=hash_tree((torch.get_rng_state(),torch.cuda.get_rng_state(d),random.getstate())),lr=[g["lr"] for g in opt.param_groups],scale=scaler.get_scale())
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
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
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
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,fused=True)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40))
        restore_training_state(opt,sched,state["optimizer"],state["scheduler"],1.0 if entry else c.get("lr_multiplier",1.0))
        log("restored_lr",case=c["id"],resume=bool(entry),optimizer_lr=[g["lr"] for g in opt.param_groups],scheduler_lr=sched.get_last_lr(),scheduler_epoch=sched.last_epoch)
        scaler=torch.amp.GradScaler("cuda",init_scale=128,growth_interval=1000);scaler.load_state_dict(state["scaler"])
        rs=state["rank_states"][rank];torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        total=int(state["total_tokens"]);initial_total=total
        del state;ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=not c.get("deterministic",False),bucket_cap_mb=25)
        def quality(tag):
            r=evaluate(model,spec["held"],tok,d,bool(rank),deadline-15)
            result=dict(zip(("flash","pro"),gather(r)))
            if rank==0:atomic_json(root/(tag+"-evaluation.json"),result);log("quality",tag=tag,scores={k:{n:v for n,v in m.items() if n!="samples"} for k,m in result.items()})
            return result
        if not a.resume:before=quality("before")
        replay_pre=gather(replay_state(model,opt,sched,scaler,cur,d)) if a.resume else None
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
            post=gather(replay_state(model,opt,sched,scaler,cur,d))
            observed=dict(step=11886+cur.step,model_sha256=hashes[0],row_identity=plan_hashes,loss=metrics[-1]["loss"],scale=scaler.get_scale(),lr=opt.param_groups[0]["lr"],pre=replay_pre,post=post)
            if rank==0:atomic_json(root/"replay.json",observed)
            log("resume_complete",step=11886+cur.step,model_sha256=hashes[0],loss=observed["loss"],lr=observed["lr"],pre=replay_pre,post=post);return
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
            pre=gather(replay_state(model,opt,sched,scaler,cur,d))
            plan=cur.plan();batch=pack_rows(plan.rank_rows[rank],tok.pad_token_id,d);stats=synchronized_step(ddp,opt,scaler,batch,c["mode"],sched);cur.commit(plan)
            hashes=gather(hash_model(model));rows=[dict(domain=r["kind"],sha=row_hash(r),start=r["start"]) for rr in plan.rank_rows for r in rr]
            post=gather(replay_state(model,opt,sched,scaler,cur,d))
            expected=dict(step=11886+cur.step,model_sha256=hashes[0],row_identity=rows,loss=stats["loss"],scale=scaler.get_scale(),lr=opt.param_groups[0]["lr"],pre=pre,post=post)
            if rank==0:atomic_json(root/"expected-replay.json",expected)
            log("expected_replay",step=expected["step"],loss=expected["loss"],lr=expected["lr"],pre=pre,post=post)
    finally:dist.destroy_process_group()
if __name__=="__main__":main()
