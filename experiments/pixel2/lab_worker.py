"""One isolated dual-T4 lab case. No production or public checkpoint writes."""
import argparse,copy,gc,hashlib,json,math,os,random,time,statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pixel2.datasets import DOMAINS,BalancedCursor,pack_rows,row_hash
from pixel2.training.step import synchronized_step
from pixel2.training.lab_candidates import LabModel
from pixel2.research.recorder import atomic_json
from pixel2 import persistent_checkpoint as ck

def emit(stage,**kw):
    print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def transfer(batch,device,pin=False):
    def move(v):
        if isinstance(v,torch.Tensor):return (v.pin_memory() if pin else v).to(device,non_blocking=pin)
        if isinstance(v,tuple):return tuple(move(x) for x in v)
        return v
    return {k:move(v) for k,v in batch.items()}
def finite(value,device):
    bad=torch.tensor(int(not bool(torch.isfinite(value).all())),device=device)
    dist.all_reduce(bad,op=dist.ReduceOp.MAX)
    if bad.item():raise FloatingPointError("Nonfinite parity trial")
def compare(a,b):
    if set(a)!=set(b):return dict(keys_match=False)
    aa=bb=dot=dd=0.
    for k in a:
        x=a[k].float();y=b[k].float()
        if x.shape!=y.shape:return dict(keys_match=False)
        aa+=float(x.square().sum());bb+=float(y.square().sum())
        dot+=float((x*y).sum());dd+=float((x-y).square().sum())
    return dict(keys_match=True,relative_l2=math.sqrt(dd/max(aa,1e-30)),cosine=dot/max(math.sqrt(aa*bb),1e-30) if aa or bb else 1.)
def acceptable(s,rel=.03):
    return s["keys_match"] and s["relative_l2"]<rel and s["cosine"]>.999
def main():
    p=argparse.ArgumentParser();p.add_argument("--inputs",required=True);p.add_argument("--case",required=True);p.add_argument("--output",required=True);p.add_argument("--parity",action="store_true");p.add_argument("--save",action="store_true");p.add_argument("--profile",action="store_true");a=p.parse_args()
    c=json.loads(a.case);inputs=json.loads(Path(a.inputs).read_text());root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    rank=int(os.environ["LOCAL_RANK"]);d=torch.device("cuda",rank);torch.cuda.set_device(d);torch.set_num_threads(1)
    dist.init_process_group("nccl",timeout=__import__("datetime").timedelta(seconds=180 if a.save else 90))
    if dist.get_world_size()!=2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):raise RuntimeError("Expected two T4 GPUs")
    def gather(v):
        out=[None,None];dist.all_gather_object(out,v);return out
    def log(stage,**kw):
        if rank==0:emit(stage,**kw)
    spec=json.loads(Path(inputs["data"]).read_text());original=torch.load(inputs["parent"],map_location="cpu",weights_only=False)
    if original["step"]!=11886:raise ValueError("Wrong parent")
    from transformers import AutoTokenizer
    pad=AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-350M",revision="9921cd4d82c0e3986887aa4b376f9446729ef8a3").pad_token_id
    def cursor(batch):
        return BalancedCursor(spec["train"],batch,2,731827,spec["base_index"],spec["held"])
    def reset(cfg):
        model=LabModel(cfg.get("fused",False),cfg.get("chunked",False)).to(d);model.load_state_dict(original["model"],strict=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,fused=True);opt.load_state_dict(copy.deepcopy(original["optimizer"]))
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40));scheduler.load_state_dict(copy.deepcopy(original["scheduler"]))
        scaler=torch.amp.GradScaler("cuda",init_scale=128,growth_interval=1000);scaler.load_state_dict(copy.deepcopy(original["scaler"]))
        rs=original["rank_states"][rank];torch.set_rng_state(rs["cpu"]);torch.cuda.set_rng_state(rs["cuda"],d);random.setstate(rs["python"])
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True,bucket_cap_mb=cfg.get("bucket",25))
        return model,ddp,opt,scheduler,scaler
    log("environment",torch=str(torch.__version__),cuda=torch.version.cuda,gpus=[torch.cuda.get_device_name(i) for i in range(2)],case=c)
    if a.parity:
        batch=pack_rows(cursor(c["batch"]).plan().rank_rows[rank],pad,d)
        def trial(cfg):
            model,ddp,opt,scheduler,scaler=reset(cfg)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):loss=ddp(batch["x"],batch=batch,mode=cfg["mode"])
            finite(loss,d);scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);finite(norm,d)
            grads={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
            scaler.step(opt);scaler.update();scheduler.step()
            delta={n:p.detach().cpu()-original["model"][n] for n,p in model.named_parameters()}
            moments={};steps={}
            for n,p in model.named_parameters():
                for k,v in opt.state.get(p,{}).items():
                    if k=="step":steps[n]=float(v)
                    elif isinstance(v,torch.Tensor):moments[n+":"+k]=v.detach().cpu().clone()
            result=dict(loss=float(loss.detach()),grad_norm=float(norm),grads=grads,delta=delta,moments=moments,steps=steps,scale=scaler.get_scale(),lr=opt.param_groups[0]["lr"])
            del model,ddp,opt,scheduler,scaler;gc.collect();torch.cuda.empty_cache()
            return result
        ref=trial(dict(mode="baseline",batch=c["batch"]))
        cand=trial(c)
        report=dict(loss_delta=abs(ref["loss"]-cand["loss"]),grad=compare(ref["grads"],cand["grads"]),update=compare(ref["delta"],cand["delta"]),moments=compare(ref["moments"],cand["moments"]),steps_match=ref["steps"]==cand["steps"],scale_match=ref["scale"]==cand["scale"],lr_match=ref["lr"]==cand["lr"])
        report["pass"]=report["loss_delta"]<.005 and all(acceptable(report[k]) for k in ("grad","update","moments")) and report["steps_match"] and report["scale_match"] and report["lr_match"]
        reports=gather(report)
        if rank==0:atomic_json(root/"parity.json",dict(case=c,ranks=reports,passed=all(x["pass"] for x in reports)))
        log("parity_complete",ranks=reports)
    else:
        model,ddp,opt,scheduler,scaler=reset(c);cur=cursor(c["batch"]);issuer=cursor(c["batch"]) if c.get("prefetch") else None
        warm=c.get("warm",3);measure=c.get("measure",12);times=[];count=0;retries=0;total=int(original["total_tokens"]);parent=None
        pool=ThreadPoolExecutor(max_workers=1) if issuer is not None else None
        def issue():
            plan=issuer.plan();issuer.commit(plan)
            return plan,pool.submit(pack_rows,plan.rank_rows[rank],pad,"cpu")
        pending=issue() if pool else None
        def get_batch(i):
            nonlocal pending
            if pool:
                plan,future=pending;cpu=future.result()
                pending=issue() if i+1<warm+measure else None
                return plan,transfer(cpu,d,True)
            plan=cur.plan();return plan,pack_rows(plan.rank_rows[rank],pad,d)
        torch.cuda.reset_peak_memory_stats(d)
        start=None
        for i in range(warm+measure):
            if i==warm:
                torch.cuda.synchronize(d);dist.barrier();start=time.monotonic()
            t=time.monotonic();plan,batch=get_batch(i)
            if a.profile and i==warm:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    stats=synchronized_step(ddp,opt,scaler,batch,c["mode"],scheduler)
                prof.export_chrome_trace(str(root/("trace-rank%d.json"%rank)))
            else:stats=synchronized_step(ddp,opt,scaler,batch,c["mode"],scheduler)
            cur.commit(plan);torch.cuda.synchronize(d)
            if c.get("empty_cache_every",0) and (i+1)%c["empty_cache_every"]==0:torch.cuda.empty_cache();torch.cuda.synchronize(d)
            elapsed=time.monotonic()-t
            n=sum(len(r["ids"])-1-r["start"] for rows in plan.rank_rows for r in rows)
            total+=n
            if i>=warm:
                count+=n;times.append(elapsed);retries+=stats["natural_retries"]
            memory=gather(dict(rank=rank,allocated_gib=torch.cuda.memory_allocated(d)/2**30,reserved_gib=torch.cuda.memory_reserved(d)/2**30,inactive_split_gib=torch.cuda.memory_stats(d).get("inactive_split_bytes.all.current",0)/2**30,peak_allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved(d)/2**30))
            if rank==0:
                row=dict(rank_memory=memory,update=i+1,warmup=i<warm,global_supervised_tokens=n,raw_input_tokens=sum(len(r["ids"])-1 for rows in plan.rank_rows for r in rows),padded_positions=c["batch"]*2*128,domain_supervised_tokens={k:sum(len(r["ids"])-1-r["start"] for rows in plan.rank_rows for r in rows if r["kind"]==k) for k in DOMAINS},lr=opt.param_groups[0]["lr"],rank_rows=[[dict(domain=r["kind"],row_sha256=row_hash(r),label_start=r["start"]) for r in rows] for rows in plan.rank_rows],**stats)
                with (root/"sample-ledger.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
                log("update",case=c["id"],update=i+1,loss=stats["loss"],seconds=elapsed)
            if a.save and i+1 in (warm+measure//2,warm+measure):
                rank_states=gather(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(d),python=random.getstate()))
                h=hashlib.sha256()
                for v in model.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
                hashes=gather(h.hexdigest())
                if len(set(hashes))!=1:raise RuntimeError("Replica mismatch")
                if rank==0:
                    ident=dict(kind="lab-candidate",source=inputs["source"],parent_sha256=inputs["parent_sha256"],prepared_sha256=inputs["data_sha256"],case=c)
                    state=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),step=11886+cur.step,total_tokens=total,dataset_cursor=cur.state_dict(),pending_data=[],rank_states=rank_states,sampling_state=dict(seed=731827,base_index=spec["base_index"]),identity=ident,metrics=dict(model_sync_sha256=hashes[0]),parent_checkpoint=parent)
                    entry=ck.write_generation(root/"checkpoints",state,ident);saved,verified=ck.load_latest(root/"checkpoints")
                    if verified!=entry or saved["dataset_cursor"]!=cur.state_dict():raise RuntimeError("Local checkpoint verification failed")
                    del saved;parent=entry["sha256"];log("checkpoint_local_verified",entry=entry)
                dist.barrier()
        torch.cuda.synchronize(d);dist.barrier();elapsed=time.monotonic()-start
        if pool:pool.shutdown()
        ranks=gather(dict(rank=rank,seconds=elapsed,step_seconds=times,peak_allocated_gib=torch.cuda.max_memory_allocated(d)/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved(d)/2**30,retries=retries))
        if rank==0:
            report=dict(case=c,updates=measure,supervised_tokens=count,supervised_tps=count/max(r["seconds"] for r in ranks),padded_tps=c["batch"]*2*128*measure/max(r["seconds"] for r in ranks),seconds=max(r["seconds"] for r in ranks),ranks=ranks,profile=a.profile,checkpoint_io=a.save,production_authorized=False)
            atomic_json(root/"result.json",report);log("case_complete",**report)
    dist.barrier();dist.destroy_process_group();emit("rank_clean_exit",rank=rank)
if __name__=="__main__":main()
