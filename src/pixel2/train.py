"""Shared text-training entry point. Bounded pilots cannot launch a long run."""
import argparse,bisect,datetime,json,os,time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .config import TrainConfig
from .model import Pixel2
from .losses import text_loss,nested_loss
from .data import load_manifest,read_shard,digest
from . import checkpoint

def main():
    p=argparse.ArgumentParser()
    for k in ("config","manifest","initial-weights","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--seconds",type=int,required=True);p.add_argument("--max-steps",type=int,default=0)
    p.add_argument("--resume",action="store_true");p.add_argument("--allow-pilot",action="store_true")
    args=p.parse_args()
    if not 1<=args.seconds<=27600:raise ValueError("Training time cap")
    if args.allow_pilot and (args.seconds>120 or not 1<=args.max_steps<=8):raise ValueError("Pilot cap")
    rank=int(os.environ["LOCAL_RANK"]);torch.cuda.set_device(rank);device=torch.device("cuda",rank)
    dist.init_process_group("nccl",timeout=datetime.timedelta(seconds=90))
    try:
        world=dist.get_world_size()
        if world!=2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):raise RuntimeError("Expected dual T4")
        c=TrainConfig.load(args.config);m=load_manifest(args.manifest,c,args.allow_pilot)
        init_sha=digest(args.initial_weights)
        if m.get("initial_weights_sha256")!=init_sha or not m.get("initialization_provenance"):raise ValueError("Initialization identity")
        identity={"config":c.dict(),"manifest_sha256":digest(args.manifest),"init_sha256":init_sha,"world_size":world,"pilot":bool(m.get("synthetic",True)),"source_sha256":{f.name:digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))}}
        torch.manual_seed(c.seed)
        model=Pixel2(c.vocab,grouped=True).to(device)
        initial=torch.load(args.initial_weights,map_location="cpu",weights_only=True)
        model.load_state_dict(initial["model"],strict=True);del initial
        ddp=DDP(model,device_ids=[rank],find_unused_parameters=True,gradient_as_bucket_view=True)
        opt=torch.optim.AdamW(ddp.parameters(),lr=c.learning_rate,**({"fused":True} if c.fused_adamw else {}))
        scaler=torch.amp.GradScaler("cuda",init_scale=128.,growth_interval=1000)
        out=Path(args.output);out.mkdir(parents=True,exist_ok=True);step=0
        if args.resume:
            state=checkpoint.load(out/(out/"LATEST").read_text().strip())
            if state["identity"]!=identity:raise ValueError("Resume identity mismatch")
            model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);scaler.load_state_dict(state["scaler"])
            step=int(state["step"]);torch.set_rng_state(state["rng"][rank]["cpu"]);torch.cuda.set_rng_state(state["rng"][rank]["cuda"],device);del state
        elif (out/"LATEST").exists():raise ValueError("Resume or choose fresh output")
        start_step=step
        def emit(e):
            if rank==0:print(json.dumps(e),flush=True)
        def persist():
            local={"cpu":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state(device)}
            states=[None]*world;dist.all_gather_object(states,local)
            name=f"step-{step:09d}.pt"
            if rank==0:
                sha=checkpoint.save(out/name,{"identity":identity,"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"step":step,"rng":states})
                tmp=out/"LATEST.tmp";tmp.write_text(name);os.replace(tmp,out/"LATEST")
                emit({"stage":"checkpoint","step":step,"sha256":sha,"file":name})
                for old in sorted(out.glob("step-*.pt"))[:-2]:
                    old.unlink();old.with_suffix(old.suffix+".sha256").unlink(missing_ok=True)
            dist.barrier()
        train=m["train"];ends=[];total=0
        for item in train:
            if item["rows"]<=0 or item["rows"]%(world*c.microbatch):raise ValueError("Shard batch alignment")
            total+=item["rows"];ends.append(total)
        if total<=step*world*c.microbatch:raise ValueError("Training data exhausted")
        current=-1;cache=None
        def batch_at(s):
            nonlocal current,cache
            i=s*world*c.microbatch;j=bisect.bisect_right(ends,i)
            if current!=j:
                cache=None;cache=read_shard(args.manifest,train[j],c)
                if c.resident_cache:cache={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cache.items()}
                current=j
            offset=i-(ends[j-1] if j else 0)+rank*c.microbatch
            return [cache[k][offset:offset+c.microbatch].to(device) for k in ("x","y","p","i","tail")]
        dev=read_shard(args.manifest,m["dev"][0],c)
        if len(dev["x"])<world:raise ValueError("Dev shard too small")
        @torch.no_grad()
        def evaluate():
            model.eval();x,y,p,i,t=[dev[k][rank:rank+1].to(device) for k in ("x","y","p","i","tail")]
            with torch.autocast("cuda",dtype=torch.float16):loss=nested_loss(model(x),lambda z:text_loss(z,y,p,i,t))
            dist.all_reduce(loss);loss/=world
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite dev loss")
            model.train();emit({"stage":"dev","step":step,"loss":float(loss)})
        evaluate();torch.cuda.reset_peak_memory_stats(device);dist.barrier();start=time.monotonic()
        emit({"stage":"start","identity":identity,"step":step,"parameters":sum(p.numel() for p in model.parameters())})
        while True:
            stop=torch.tensor(int(time.monotonic()-start>=args.seconds or (args.max_steps>0 and step-start_step>=args.max_steps) or (step+1)*world*c.microbatch>total),device=device)
            dist.all_reduce(stop,op=dist.ReduceOp.MAX)
            if stop.item():break
            x,y,p,i,t=batch_at(step);opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):loss=nested_loss(ddp(x),lambda z:text_loss(z,y,p,i,t))
            bad=(~torch.isfinite(loss)).to(torch.int32);dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise FloatingPointError("Nonfinite objective")
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=False)
            bad=(~torch.isfinite(norm)).to(torch.int32);dist.all_reduce(bad,op=dist.ReduceOp.MAX)
            if bad.item():raise FloatingPointError("Nonfinite gradients")
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()<old:raise FloatingPointError("Skipped optimizer step")
            step+=1;peak=torch.tensor(torch.cuda.max_memory_allocated(device)/2**30,device=device);dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            if peak.item()>c.max_vram_gib:raise MemoryError("VRAM safety limit")
            emit({"stage":"update","step":step,"loss":float(loss.detach()),"grad_norm":float(norm),"amp_scale":scaler.get_scale(),"peak_gib":float(peak)})
            del loss,x,y,p,i,t,norm
            if step%c.checkpoint_interval_steps==0:persist()
        if step==start_step:raise RuntimeError("No updates")
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        evaluate();persist()
        tokens=(step-start_step)*world*c.microbatch*c.sequence_length
        emit({"stage":"complete","start_step":start_step,"step":step,"updates":step-start_step,"train_token_occurrences":tokens,"elapsed_s":elapsed,"tokens_per_second":tokens/elapsed,"peak_gib":float(peak),"identity":identity})
    finally:dist.destroy_process_group()

if __name__=="__main__":main()
