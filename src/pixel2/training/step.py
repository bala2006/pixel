"""One optimizer update, synchronized across ranks including overflow replay."""
import math, random
import torch
import torch.distributed as dist

def _any_bad(value):
    bad=(~torch.isfinite(value)).to(dtype=torch.int32)
    if dist.is_initialized():dist.all_reduce(bad,op=dist.ReduceOp.MAX)
    return bool(bad.item())

def synchronized_step(model,optimizer,scaler,batch,mode="baseline",scheduler=None,max_attempts=4,inject_first=False,scale_cap=8192.):
    if max_attempts<1:raise ValueError("max_attempts")
    device=batch["x"].device
    if inject_first and not scaler.is_enabled():raise ValueError("Injected overflow requires enabled AMP scaler")
    rank=dist.get_rank() if dist.is_initialized() else 0
    cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None
    py_rng=random.getstate()
    retries=0;injected=0
    for attempt in range(max_attempts):
        if attempt:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,device)
            random.setstate(py_rng)
        model.train();optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
            loss=model(batch["x"],batch=batch,mode=mode)
        if _any_bad(loss):raise FloatingPointError("Nonfinite forward loss")
        scaler.scale(loss).backward()
        if inject_first and attempt==0 and rank==0:
            next(p for p in model.parameters() if p.grad is not None).grad.reshape(-1)[0]=float("inf")
        scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if _any_bad(norm):
            optimizer.zero_grad(set_to_none=True)
            if not scaler.is_enabled():raise FloatingPointError("Nonfinite unscaled gradient")
            scaler.update(new_scale=max(1.,scaler.get_scale()/2))
            if inject_first and attempt==0:injected+=1
            else:retries+=1
            continue
        scaler.step(optimizer);scaler.update()
        if scaler.is_enabled() and scaler.get_scale()>scale_cap:
            state=scaler.state_dict();state["scale"]=scale_cap;scaler.load_state_dict(state)
        if scheduler is not None:scheduler.step()
        value=loss.detach().float().clone()
        if dist.is_initialized():
            dist.all_reduce(value);value/=dist.get_world_size()
        return dict(loss=float(value),grad_norm=float(norm),scale=scaler.get_scale(),natural_retries=retries,injected_retries=injected)
    raise FloatingPointError("Synchronized gradient retry limit")
