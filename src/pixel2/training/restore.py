"""Preserve optimizer group hyperparameters when restoring a scheduler."""
import copy
import torch

def restore_adamw(parameters,state,device=None):
    # LambdaLR construction performs an initial scheduler step. Construct it
    # BEFORE loading optimizer state, then restore both serialized states.
    opt=torch.optim.AdamW(parameters,lr=.0001,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40))
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    saved=[g["lr"] for g in state["optimizer"]["param_groups"]]
    actual=[g["lr"] for g in opt.param_groups]
    if actual!=saved or sched.get_last_lr()!=saved:raise ValueError("Restored optimizer/scheduler LR mismatch")
    return opt,sched
