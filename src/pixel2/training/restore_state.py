"""Restore scheduler without clobbering checkpoint optimizer learning rate."""
import math
def restore_training_state(optimizer,scheduler,optimizer_state,scheduler_state,lr_multiplier=1.0):
    if not math.isfinite(lr_multiplier) or lr_multiplier<=0:raise ValueError("Invalid LR multiplier")
    # LambdaLR construction mutates optimizer LR. Construct it FIRST, then
    # restore both states; apply only an explicit, recorded fresh-arm multiplier.
    optimizer.load_state_dict(optimizer_state)
    scheduler.load_state_dict(scheduler_state)
    if lr_multiplier!=1.0:
        for g in optimizer.param_groups:
            g["lr"]*=lr_multiplier
            if "initial_lr" in g:g["initial_lr"]*=lr_multiplier
        scheduler.base_lrs=[v*lr_multiplier for v in scheduler.base_lrs]
        scheduler._last_lr=[v*lr_multiplier for v in scheduler.get_last_lr()]
    actual=[g["lr"] for g in optimizer.param_groups]
    if actual!=scheduler.get_last_lr():raise ValueError("Optimizer and scheduler LR mismatch")
    return actual
