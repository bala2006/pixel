import copy
import torch
from pixel2.training.restore import restore_adamw
from pixel2.datasets.live_balanced import split_counts
from pixel2.datasets import DOMAINS

def test_scheduler_construction_does_not_overwrite_restored_lr():
    p=torch.nn.Parameter(torch.tensor([1.]))
    opt=torch.optim.AdamW([p],lr=.0001,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40))
    for _ in range(40):
        p.grad=torch.ones_like(p);opt.step();sched.step()
    state=dict(optimizer=copy.deepcopy(opt.state_dict()),scheduler=copy.deepcopy(sched.state_dict()))
    q=torch.nn.Parameter(p.detach().clone())
    # Reproduce old ordering: constructor mutates the just-restored LR.
    old=torch.optim.AdamW([q],lr=.0001,fused=True);old.load_state_dict(state["optimizer"])
    bad=torch.optim.lr_scheduler.LambdaLR(old,lambda u:min(1.,(u+1)/40));bad.load_state_dict(state["scheduler"])
    assert old.param_groups[0]["lr"]!=state["optimizer"]["param_groups"][0]["lr"]
    fixed,fs=restore_adamw([q],state)
    assert fixed.param_groups[0]["lr"]==opt.param_groups[0]["lr"]==fs.get_last_lr()[0]
    p.grad=torch.ones_like(p);q.grad=torch.ones_like(q)
    opt.step();fixed.step();sched.step();fs.step()
    assert torch.equal(p,q)

def test_stream_mixture_rotation():
    sums={k:0 for k in DOMAINS}
    for step in range(7):
        for counts in split_counts(step):
            assert sum(counts.values())==24 and min(counts.values())>=3
            for k in DOMAINS:sums[k]+=counts[k]
    assert set(sums.values())=={48}

def test_recovery_entrypoints_compile():
    from pathlib import Path
    base=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for n in ("recovery_worker.py","live_pilot_worker.py","recovery_stream_runner.py"):
        compile((base/n).read_text(),n,"exec")


def test_recovery_stream_notebook_compiles():
    import json
    from pathlib import Path
    n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2/qualification-v7.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v7","exec")
