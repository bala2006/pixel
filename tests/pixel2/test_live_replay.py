from pathlib import Path
import torch
from pixel2.training.restore import restore_adamw

def test_v12_lr_factor_preserves_scheduler():
    p=torch.nn.Parameter(torch.tensor([1.]))
    opt=torch.optim.AdamW([p],lr=.0001,fused=True)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda u:min(1.,(u+1)/40))
    for _ in range(40):
        p.grad=torch.ones_like(p);opt.step();sched.step()
    opt,sched=restore_adamw([p],dict(optimizer=opt.state_dict(),scheduler=sched.state_dict()))
    for g in opt.param_groups:
        g["lr"]*=.5;g["initial_lr"]*=.5
    sched.base_lrs=[v*.5 for v in sched.base_lrs];sched._last_lr=[v*.5 for v in sched.get_last_lr()]
    p.grad=torch.ones_like(p);opt.step();sched.step()
    assert opt.param_groups[0]["lr"]==sched.get_last_lr()[0]==.00005

def test_v12_entrypoints_compile():
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for name in ("live_replay_worker.py","live_replay_runner.py"):
        compile((root/name).read_text(),name,"exec")

def test_v12_notebook_compiles():
    import json
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    n=json.loads((root/"qualification-v12.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v12","exec")
