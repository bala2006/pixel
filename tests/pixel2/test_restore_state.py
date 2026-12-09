import copy,sys
from pathlib import Path
import pytest
import torch
from pixel2.training.restore_state import restore_training_state

def test_scheduler_constructor_overwrites_restored_lr_and_fix_preserves_it():
    p=torch.nn.Parameter(torch.tensor(1.))
    a=torch.optim.AdamW([p],lr=.0001)
    s=torch.optim.lr_scheduler.LambdaLR(a,lambda u:min(1.,(u+1)/40))
    for _ in range(45):
        a.zero_grad();p.square().backward();a.step();s.step()
    saved_o=copy.deepcopy(a.state_dict());saved_s=copy.deepcopy(s.state_dict())
    b=torch.optim.AdamW([torch.nn.Parameter(p.detach().clone())],lr=.0001)
    b.load_state_dict(saved_o)
    t=torch.optim.lr_scheduler.LambdaLR(b,lambda u:min(1.,(u+1)/40))
    t.load_state_dict(saved_s)
    assert b.param_groups[0]["lr"]!=saved_o["param_groups"][0]["lr"]
    assert restore_training_state(b,t,saved_o,saved_s)==s.get_last_lr()
    assert b.param_groups[0]["lr"]==.0001

def test_explicit_lr_scaling_and_resume_no_double_scale():
    p=torch.nn.Parameter(torch.tensor(1.));a=torch.optim.AdamW([p],lr=.0001)
    s=torch.optim.lr_scheduler.LambdaLR(a,lambda u:min(1.,(u+1)/40))
    o=copy.deepcopy(a.state_dict());ss=copy.deepcopy(s.state_dict())
    b=torch.optim.AdamW([torch.nn.Parameter(p.detach().clone())],lr=.0001)
    t=torch.optim.lr_scheduler.LambdaLR(b,lambda u:min(1.,(u+1)/40))
    assert restore_training_state(b,t,o,ss,2.0)==[2*s.get_last_lr()[0]]
    before=copy.deepcopy(b.state_dict());state=copy.deepcopy(t.state_dict())
    assert restore_training_state(b,t,before,state)==state["_last_lr"]
    assert t.base_lrs==[.0002]
    with pytest.raises(ValueError):restore_training_state(b,t,before,state,0)

def test_replay_diff_reports_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"experiments/pixel2"))
    from qualification_runner import replay_differences
    a={"pre":[{"lr":[.1],"optimizer_sha256":"a"}],"post":[{"model_sha256":"x"}],"loss":1.}
    b={"pre":[{"lr":[.2],"optimizer_sha256":"a"}],"post":[{"model_sha256":"y"}],"loss":1.}
    assert replay_differences(a,b)==["post.rank0.model_sha256","pre.rank0.lr"]
    assert replay_differences(a,a)==[]

def test_v4_notebook_compiles():
    import json
    n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2/qualification-v4.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v4","exec")
