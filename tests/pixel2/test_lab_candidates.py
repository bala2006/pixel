import torch
from torch.nn import functional as F
from pixel2.model import Expert
from pixel2.training.lab_candidates import fused_expert,chunked_ce

def test_fused_gate_up_forward_and_gradient():
    torch.manual_seed(42)
    m=Expert(16);x=torch.randn(4,512,requires_grad=True)
    y=m(x);z=fused_expert(m,x)
    torch.testing.assert_close(y,z,atol=1e-6,rtol=1e-5)
    a=torch.autograd.grad(y.square().sum(),[x,*m.parameters()])
    b=torch.autograd.grad(z.square().sum(),[x,*m.parameters()])
    for i,j in zip(a,b):torch.testing.assert_close(i,j,atol=1e-6,rtol=1e-5)

def test_chunked_ce_forward_and_gradient():
    torch.manual_seed(42)
    h=torch.randn(11,8,requires_grad=True)
    up=torch.randn(8,4,requires_grad=True)
    emb=torch.randn(19,4,requires_grad=True)
    targets=torch.arange(11);weights=torch.linspace(1.,2.,11);weights/=weights.sum()
    ref=(F.cross_entropy(F.linear(F.linear(h,up.T),emb),targets,reduction="none")*weights).sum()
    candidate=chunked_ce(h,targets,weights,up,emb,chunk=3)
    torch.testing.assert_close(ref,candidate)
    a=torch.autograd.grad(ref,[h,up,emb]);b=torch.autograd.grad(candidate,[h,up,emb])
    for i,j in zip(a,b):torch.testing.assert_close(i,j,atol=1e-6,rtol=1e-5)

def test_lab_entrypoints_compile_and_schedule():
    import importlib.util
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for name in ("lab_worker.py","lab_runner.py"):
        compile((root/name).read_text(),name,"exec")
    spec=importlib.util.spec_from_file_location("lab_runner",root/"lab_runner.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    a=m.case("a");b=m.changed(a,"b",batch=32,bucket=50)
    assert a["batch"]==16 and b["batch"]==32 and b["bucket"]==50
    r=dict(supervised_tps=5,ranks=[dict(peak_reserved_gib=7,peak_allocated_gib=6,retries=0)])
    bad=dict(supervised_tps=9,ranks=[dict(peak_reserved_gib=14,peak_allocated_gib=6,retries=0)])
    assert m.choose([r,bad])==r

def test_pinned_notebook_compiles():
    import json
    from pathlib import Path
    for name in ("optimization-lab-v1.ipynb","optimization-lab-v2.ipynb"):
        n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2"/name).read_text())
        for cell in n["cells"]:
            if cell["cell_type"]=="code":compile("".join(cell["source"]),name,"exec")

def test_parent_retrieval_fallback_and_timeout(tmp_path,monkeypatch):
    import importlib.util,time,subprocess,hashlib
    from pathlib import Path
    path=Path(__file__).resolve().parents[2]/"experiments/pixel2/lab_runner.py"
    spec=importlib.util.spec_from_file_location("lab_runner_recovery",path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    calls=[]
    def download(cmd,**kw):
        calls.append((cmd,kw))
        if len(calls)==1:raise subprocess.TimeoutExpired(cmd,kw["timeout"])
        out=Path(cmd[cmd.index("-p")+1]);(out/m.NAME).write_bytes(b"exact")
    monkeypatch.setattr(m.subprocess,"run",download)
    monkeypatch.setattr(m,"PARENT",hashlib.sha256(b"exact").hexdigest())
    class Fixture:
        def stat(self):return type("S",(),{"st_size":1971392075})()
    real_find=m.find_one
    def find(name,roots,expected=None):
        p=real_find(name,roots,expected)
        return Fixture() if p is not None else None
    monkeypatch.setattr(m,"find_one",find)
    assert isinstance(m.retrieve_parent([],tmp_path,time.monotonic()+700),Fixture)
    assert len(calls)==2 and calls[0][1]["timeout"]==300 and calls[1][1]["timeout"]<=240
    assert "datasets" in calls[0][0] and "kernels" in calls[1][0]

def test_parent_retrieval_rejects_unverified(tmp_path,monkeypatch):
    import importlib.util,time,pytest
    from pathlib import Path
    path=Path(__file__).resolve().parents[2]/"experiments/pixel2/lab_runner.py"
    spec=importlib.util.spec_from_file_location("lab_runner_reject",path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m,"download_attempt",lambda *a:False)
    with pytest.raises(RuntimeError,match="Exact parent unavailable"):
        m.retrieve_parent([],tmp_path,time.monotonic()+700)
