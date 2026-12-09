import copy,hashlib,json,sys,types
from pathlib import Path
import pytest
import torch
from pixel2.datasets.guarded import GuardedCursor
from pixel2.datasets.balanced import DOMAINS,pack_rows
def fixture_cursor(monkeypatch,state=None):
    # Deterministic fake raw stream verifies offset-based continuation and
    # rehearsal position independently of HF implementation metadata.
    class DS:
        def __init__(self,k,n=0):self.k=k;self.n=n
        def skip(self,n):return DS(self.k,n)
        def __iter__(self):
            for i in range(self.n,10000):yield i
    sources={k:dict(repo=k,config=None,revision="x",split="train") for k in DOMAINS}
    spec=dict(train={k:[] for k in DOMAINS},held=[])
    spec["train"]["qa"]=[dict(ids=[60000,i+100,3],start=0,kind="qa") for i in range(30)]
    monkeypatch.setitem(sys.modules,"datasets",types.SimpleNamespace(load_dataset=lambda repo,**kw:DS(repo)))
    def fake_open(self,k):
        self.opened[k]=DS(k).skip(self.offsets[k]);self.iterators[k]=iter(self.opened[k])
    monkeypatch.setattr(GuardedCursor,"_open",fake_open)
    monkeypatch.setattr(GuardedCursor,"_rows",lambda self,k,i:[dict(ids=[100+DOMAINS.index(k),i+1,3],start=0,kind=k)])
    return GuardedCursor(None,sources,spec,state)
def test_guarded_cursor_reopen_exact_three_batches(monkeypatch):
    a=fixture_cursor(monkeypatch)
    for _ in range(3):a.plan();a.commit()
    state=a.state_dict()
    b=fixture_cursor(monkeypatch,copy.deepcopy(state))
    for _ in range(3):
        x=a.plan();y=b.plan();assert x==y
        assert all(sum(r.get("origin")=="qa_rehearsal" for r in rr)==3 for rr in x)
        for rows in x:
            batch=pack_rows(rows,0)
            for group in batch["groups"]:
                token_rows=batch["index"]//batch["x"].shape[1]
                assert abs(float(batch["weights"][torch.isin(token_rows,group)].sum())-1/7)<1e-6
        a.commit();b.commit();assert a.state_dict()==b.state_dict()
    bad=copy.deepcopy(state);bad["rehearsal_pos"]+=1
    with pytest.raises(ValueError):fixture_cursor(monkeypatch,bad)
def test_guarded_entrypoints_compile():
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for n in ("guarded_foundation_worker.py","guarded_rank_entry.py","guarded_rank_launcher.py","guarded_foundation_runner.py"):
        compile((root/n).read_text(),n,"exec")

def test_guarded_notebook_compiles():
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    n=json.loads((root/"guarded-foundation-v1.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"guarded-foundation-v1","exec")
