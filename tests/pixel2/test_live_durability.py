import copy
import torch
from pixel2.datasets.live_balanced import LiveCursor,qa_counts
from pixel2.datasets import DOMAINS
from pixel2 import persistent_checkpoint as ck

def test_qa_mixture_preserves_b24_and_domain_coverage():
    for counts in qa_counts():
        assert set(counts)==set(DOMAINS) and sum(counts.values())==24
        assert counts["qa"]==5 and counts["reasoning"]==4

def test_live_cursor_persisted_mixture_and_pending():
    sources={k:{"revision":"pin"} for k in DOMAINS}
    prepared={"train":{k:[] for k in DOMAINS},"held":[]}
    cur=LiveCursor(None,sources,prepared,mixture="qa_enriched")
    cur.pending["qa"]=[{"kind":"qa","ids":[1,2],"start":0}]
    state=cur.state_dict()
    restored=LiveCursor(None,sources,prepared,state,mixture="qa_enriched")
    assert restored.state_dict()==state
    import pytest
    with pytest.raises(ValueError):LiveCursor(None,sources,prepared,state,mixture="rotating")

def test_external_parent_is_provenance_not_local_chain_parent(tmp_path):
    identity={"kind":"live-test"}
    payload=dict(model={"w":torch.tensor([1.])},optimizer={},scheduler={},scaler={},step=11915,total_tokens=10,dataset_cursor={},pending_data=[],rank_states=[],sampling_state={"external_parent_sha256":"verified-previous"},identity=identity,metrics={},parent_checkpoint=None)
    entry=ck.write_generation(tmp_path,payload,identity)
    state,got=ck.load_latest(tmp_path)
    assert got==entry and got["parent_sha256"] is None
    assert state["sampling_state"]["external_parent_sha256"]=="verified-previous"

def test_v8_entrypoints_compile():
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for name in ("live_durability_worker.py","live_durability_runner.py"):
        compile((root/name).read_text(),name,"exec")

def test_v8_notebook_compiles():
    import json
    from pathlib import Path
    n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2/qualification-v8.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v8","exec")
