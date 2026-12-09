import copy
import pytest
from pixel2.datasets.buffered import BufferedCursor,fingerprint
from pixel2.datasets.balanced import DOMAINS
from pixel2.datasets.guarded import GuardedCursor
from test_guarded_foundation import fixture_cursor
def test_buffer_checkpoint_and_three_replays(monkeypatch):
    a=fixture_cursor(monkeypatch)
    for _ in range(3):a.plan();a.commit()
    state=a.state_dict()
    def raw(tok,sources,prepared,state):return fixture_cursor(monkeypatch,state)
    u=BufferedCursor(None,a.sources,{},state,raw_factory=raw)
    u.freeze(3);frozen=u.state_dict()
    v=BufferedCursor(None,a.sources,{},copy.deepcopy(frozen),raw_factory=raw)
    for _ in range(3):
        assert u.plan()==v.plan();u.commit();v.commit()
        assert fingerprint(u.state_dict())==fingerprint(v.state_dict())
    assert u.plan()==v.plan();u.commit();v.commit()
    assert u.state_dict()==v.state_dict()
    broken=copy.deepcopy(frozen);broken["queue"][0]["before_sha256"]="bad"
    with pytest.raises(ValueError):BufferedCursor(None,a.sources,{},broken,raw_factory=raw)
def test_entrypoints_compile():
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for name in ("guarded_foundation_v3_worker.py","guarded_foundation_v3_runner.py","guarded_v3_rank_entry.py","guarded_v3_rank_launcher.py"):
        compile((root/name).read_text(),name,"exec")

def test_notebook_compiles():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for cell in json.loads((root/"guarded-foundation-v3.ipynb").read_text())["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"guarded-foundation-v3","exec")
