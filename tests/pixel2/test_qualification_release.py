import importlib.util,json,sys,tarfile,time
from pathlib import Path
import pytest
from pixel2.research.qualification_release import snapshot,verify_bundle,digest

def test_release_snapshot_immutable_and_all_metrics(tmp_path):
    root=tmp_path/"run";root.mkdir()
    (root/"metrics.jsonl").write_text('{"loss":1}\n')
    (root/"attempts.json").write_text('[]')
    cp=root/"checkpoints";cp.mkdir();f=cp/"candidate.pt";f.write_bytes(b"state")
    (cp/"candidate.pt.sha256").write_text(digest(f)+"\n")
    (cp/"manifest.json").write_text("{}")
    stage=tmp_path/"stage"
    m=snapshot(root,stage,1,{"sha256":"parent","step":11886},f)
    assert m["checkpoint_sha256"]==digest(f)
    assert "evidence/metrics.jsonl" in m["files"] and "evidence/attempts.json" in m["files"]
    sha=digest(stage/"release.tar")
    (root/"metrics.jsonl").write_text("changed")
    assert verify_bundle(stage/"release.tar",sha,tmp_path/"restore")==m
    assert (tmp_path/"restore/candidate.pt").read_bytes()==b"state"
    with (stage/"release.tar").open("ab") as out:out.write(b"x")
    with pytest.raises(ValueError,match="SHA mismatch"):verify_bundle(stage/"release.tar",sha)

def test_parent_reference_release(tmp_path):
    root=tmp_path/"run";root.mkdir();(root/"metrics.json").write_text("{}")
    m=snapshot(root,tmp_path/"stage",1,{"sha256":"parent","step":11886})
    assert m["checkpoint_kind"]=="durable_parent_reference" and m["checkpoint_sha256"]=="parent"

def test_qualification_schedule_and_compile(monkeypatch):
    path=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    monkeypatch.syspath_prepend(str(path))
    for name in ("qualification_worker.py","qualification_runner.py","lab_worker.py"):
        compile((path/name).read_text(),name,"exec")
    import qualification_runner as q
    assert q.next_deadline(100,None,4000)==1000
    assert q.next_deadline(100,300,4000)==1200
    assert q.next_deadline(100,300,800)==800
    assert [q.matched_updates(b) for b in (16,24,32)]==[42,28,21]
    with pytest.raises(ValueError):q.matched_updates(40)

def test_qualification_notebook_compiles():
    n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2/qualification-v1.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v1","exec")
