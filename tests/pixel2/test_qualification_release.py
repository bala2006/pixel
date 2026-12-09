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

def test_verify_download_expanded_kaggle_layout(tmp_path):
    from pixel2.research.qualification_release import verify_download
    root=tmp_path/"run";root.mkdir();(root/"metrics.jsonl").write_text('{"loss":2}\n')
    cp=root/"checkpoints";cp.mkdir();f=cp/"candidate.pt";f.write_bytes(b"weights")
    (cp/"candidate.pt.sha256").write_text(digest(f)+"\n");(cp/"manifest.json").write_text("{}")
    stage=tmp_path/"stage";manifest=snapshot(root,stage,1,{"sha256":"parent","step":11886},f)
    remote=tmp_path/"remote";remote.mkdir()
    import shutil
    shutil.copyfile(stage/"release-metadata.json",remote/"release-metadata.json")
    meta=json.loads((remote/"release-metadata.json").read_text())
    with tarfile.open(stage/"release.tar") as tf:tf.extractall(remote/"release",filter="data")
    assert not (remote/"release.tar").exists()
    assert verify_download(remote,meta,manifest,tmp_path/"restored")=="expanded_members"
    assert (tmp_path/"restored/candidate.pt").read_bytes()==b"weights"
    (remote/"release/evidence/metrics.jsonl").write_text("tampered")
    with pytest.raises(ValueError,match="member SHA mismatch"):verify_download(remote,meta,manifest)

def test_expanded_missing_member_and_stale_metadata(tmp_path):
    from pixel2.research.qualification_release import verify_download
    root=tmp_path/"run";root.mkdir();(root/"metrics.json").write_text("{}")
    stage=tmp_path/"stage";manifest=snapshot(root,stage,1,{"sha256":"parent","step":11886})
    remote=tmp_path/"remote";remote.mkdir()
    meta=json.loads((stage/"release-metadata.json").read_text())
    (remote/"release-metadata.json").write_text(json.dumps(meta))
    with tarfile.open(stage/"release.tar") as tf:tf.extractall(remote/"release",filter="data")
    (remote/"release/evidence/metrics.json").unlink()
    with pytest.raises(ValueError,match="inventory mismatch"):verify_download(remote,meta,manifest)
    (remote/"release-metadata.json").write_text("{}")
    with pytest.raises(ValueError,match="Stale release"):verify_download(remote,meta,manifest)

def test_reuse_screening_same_inputs(monkeypatch):
    path=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    monkeypatch.syspath_prepend(str(path))
    import qualification_runner as q
    previous=json.loads(q.PRIOR.read_text())
    cases=q.prior_reports(q.PRIOR,previous["inputs"])
    assert len(cases)==8
    assert max((r for r in cases if q.safe_result(r)),key=lambda r:r["supervised_tps"])["case"]["id"]=="chunked-b32"
    with pytest.raises(ValueError,match="inputs differ"):q.prior_reports(q.PRIOR,dict(previous["inputs"],data_sha256="wrong"))

def test_continuation_notebook_compiles():
    n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2/qualification-v3.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v3","exec")

def test_convergence_entrypoints_compile():
    path=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for name in ("convergence_worker.py","convergence_runner.py"):
        compile((path/name).read_text(),name,"exec")

def test_convergence_notebook_compiles():
    n=json.loads((Path(__file__).resolve().parents[2]/"experiments/pixel2/qualification-v4.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v4","exec")
