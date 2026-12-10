import copy,json,hashlib,shutil
from pathlib import Path
import pytest
from pixel2.research.flat_release import snapshot,verify,HEADER,classify

def test_flat_release_roundtrip_and_corruption(tmp_path):
    root=tmp_path/"root";root.mkdir()
    (root/"metrics.json").write_text('{"steps":3}')
    cp=root/"checkpoint-step-000000000003-test.pt"
    payload=b"PK"+bytes(range(256))*13
    cp.write_bytes(payload);sha=hashlib.sha256(payload).hexdigest()
    cp.with_name(cp.name+".sha256").write_text(sha+"\n")
    (root/"manifest.json").write_text("{}")
    stage=tmp_path/"stage"
    m=snapshot(root,stage,1,{"sha256":"old"},cp,part_bytes=1000)
    assert len(m["parts"])==4 and m["checkpoint_sha256"]==sha
    assert (stage/"part-0000.bin").read_bytes().startswith(HEADER)
    restored=tmp_path/"restored"
    verify(stage,m,restored)
    assert (restored/cp.name).read_bytes()==payload
    assert (restored/"manifest.json").read_text()=="{}"
    p=stage/"part-0001.bin";p.write_bytes(p.read_bytes()[:-1]+b"X")
    with pytest.raises(ValueError):verify(stage,m,tmp_path/"broken")

def test_flat_reference_and_manifest_identity(tmp_path):
    root=tmp_path/"root";root.mkdir();(root/"summary.json").write_text("{}")
    stage=tmp_path/"stage";m=snapshot(root,stage,1,{"sha256":"parent"})
    verify(stage,m,tmp_path/"out")
    assert not m["parts"]
    bad=dict(m,sequence=2)
    with pytest.raises(ValueError):verify(stage,bad,tmp_path/"bad")
    assert classify("HTTP 429")== "rate_limited"
    assert classify("HTTP 404")=="not_ready_or_not_found"

def test_flat_entrypoints_compile():
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for n in ("guarded_foundation_v4_worker.py","guarded_foundation_v4_runner.py","guarded_v4_rank_entry.py","guarded_v4_rank_launcher.py"):
        compile((root/n).read_text(),n,"exec")

def test_notebook_compiles():
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for cell in json.loads((root/"guarded-foundation-v4.ipynb").read_text())["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"guarded-foundation-v4","exec")
