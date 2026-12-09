import copy,math
import pytest
from pixel2.evaluation.qa_panel import scores,paired_retention,N
def result(n,correct,ppl=10):
    return dict(panel_sha256="fixed",n=n,em=correct/n,f1=correct/n,ppl=ppl,samples=[dict(id=str(i),em=float(i<correct),f1=float(i<correct)) for i in range(n)])
def test_scores():
    assert scores("The Tokyo.",["Tokyo"])==(1.,1.)
    assert scores("New York",["York"])==(0.,2/3)
def test_paired_gate():
    b=result(N,128)
    assert paired_retention(b,result(N,127))[1]==[]
    assert paired_retention(b,result(N,100))[1]==["em","f1"]
    assert paired_retention(b,result(N,128,12.1))[1]==["ppl"]
    c=result(N,128);c["samples"][0]["id"]="changed"
    with pytest.raises(ValueError):paired_retention(b,c)
def test_new_sources_compile():
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for n in ("guarded_foundation_v2_worker.py","guarded_foundation_v2_runner.py","guarded_v2_rank_entry.py","guarded_v2_rank_launcher.py"):
        compile((root/n).read_text(),n,"exec")

def test_notebook_compiles():
    import json
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]/"experiments/pixel2"
    for cell in json.loads((root/"guarded-foundation-v2.ipynb").read_text())["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"guarded-foundation-v2","exec")
