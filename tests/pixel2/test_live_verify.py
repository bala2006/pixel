"""Exercise direct-launcher process exit semantics without CUDA."""
import json,os,sys,subprocess
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]/"experiments/pixel2"
def test_direct_launcher_success_and_failure(tmp_path):
    launcher=tmp_path/"live_rank_launcher.py"
    launcher.write_text((ROOT/launcher.name).read_text())
    entry=tmp_path/"live_rank_entry.py"
    entry.write_text("import os,sys\nraise SystemExit(3 if 'fail' in sys.argv and os.environ['RANK']=='1' else 0)\n")
    ok=subprocess.run([sys.executable,str(launcher)],capture_output=True,text=True,timeout=15)
    assert ok.returncode==0 and json.loads(ok.stdout.strip())["returncodes"]==[0,0]
    bad=subprocess.run([sys.executable,str(launcher),"fail"],capture_output=True,text=True,timeout=15)
    assert bad.returncode!=0 and "rank_processes_exited" not in bad.stdout
def test_live_entry_failure_is_not_success(tmp_path):
    entry=tmp_path/"live_rank_entry.py";entry.write_text((ROOT/entry.name).read_text())
    worker=tmp_path/"live_replay_worker.py"
    for fails in (False,True):
        worker.write_text("def main():\n    "+("raise RuntimeError('test failure')" if fails else "return")+"\n")
        import shutil
        shutil.rmtree(tmp_path/"__pycache__",ignore_errors=True)
        r=subprocess.run([sys.executable,str(entry)],env=dict(os.environ,RANK="0"),capture_output=True,text=True,timeout=10)
        assert (r.returncode==0)==(not fails)
        assert ("rank_exit_ready" in r.stdout)==(not fails)
def test_v13_entrypoints_compile():
    for n in ("live_rank_entry.py","live_rank_launcher.py","live_verify_runner.py"):
        compile((ROOT/n).read_text(),n,"exec")

def test_v13_notebook_compiles():
    n=json.loads((ROOT/"qualification-v13.ipynb").read_text())
    for cell in n["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"qualification-v13","exec")
