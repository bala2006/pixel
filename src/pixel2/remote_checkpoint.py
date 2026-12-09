"""Bounded independent remote retrieval; require exact generation, not stale dataset."""
import shutil,time
from pathlib import Path
from . import persistent_checkpoint as ck
from .process_watchdog import run_bounded

def retrieve(dataset,destination,expected_sha,identity,timeout=180):
    destination=Path(destination); end=time.monotonic()+timeout
    cli=shutil.which("kaggle")
    if not cli: raise RuntimeError("Kaggle CLI unavailable")
    while time.monotonic()<end:
        shutil.rmtree(destination,ignore_errors=True);destination.mkdir(parents=True)
        budget=int(end-time.monotonic())
        if budget<5: break
        try:
            run_bounded("remote_download",[cli,"datasets","download","-d",dataset,"-p",str(destination),"--unzip"],destination,timeout=min(90,budget),isolated_group=False)
            matches=list(destination.rglob("manifest.json"))
            if len(matches)==1:
                root=matches[0].parent;manifest=ck._read_manifest(root)
                if manifest["identity"]==identity and len(manifest["generations"])==2 and manifest["generations"][0]["sha256"]==expected_sha:
                    for entry in manifest["generations"]: ck._verify_entry(root,entry)
                    return root,manifest
        except (RuntimeError,TimeoutError): pass
        time.sleep(min(5,max(0,end-time.monotonic())))
    raise RuntimeError("Exact remote generation not verified within deadline")
