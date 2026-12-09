"""Independent, exact-generation retrieval via individual dataset files.

Poll the small manifest until the new generation is visible. Download only
the files named by that manifest; never repeatedly transfer a stale archive.
All model bytes and sidecars must verify before the caller prunes anything.
"""
import json,shutil,time
from pathlib import Path
from . import persistent_checkpoint as ck
from .process_watchdog import run_bounded

def retrieve(dataset,destination,expected_sha,identity,timeout=240):
    destination=Path(destination);end=time.monotonic()+timeout
    cli=shutil.which("kaggle")
    if not cli:raise RuntimeError("Kaggle CLI unavailable")
    destination.mkdir(parents=True,exist_ok=True)
    def download(name):
        if Path(name).name!=name:raise ValueError("Unsafe remote filename")
        budget=int(end-time.monotonic())
        if budget<5:raise TimeoutError("Remote retrieval deadline")
        (destination/name).unlink(missing_ok=True)
        (destination/(name+".zip")).unlink(missing_ok=True)
        run_bounded("remote_file",[cli,"datasets","download","-d",dataset,"-f",name,"-p",str(destination),"--unzip","-o"],destination,timeout=min(90,budget),isolated_group=False)
        if not (destination/name).is_file():raise RuntimeError("Remote file missing: "+name)
    while time.monotonic()<end-5:
        try:
            download("manifest.json")
            manifest=ck._read_manifest(destination)
            if manifest["identity"]!=identity or len(manifest["generations"])!=2 or manifest["generations"][0]["sha256"]!=expected_sha:
                raise ValueError("Remote manifest not yet at expected generation")
            for entry in manifest["generations"]:
                try:ck._verify_entry(destination,entry)
                except (ValueError,OSError):
                    download(entry["file"]+".sha256");download(entry["file"]);ck._verify_entry(destination,entry)
            # Optional metrics must never block verified model recovery.
            for name in ("metrics.json","evaluation.json","expert_utilization.json","training_history.csv","metrics_segments.json"):
                try:download(name)
                except (RuntimeError,TimeoutError,OSError,ValueError) as exc:
                    print(json.dumps({"stage":"remote_telemetry_warning","file":name,"error":str(exc)}),flush=True)
            return destination,manifest
        except (RuntimeError,TimeoutError,ValueError,OSError,KeyError) as exc:
            print(json.dumps({"stage":"remote_retry","error":str(exc)}),flush=True)
            time.sleep(min(8,max(0,end-time.monotonic())))
    raise RuntimeError("Exact remote generation not verified within deadline")
