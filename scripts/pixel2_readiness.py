"""Two fresh DDP processes; no automatic long launch."""
import argparse,json,subprocess,sys,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    for k in ("config","manifest","initial-weights","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--budget",type=int,default=285);p.add_argument("--allow-pilot",action="store_true")
    args=p.parse_args();out=Path(args.output)
    if (out/"LATEST").exists():raise ValueError("Fresh output required")
    start=time.monotonic()
    cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2","-m","pixel2.train","--config",args.config,"--manifest",args.manifest,"--initial-weights",args.initial_weights,"--output",args.output]
    if args.allow_pilot:cmd.append("--allow-pilot")
    def phase(extra):
        remaining=int(args.budget-(time.monotonic()-start))
        if remaining<25:raise TimeoutError("Insufficient resume budget")
        r=subprocess.run(cmd+extra,timeout=remaining,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(r.stdout,flush=True);r.check_returncode()
        events=[]
        for line in r.stdout.splitlines():
            try:events.append(json.loads(line))
            except ValueError:pass
        end=[e for e in events if e.get("stage")=="complete"]
        if len(end)!=1:raise RuntimeError("Missing completion evidence")
        return end[0]
    first=phase(["--seconds","70","--max-steps","3"])
    second=phase(["--seconds","70","--max-steps","3","--resume"])
    if first["step"]!=second["start_step"] or first["identity"]!=second["identity"]:raise RuntimeError("Resume identity mismatch")
    if min(first["updates"],second["updates"])<3:raise RuntimeError("Too few verified updates")
    report={"status":"passed","production_data_gate":not first["identity"]["pilot"],"first":first,"resume":second,"wall_seconds":time.monotonic()-start,"scope":"Fresh process readiness only"}
    (out/"readiness.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=="__main__":main()
