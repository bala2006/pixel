"""Small, independently readable checkpoint telemetry linked to immutable generation SHA."""
import csv, json, math
from .metric_segments import write_segment
from pathlib import Path

def publish_metrics(snapshot, entry, metrics, history, routes, catalog=None):
    snapshot=Path(snapshot)
    identity={"checkpoint_sha256":entry["sha256"],"step":entry["step"],"total_tokens":entry["total_tokens"]}
    def write(name,value):
        (snapshot/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    write("metrics.json",{**identity,**metrics})
    evaluation={k:{name:{**v,"perplexity":math.exp(v["ce"])} for name,v in metrics[k].items()} for k in ("validation","test") if k in metrics}
    write("evaluation.json",{**identity,**evaluation})
    write("expert_utilization.json",{**identity,"scope":"cumulative actual top-k assignments per mode/layer/expert across ranks","counts":routes})
    if catalog is not None:
        return write_segment(snapshot,entry,history,catalog)
    with (snapshot/"training_history.csv").open("w",newline="") as f:
        columns=["step","total_tokens","loss","grad_norm","lr","allocated_gib","reserved_gib","tokens_per_second","elapsed_s"]
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore");writer.writeheader();writer.writerows(history)
