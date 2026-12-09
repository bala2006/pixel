"""Bounded per-optimizer-step telemetry; immutable Kaggle versions retain old intervals.

Only a read-back verified CSV and catalog can acknowledge a segment. The
checkpoint payload contains the *pending* interval and the prior catalog;
the remote catalog contains the acknowledgment for its own checkpoint.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

COLUMNS=("step","total_tokens","loss","grad_norm","lr","allocated_gib","reserved_gib","tokens_per_second","elapsed_s")
CATALOG="metrics_segments.json"
CSV="training_history.csv"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def validate_rows(rows,first,last):
    if [int(row["step"]) for row in rows]!=list(range(first,last+1)):
        raise ValueError("Missing, duplicate or unordered metric steps")
    for row in rows:
        if int(row["total_tokens"])!=int(row["step"])*4096:
            raise ValueError("Metrics token count mismatch")
        if any(not math.isfinite(float(row[k])) for k in COLUMNS):
            raise ValueError("Nonfinite metric")

def validate_catalog(catalog):
    next_step=1;notes=set()
    for record in catalog:
        if record["first_step"]!=next_step or record["last_step"]<next_step or record["rows"]!=record["last_step"]-next_step+1:
            raise ValueError("Invalid metric catalog continuity")
        if record["version_note"] in notes:raise ValueError("Duplicate version note")
        notes.add(record["version_note"])
        next_step=record["last_step"]+1
    return next_step

def write_segment(snapshot,entry,history,catalog):
    snapshot=Path(snapshot);last=int(entry["step"])
    first=validate_catalog(catalog)
    validate_rows(history,first,last)
    if not history:raise ValueError("Empty metric interval")
    path=snapshot/CSV
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=COLUMNS,extrasaction="ignore")
        writer.writeheader();writer.writerows(history)
    record={"first_step":first,"last_step":last,"rows":len(history),"csv_sha256":sha(path),
            "checkpoint_sha256":entry["sha256"],"file":CSV,
            "version_note":f"Pixel 2 Session 1 step {last} metrics {entry['sha256'][:16]}"}
    index={"schema_version":1,"segments":[*catalog,record]}
    (snapshot/CATALOG).write_text(json.dumps(index,indent=2,allow_nan=False)+"\n")
    return record,index

def verify_segment(root,record,index):
    root=Path(root)
    actual=json.loads((root/CATALOG).read_text())
    if actual.get("schema_version")!=1:raise ValueError("Unsupported metric catalog")
    validate_catalog(actual["segments"])
    if actual!=index or not actual["segments"] or actual["segments"][-1]!=record:
        raise ValueError("Remote metric catalog mismatch")
    if sha(root/record["file"])!=record["csv_sha256"]:
        raise ValueError("Remote metrics CSV checksum mismatch")
    with (root/record["file"]).open() as f:rows=list(csv.DictReader(f))
    validate_rows(rows,record["first_step"],record["last_step"])
    if len(rows)!=record["rows"]:raise ValueError("Remote metric row count mismatch")
    return actual["segments"]

def resume_segment(root,entry,history,catalog):
    """Acknowledge only an independently published exact checkpoint.

    A local/unpublished checkpoint keeps its buffer. The remote catalog may
    belong to a newer corrupt checkpoint: in that case do not acknowledge it.
    """
    root=Path(root);path=root/CATALOG
    if not path.is_file():return history,catalog
    index=json.loads(path.read_text())
    records=index.get("segments",[])
    if not records or records[-1]["checkpoint_sha256"]!=entry["sha256"]:
        return history,catalog
    record=records[-1]
    if records[:-1]!=catalog:raise ValueError("Restored metric catalog lineage mismatch")
    validate_rows(history,record["first_step"],record["last_step"])
    verified=verify_segment(root,record,index)
    with (root/record["file"]).open() as f:remote=list(csv.DictReader(f))
    for a,b in zip(history,remote):
        if any(float(a[k])!=float(b[k]) for k in COLUMNS):raise ValueError("Pending metrics differ from published CSV")
    return [],verified
