"""Append-only local evidence; not a claim of remote durability."""
from datetime import datetime,timezone
from pathlib import Path
import json,math,os,re,time

_ID=re.compile(r"^[a-z0-9][a-z0-9-]*$")
def atomic_json(path,value):
    # Each attempt has one writer for aggregate metadata.
    path=Path(path);tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

class AttemptRecorder:
    def __init__(self,root,experiment,attempt,metadata):
        if not _ID.fullmatch(experiment) or not _ID.fullmatch(attempt):raise ValueError("Invalid attempt ID")
        self.path=Path(root)/experiment/attempt
        self.path.mkdir(parents=True,exist_ok=False)
        self.start=time.monotonic();self.sequence=0;self.finished=False
        self.meta=dict(metadata,schema_version=1,experiment_id=experiment,attempt_id=attempt,state="RUNNING",started_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(self.path/"run.json",self.meta)
    def write(self,name,value):
        if name not in {"config.json","environment.json","data-manifest.json","model-manifest.json","checkpoints.json","artifacts.json","evaluation-summary.json"}:raise ValueError("Unsupported evidence filename")
        atomic_json(self.path/name,value)
    def event(self,stage,**fields):
        if self.finished:raise RuntimeError("Attempt terminal")
        self.sequence+=1
        event=dict(fields,schema_version=1,event_id=self.sequence,stage=stage,utc=datetime.now(timezone.utc).isoformat(),worker_elapsed_s=time.monotonic()-self.start)
        line=json.dumps(event,allow_nan=False,separators=(",",":"))
        with (self.path/"events.jsonl").open("a",encoding="utf-8") as f:f.write(line+"\n");f.flush()
        if stage=="update":
            with (self.path/"metrics.jsonl").open("a",encoding="utf-8") as f:f.write(line+"\n");f.flush()
        return event
    def finish(self,state,**fields):
        if self.finished or state not in {"COMPLETE","FAILED","CANCELLED","INCOMPLETE"}:raise ValueError("Invalid terminal state")
        self.event("terminal",state=state,**fields)
        self.meta.update(fields,state=state,ended_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(self.path/"run.json",self.meta);self.finished=True
