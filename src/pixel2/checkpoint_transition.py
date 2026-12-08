"""Explicit transition from independently verified V16 state to reviewed production source.

No quality or GPU test is relabeled as a test of the revised telemetry source.
Only source identity fields may differ; training semantics and core file hashes
must match. The two original generations remain immutable.
"""
from pathlib import Path
import json
import torch
from . import persistent_checkpoint as ck

STABLE_CORE=("__init__.py","model.py","losses.py","data.py")
SOURCE_FIELDS={"source_revision","runner_sha256","source"}
REQUIRED_EVIDENCE=("quality_pass","resume_pass","remote_verified","metrics_verified","process_exit_pass")

def validate_transition(evidence,new_identity,expected_revision):
    if evidence.get("status")!="passed" or any(evidence.get(k) is not True for k in REQUIRED_EVIDENCE):
        raise ValueError("Original readiness evidence incomplete")
    old=evidence["identity"]
    if evidence.get("source_runs")!={"training":16,"recovery":17,"control":20}:
        raise ValueError("Unexpected historical evidence")
    if new_identity["source_revision"]!=expected_revision:
        raise ValueError("Production source revision mismatch")
    if {k:v for k,v in old.items() if k not in SOURCE_FIELDS}!={k:v for k,v in new_identity.items() if k not in SOURCE_FIELDS}:
        raise ValueError("Training configuration/runtime identity changed")
    for name in STABLE_CORE:
        if old["source"][name]!=new_identity["source"][name]:
            raise ValueError("Core training source changed: "+name)
    if new_identity["runner_sha256"]!=new_identity["source"]["session1_stream_worker.py"]:
        raise ValueError("Worker source hash mismatch")
    return old

def migrate_generations(source,destination,evidence,new_identity,expected_revision):
    old=validate_transition(evidence,new_identity,expected_revision)
    source=Path(source);destination=Path(destination)
    manifest=ck._read_manifest(source)
    if manifest["identity"]!=old or len(manifest["generations"])!=2 or manifest["generations"][0]["sha256"]!=evidence["checkpoint_sha"]:
        raise ValueError("Source checkpoint evidence mismatch")
    if ck._read_manifest(destination)["generations"]:
        raise ValueError("Migration destination must be empty")
    parent=None;mapping=[]
    for entry in reversed(manifest["generations"]):
        path=ck._verify_entry(source,entry)
        state=torch.load(path,map_location="cpu",weights_only=False)
        if ck.REQUIRED_STATE-state.keys() or state["identity"]!=old or state["step"]!=entry["step"] or state["total_tokens"]!=entry["total_tokens"] or state["parent_checkpoint"]!=entry["parent_sha256"]:
            raise ValueError("Original checkpoint payload mismatch")
        state["identity"]=new_identity
        state["parent_checkpoint"]=parent
        state["migration"]={"original_checkpoint_sha256":entry["sha256"],"original_parent_sha256":entry["parent_sha256"],"original_identity":old}
        new=ck.write_generation(destination,state,new_identity)
        parent=new["sha256"];mapping.append({"step":entry["step"],"old_sha256":entry["sha256"],"new_sha256":parent})
        del state
    ck._atomic_json(destination/"migration.json",{"source_revision":old["source_revision"],"target_revision":expected_revision,"generations":mapping,"scope":"identity-only migration; original training state preserved"})
    return mapping

def recover_production(source,destination,evidence,new_identity,expected_revision):
    """Explicit reviewed-source recovery of a published production generation."""
    from .metric_segments import resume_segment
    if evidence.get("status")!="production_recovery" or evidence.get("dataset_ready") is not True:
        raise ValueError("Missing production recovery evidence")
    old=evidence["identity"]
    baseline=evidence["original_gate"]
    validate_transition(baseline,old,old["source_revision"])
    validate_transition(baseline,new_identity,expected_revision)
    source=Path(source);destination=Path(destination)
    manifest=ck._read_manifest(source)
    entries=manifest["generations"]
    if manifest["identity"]!=old or len(entries)!=2 or entries[0]["sha256"]!=evidence["checkpoint_sha"] or entries[0]["step"]!=evidence["step"]:
        raise ValueError("Production recovery manifest mismatch")
    if ck._read_manifest(destination)["generations"]:raise ValueError("Nonempty recovery destination")
    mapping=[];parent=None
    for entry in reversed(entries):
        state=torch.load(ck._verify_entry(source,entry),map_location="cpu",weights_only=False)
        if ck.REQUIRED_STATE-state.keys() or state["identity"]!=old or state["step"]!=entry["step"] or state["total_tokens"]!=entry["total_tokens"] or state["parent_checkpoint"]!=entry["parent_sha256"]:
            raise ValueError("Production recovery payload mismatch")
        if entry==entries[0]:
            history=state.get("training_history",[]);catalog=state.get("metric_catalog",[])
            # Only acknowledge exact old CSV after its checksum and rows match payload.
            try:history,catalog=resume_segment(source,entry,history,catalog)
            except (ValueError,OSError,KeyError,TypeError):pass
            state["training_history"]=history;state["metric_catalog"]=catalog
        state["identity"]=new_identity;state["parent_checkpoint"]=parent
        state["migration"]={"original_checkpoint_sha256":entry["sha256"],"original_parent_sha256":entry["parent_sha256"],"original_identity":old}
        new=ck.write_generation(destination,state,new_identity)
        parent=new["sha256"];mapping.append({"step":entry["step"],"old_sha256":entry["sha256"],"new_sha256":parent})
        del state
    ck._atomic_json(destination/"migration.json",{"source_revision":old["source_revision"],"target_revision":expected_revision,"generations":mapping,"scope":"production recovery; verified telemetry acknowledged without dropping pending rows"})
    return mapping
