"""Strict comparison of persisted quality payload and its archived log envelope."""
def validate_parent_quality(summary,event,step,sha256):
    if not isinstance(summary,dict) or not isinstance(event,dict) or event.get("stage")!="live_segment_complete" or "stage" in summary:
        raise ValueError("quality_event_envelope")
    payload={k:v for k,v in event.items() if k!="stage"}
    if summary!=payload:
        raise ValueError("quality_payload_mismatch")
    if summary.get("step")!=step or summary.get("checkpoint",{}).get("sha256")!=sha256:
        raise ValueError("quality_checkpoint_identity")
    if summary.get("retention_pass") is not True or summary.get("live_exact_replay_pass") is not True or summary.get("natural_retries")!=0 or summary.get("retention_failures")!=[]:
        raise ValueError("quality_gate_not_passed")
    return True
