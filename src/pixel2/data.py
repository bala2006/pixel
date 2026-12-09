"""Read immutable precomputed teacher shards. No fabricated production data."""
import hashlib,json
from pathlib import Path
import torch

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def load_manifest(path,cfg,allow_pilot=False):
    path=Path(path);m=json.loads(path.read_text())
    if m["sequence_length"]!=cfg.sequence_length or m["vocab"]!=cfg.vocab or m["temperature"]!=2:
        raise ValueError("Manifest/model mismatch")
    if not m.get("tokenizer_revision") or not m.get("teacher_revisions") or not m.get("dataset_provenance"):
        raise ValueError("Missing provenance")
    if m.get("synthetic",True) and not allow_pilot:
        raise ValueError("Production readiness requires non-synthetic source data")
    train=m["train"];dev=m["dev"]
    if not train or not dev or {x["sha256"] for x in train}&{x["sha256"] for x in dev}:
        raise ValueError("Train/dev overlap or empty split")
    return m

def read_shard(manifest_path,item,cfg):
    p=Path(manifest_path).parent/item["path"]
    if digest(p)!=item["sha256"]:raise ValueError("Shard digest mismatch")
    c=torch.load(p,map_location="cpu",weights_only=True)
    x,y,prob,idx,tail=[c[k] for k in ("x","y","p","i","tail")]
    if x.ndim!=2 or x.shape!=y.shape or x.shape[1]!=cfg.sequence_length or x.shape[0]!=item["rows"] or int(c["vocab"])!=cfg.vocab:
        raise ValueError("Invalid shard shape")
    if prob.shape!=idx.shape or prob.shape[:-1]!=x.shape or tail.shape!=x.shape:
        raise ValueError("Invalid cache distribution shape")
    for z in (x,y,idx):
        if z.dtype!=torch.long or z.min()<0 or z.max()>=cfg.vocab:raise ValueError("Invalid tokens")
    if not torch.isfinite(prob).all() or not torch.isfinite(tail).all() or (prob<0).any() or (tail<0).any():
        raise ValueError("Invalid teacher probabilities")
    if not torch.allclose(prob.sum(-1)+tail,torch.ones_like(tail),atol=1e-4):
        raise ValueError("Invalid probability mass")
    return c
