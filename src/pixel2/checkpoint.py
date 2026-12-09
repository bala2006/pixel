import os
from pathlib import Path
import torch
from .data import digest

def save(path,state):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp");torch.save(state,tmp)
    with tmp.open("rb") as f:os.fsync(f.fileno())
    sha=digest(tmp)
    os.replace(tmp,p)
    side=p.with_suffix(p.suffix+".sha256")
    tmp_side=side.with_suffix(".tmp");tmp_side.write_text(sha+"\n");os.replace(tmp_side,side)
    return sha

def load(path):
    p=Path(path)
    if digest(p)!=p.with_suffix(p.suffix+".sha256").read_text().strip():
        raise ValueError("Checkpoint checksum mismatch")
    return torch.load(p,map_location="cpu",weights_only=True)
