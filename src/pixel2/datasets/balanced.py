"""Deterministic prepared-pool batches. No wraparound or silent replay.

The same planner runs on each rank; each rank selects disjoint rows from one
global cursor. Call commit only after the synchronized optimizer step succeeds.
For long streaming jobs a separate durable source cursor is still required.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, random, struct
from copy import deepcopy
from typing import Mapping, Sequence
import torch

DOMAINS=("fineweb","story","qa","math","science","code","reasoning")

def row_hash(row):
    ids=row["ids"]
    return hashlib.sha256(struct.pack("<"+"I"*len(ids),*ids)).hexdigest()

def validate_row(row, sequence_length=128, vocab=65536):
    ids=row["ids"]; start=row["start"]
    if row["kind"] not in DOMAINS or not 2<=len(ids)<=sequence_length+1:
        raise ValueError("Invalid domain or row length")
    if type(start) is not int or not 0<=start<len(ids)-1:
        raise ValueError("No supervised labels")
    if any(type(x) is not int or x<0 or x>=vocab for x in ids):
        raise ValueError("Invalid token")

@dataclass(frozen=True)
class PlannedBatch:
    step: int
    before: tuple[int,...]
    after: tuple[int,...]
    rank_rows: tuple[tuple[dict,...],...]

class BalancedCursor:
    def __init__(self,pools:Mapping[str,Sequence[dict]],batch_per_rank=16,world_size=2,seed=731827,base_index=0,held=(),state=None):
        if set(pools)!=set(DOMAINS) or batch_per_rank<len(DOMAINS) or world_size<1:
            raise ValueError("Invalid mixture dimensions")
        self.pools={k:tuple(deepcopy(r) for r in pools[k]) for k in DOMAINS}
        self.batch=batch_per_rank;self.world=world_size;self.seed=seed;self.base_index=base_index
        seen={row_hash(r) for r in held}; identities={}
        for k in DOMAINS:
            hashes=[]
            for row in self.pools[k]:
                validate_row(row)
                if row["kind"]!=k:raise ValueError("Domain mismatch")
                h=row_hash(row)
                if h in seen:raise ValueError("Duplicate or held-out overlap")
                seen.add(h);hashes.append([h,row["start"]])
            identities[k]=hashes
        import json
        self.identity=hashlib.sha256(json.dumps(dict(hashes=identities,batch=self.batch,world=self.world,seed=seed,base_index=base_index),sort_keys=True,separators=(",",":")).encode()).hexdigest()
        self.positions=[0]*len(DOMAINS);self.step=0
        if state is not None:
            if state.get("identity")!=self.identity:raise ValueError("Cursor identity mismatch")
            p=state.get("positions");s=state.get("step")
            if type(s) is not int or s<0 or not isinstance(p,list) or len(p)!=len(DOMAINS) or any(type(x) is not int or x<0 or x>len(self.pools[k]) for k,x in zip(DOMAINS,p)) or p!=self._expected_positions(s):
                raise ValueError("Invalid cursor state")
            self.positions=p.copy();self.step=s
    def _expected_positions(self,step):
        # Every rank-batch consumes base rows from every domain. The extras
        # traverse a contiguous cyclic domain sequence across ranks and steps.
        base,extra=divmod(self.batch,len(DOMAINS))
        batches=step*self.world
        cycles,remainder=divmod(batches*extra,len(DOMAINS))
        return [batches*base+cycles+int(j<remainder) for j in range(len(DOMAINS))]
    def state_dict(self):
        return dict(identity=self.identity,positions=self.positions.copy(),step=self.step)
    def plan(self):
        p=self.positions.copy();batches=[];base,extra=divmod(self.batch,len(DOMAINS))
        for rank in range(self.world):
            rows=[]
            rotation=(self.step*self.world*extra+rank*extra)%len(DOMAINS)
            extras={(rotation+j)%len(DOMAINS) for j in range(extra)}
            for j,k in enumerate(DOMAINS):
                count=base+int(j in extras);end=p[j]+count
                if end>len(self.pools[k]):raise EOFError("Prepared pool exhausted: "+k)
                rows.extend(deepcopy(self.pools[k][p[j]:end]));p[j]=end
            random.Random(self.seed+self.world*(self.base_index+self.step)+rank).shuffle(rows)
            batches.append(tuple(rows))
        return PlannedBatch(self.step,tuple(self.positions),tuple(p),tuple(batches))
    def commit(self,batch):
        # Reconstruct the plan: a stale/tampered batch cannot advance the cursor.
        if batch!=self.plan():raise ValueError("Stale or invalid batch commit")
        self.positions=list(batch.after);self.step+=1

def pack_rows(rows,pad_token,device="cpu",sequence_length=128):
    if not rows:raise ValueError("Empty batch")
    if not 0<=pad_token<65536:raise ValueError("Invalid pad token")
    x=torch.full((len(rows),sequence_length),pad_token,dtype=torch.long)
    y=x.clone();mask=torch.zeros_like(x,dtype=torch.bool)
    for j,r in enumerate(rows):
        validate_row(r,sequence_length)
        t=torch.tensor(r["ids"]);n=len(t)-1
        x[j,:n]=t[:-1];y[j,:n]=t[1:];mask[j,r["start"]:n]=True
    groups=tuple(torch.tensor([i for i,r in enumerate(rows) if r["kind"]==k],dtype=torch.long) for k in DOMAINS)
    weights=torch.zeros_like(x,dtype=torch.float32)
    counts={}
    for k,g in zip(DOMAINS,groups):
        n=int(mask[g].sum())
        if n<=0:raise ValueError("Missing supervised domain: "+k)
        counts[k]=n;weights[g]=mask[g].float()/(len(DOMAINS)*n)
    idx=mask.flatten().nonzero().flatten()
    return dict(x=x.to(device),y=y.to(device),mask=mask.to(device),groups=tuple(g.to(device) for g in groups),index=idx.to(device),targets=y.flatten()[idx].to(device),weights=weights.flatten()[idx].to(device),counts=counts)
