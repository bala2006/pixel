"""Exploratory exact-math candidates; never enabled by production defaults."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .objectives import BalancedModel

def fused_expert(expert,x):
    gate,up=F.linear(x,torch.cat((expert.g.weight,expert.u.weight),dim=0)).chunk(2,dim=-1)
    return expert.o(F.silu(gate)*up)

def chunked_ce(h,targets,weights,up,emb,chunk=128):
    def part(x,y,w):
        z=F.linear(F.linear(x,up.T),emb).float()
        return (F.cross_entropy(z,y,reduction="none")*w).sum()
    return sum(checkpoint(part,h[i:i+chunk],targets[i:i+chunk],weights[i:i+chunk],use_reentrant=False)
               for i in range(0,len(targets),chunk))

class LabModel(BalancedModel):
    def __init__(self,fused=False,chunked=False):
        super().__init__()
        self.fast_head=True
        self.chunked=chunked
        if fused:
            from functools import partial
            from ..model import Expert
            for m in self.modules():
                if isinstance(m,Expert):m.forward=partial(fused_expert,m)
    def supervised(self,ids,batch,pro):
        if not self.chunked:return super().supervised(ids,batch,pro)
        x=self.up(self.emb(ids));aux=0.
        for block in self.blocks:
            x,p=block(x,pro);aux=aux+len(p)*p.square().sum()-1.
        h=self.norm(x).flatten(0,1).index_select(0,batch["index"])
        return chunked_ce(h,batch["targets"],batch["weights"],self.up.weight,self.emb.weight),aux/len(self.blocks)
