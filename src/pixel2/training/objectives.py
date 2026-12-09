"""Exact full-vocabulary CE with equal rank-local domain means.

Baseline reproduces the seven group selections; weighted avoids repeated
loss launches; masked projects only supervised hidden states. The latter two
are candidates until GPU parity and quality validation. No vocabulary truncation.
"""
import torch
from torch.nn import functional as F
from ..model import Pixel2
from ..losses import nested_loss

def domain_ce(logits,batch,mode="baseline"):
    if mode=="baseline":
        groups=batch["groups"]
        if not groups:raise ValueError("Missing domains")
        return sum(F.cross_entropy(logits.index_select(0,g)[batch["mask"].index_select(0,g)].float(),batch["y"].index_select(0,g)[batch["mask"].index_select(0,g)]) for g in groups)/len(groups)
    if mode=="weighted":
        z=logits.flatten(0,1).index_select(0,batch["index"]).float()
        return (F.cross_entropy(z,batch["targets"],reduction="none")*batch["weights"]).sum()
    raise ValueError("Unknown objective")

class BalancedModel(Pixel2):
    """Retain exactly the same state dict and parameter names as Pixel2."""
    def supervised(self,ids,batch,pro):
        x=self.up(self.emb(ids));aux=0.
        for block in self.blocks:
            x,p=block(x,pro);aux=aux+len(p)*p.square().sum()-1.
        h=self.norm(x).flatten(0,1).index_select(0,batch["index"])
        if self.fast_head:
            z=F.linear(F.linear(h,self.up.weight.T),self.emb.weight).float()
        else:
            with torch.autocast(device_type=h.device.type,enabled=False):
                z=F.linear(F.linear(h.float(),self.up.weight.float().T),self.emb.weight.float())
        return (F.cross_entropy(z,batch["targets"],reduction="none")*batch["weights"]).sum(),aux/len(self.blocks)
    def forward(self,ids,img=None,*,batch=None,mode="baseline"):
        if batch is None:return super().forward(ids,img)
        if img is not None:raise ValueError("Text-only balanced objective")
        if mode=="masked":
            f,af=self.supervised(ids,batch,False);p,ap=self.supervised(ids,batch,True)
            return .45*f+.55*p+.01*(af+ap)
        return nested_loss(super().forward(ids),lambda z:domain_ce(z,batch,mode))
