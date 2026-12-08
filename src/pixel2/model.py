"""162M full-depth nested feasibility model extracted from Test 5 V6. No pretrained weights bundled."""
import torch
from torch import nn
from torch.nn import functional as F
D,R,N,EF,EP=512,128,12,10,15
class Expert(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.g=nn.Linear(D,width,bias=False)
        self.u=nn.Linear(D,width,bias=False)
        self.o=nn.Linear(width,D,bias=False)
    def forward(self,x): return self.o(F.silu(self.g(x))*self.u(x))
class Block(nn.Module):
    def __init__(self,i,grouped=True):
        super().__init__()
        self.grouped=grouped
        self.norm=nn.LayerNorm(D)
        self.norm2=nn.LayerNorm(D)
        self.attn=i%3==2
        self.qkv=nn.Linear(D,D+2*128,bias=False) if self.attn else None
        self.out=nn.Linear(D,D,bias=False) if self.attn else None
        self.conv=nn.Conv1d(D,D,3,groups=D,bias=False) if not self.attn else None
        self.inp=nn.Linear(D,D,bias=False) if not self.attn else None
        self.cout=nn.Linear(D,D,bias=False) if not self.attn else None
        self.shared=Expert(256)
        self.router=nn.Linear(D,EP,bias=False)
        self.experts=nn.ModuleList(Expert(512) for _ in range(EP))
    def forward(self,x,pro):
        h=self.norm(x)
        if self.attn:
            b,s,d=h.shape
            q,k,v=self.qkv(h).split([512,128,128],dim=-1)
            q=q.reshape(b,s,8,64).transpose(1,2)
            k=k.reshape(b,s,2,64).transpose(1,2).repeat_interleave(4,dim=1)
            v=v.reshape(b,s,2,64).transpose(1,2).repeat_interleave(4,dim=1)
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            x=x+self.out(a.transpose(1,2).reshape(b,s,d))
        else:
            a=self.inp(h).transpose(1,2)
            x=x+self.cout(self.conv(F.pad(a,(2,0))).transpose(1,2))
        h=self.norm2(x)
        flat=h.reshape(-1,D)
        e=EP if pro else EF
        k=2 if pro else 1
        probs=self.router(flat)[:,:e].float().softmax(-1)
        vals,idx=probs.topk(k,dim=-1)
        shared=self.shared(flat)
        # Reference and sorted paths differ ONLY in assignment discovery and gather.
        # Both use identical stable per-expert input order and identical slot reduction.
        chunks=[]; positions=[]
        if self.grouped:
            keys=idx.flatten()
            order=keys.argsort(stable=True)
            counts=torch.bincount(keys,minlength=e).tolist()
            if getattr(self,'record_routes',False):
                if not hasattr(self,'route_counts'): self.route_counts={}
                self.route_counts['pro' if pro else 'flash']=counts
            rows=order//k
            routed=flat.index_select(0,rows)
            weights=vals.flatten().index_select(0,order)
            offset=0
            for j,count in enumerate(counts):
                if count:
                    y=self.experts[j](routed[offset:offset+count])
                    chunks.append(y.float()*weights[offset:offset+count,None])
                offset+=count
            positions=order
        else:
            for j in range(e):
                rows,slots=torch.where(idx==j)
                if rows.numel():
                    y=self.experts[j](flat.index_select(0,rows))
                    chunks.append(y.float()*vals[rows,slots,None])
                    positions.append(rows*k+slots)
            positions=torch.cat(positions,0)
        # Identical FP32 aggregation in both paths. No repeated shared+expert additions,
        # no collisions, no unstable expert reduction order.
        by_slot=torch.zeros((flat.shape[0]*k,D),device=flat.device,dtype=torch.float32)
        by_slot=by_slot.index_copy(0,positions,torch.cat(chunks,0)).reshape(-1,k,D)
        out=(shared.float()+by_slot.sum(1)).to(shared.dtype)
        return x+out.reshape_as(h), probs.mean(0)
class Pixel2(nn.Module):
    def __init__(self, vocab=65536, grouped=True):
        super().__init__()
        self.emb=nn.Embedding(vocab,R)
        nn.init.normal_(self.emb.weight,mean=0.0,std=0.02)
        self.up=nn.Linear(R,D,bias=False)
        nn.init.xavier_uniform_(self.up.weight)
        self.blocks=nn.ModuleList(Block(i,grouped) for i in range(N))
        self.norm=nn.LayerNorm(D)
        self.fast_head=False
        # Feasibility encoder only, not final 30M vision architecture.
        self.vision=nn.Sequential(nn.Conv2d(3,64,5,stride=2,padding=2),nn.SiLU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(128,256,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,D))
    def one(self,ids,pro,img=None):
        x=self.up(self.emb(ids))
        if img is not None: x=torch.cat([self.vision(img).unsqueeze(1).to(x.dtype),x],1)
        aux=0.
        for b in self.blocks:
            x,p=b(x,pro)
            aux=aux+len(p)*p.square().sum()-1.
        h=self.norm(x)
        if self.fast_head:
            # Autocast FP16 output projection candidate; sensitive softmax/loss stay FP32.
            z=F.linear(F.linear(h,self.up.weight.T),self.emb.weight).float()
        else:
            with torch.autocast(device_type=h.device.type,enabled=False):
                z=F.linear(F.linear(h.float(),self.up.weight.float().T),self.emb.weight.float())
        return (z[:,1:] if img is not None else z),aux/N
    def forward(self,ids,img=None):
        return self.one(ids,False,img),self.one(ids,True,img)
