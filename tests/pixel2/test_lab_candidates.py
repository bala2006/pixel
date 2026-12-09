import torch
from torch.nn import functional as F
from pixel2.model import Expert
from pixel2.training.lab_candidates import fused_expert,chunked_ce

def test_fused_gate_up_forward_and_gradient():
    torch.manual_seed(42)
    m=Expert(16);x=torch.randn(4,512,requires_grad=True)
    y=m(x);z=fused_expert(m,x)
    torch.testing.assert_close(y,z,atol=1e-6,rtol=1e-5)
    a=torch.autograd.grad(y.square().sum(),[x,*m.parameters()])
    b=torch.autograd.grad(z.square().sum(),[x,*m.parameters()])
    for i,j in zip(a,b):torch.testing.assert_close(i,j,atol=1e-6,rtol=1e-5)

def test_chunked_ce_forward_and_gradient():
    torch.manual_seed(42)
    h=torch.randn(11,8,requires_grad=True)
    up=torch.randn(8,4,requires_grad=True)
    emb=torch.randn(19,4,requires_grad=True)
    targets=torch.arange(11);weights=torch.linspace(1.,2.,11);weights/=weights.sum()
    ref=(F.cross_entropy(F.linear(F.linear(h,up.T),emb),targets,reduction="none")*weights).sum()
    candidate=chunked_ce(h,targets,weights,up,emb,chunk=3)
    torch.testing.assert_close(ref,candidate)
    a=torch.autograd.grad(ref,[h,up,emb]);b=torch.autograd.grad(candidate,[h,up,emb])
    for i,j in zip(a,b):torch.testing.assert_close(i,j,atol=1e-6,rtol=1e-5)
