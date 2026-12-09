import torch
from torch.nn import functional as F
def loss(z,y,p,idx,tail):
    zz=z.float()
    lp=F.log_softmax(zz/2.,dim=-1)
    select=lp.gather(-1,idx)
    stail=(1-select.exp().sum(-1)).clamp_min(1e-8)
    # Cross-entropy is KL up to a constant independent of student parameters.
    kd=-(p*select).sum(-1).mean()-(tail*stail.log()).mean()
    return .3*F.cross_entropy(zz.flatten(0,1),y.flatten())+.7*4*kd


text_loss=loss

def nested_loss(outputs,criterion):
    (f,af),(g,ag)=outputs
    return .45*criterion(f)+.55*criterion(g)+.01*(af+ag)
