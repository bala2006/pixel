import os, time, json, traceback, gc
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
root=Path('/kaggle/working')
start=time.monotonic()
results=[]
def emit(x):
    print(json.dumps(x),flush=True)
def save():
    (root/'compression-results.json').write_text(json.dumps(results,indent=2))
assert torch.cuda.device_count()==2
assert all('T4' in torch.cuda.get_device_name(i) for i in range(2))
calibration=[
    'Android applications use explicit intents to launch known activities.',
    'A tool must validate its arguments before executing the requested action.',
    'The sum of the first ten positive integers is fifty-five.',
    'A coroutine can suspend without blocking the underlying thread.',
    'The capital city of Japan is Tokyo. A train connects two stations.',
    'When a request fails, inspect the error and retry only if appropriate.'
]
heldout=[
    'A rectangle with sides eight and nine has an area of seventy-two.',
    'To open a downloaded document, locate its file and verify the name.',
    'Binary search halves the remaining sorted search space at each step.',
    'An accessibility service must check whether a screen control is enabled.',
    'The capital of France is Paris. The city has several railway stations.',
    'A calendar event needs a date, time and correct time zone.'
]
for j,name in enumerate(['LiquidAI/LFM2.5-350M','LiquidAI/LFM2.5-230M']):
    dev=torch.device('cuda',j)
    torch.cuda.set_device(dev);torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(name)
    teacher=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16).eval().to(dev)
    weight=teacher.get_input_embeddings().weight
    E=weight.detach().float()
    V,D=E.shape
    counts=torch.ones(V,device=dev)
    for s in calibration:
        ids=torch.tensor(tok.encode(s,add_special_tokens=False),device=dev)
        counts.index_add_(0,ids,torch.ones_like(ids,dtype=torch.float32)*10)
    sample=[torch.tensor(tok.encode(s,add_special_tokens=False),device=dev)[None,:] for s in heldout]
    with torch.no_grad():
        base=[teacher(input_ids=x,use_cache=False).logits[:,:-1].float().cpu() for x in sample]
    base_ce=sum(float(F.cross_entropy(z.flatten(0,1),x[:,1:].cpu().flatten())) for z,x in zip(base,sample))/len(sample)
    denom=E.square().sum()
    for kind in ['random_orthogonal','unweighted_svd','calibration_weighted_svd']:
        if kind=='random_orthogonal':
            basis=torch.linalg.qr(torch.randn(D,256,device=dev))[0]
        else:
            A=E if kind=='unweighted_svd' else E*counts.sqrt()[:,None]
            _,_,basis=torch.svd_lowrank(A,q=272,niter=2)
            if kind!='unweighted_svd': del A
        for rank in [128,256]:
            B=basis[:,:rank].contiguous()
            # Actual pretrained factors: E @ B, B.T; same rank-128 shape used by Pixel.
            factor=E@B
            approx=factor@B.T
            err=float((E-approx).square().sum()/denom)
            weighted_err=float(((E-approx).square().sum(1)*counts).sum()/(E.square().sum(1)*counts).sum())
            with torch.no_grad():
                weight.copy_(approx.to(weight.dtype))
                kl=0.;ce=0.;agree=0.;n=0
                for x,z0 in zip(sample,base):
                    z=teacher(input_ids=x,use_cache=False).logits[:,:-1].float()
                    ref=z0.to(dev)
                    assert torch.isfinite(z).all()
                    kl+=float(F.kl_div(z.log_softmax(-1),ref.softmax(-1),reduction='sum'))
                    ce+=float(F.cross_entropy(z.flatten(0,1),x[:,1:].flatten(),reduction='sum'))
                    agree+=int((z.argmax(-1)==ref.argmax(-1)).sum())
                    n+=x.numel()-1
                weight.copy_(E.to(weight.dtype))
            record={'teacher':name,'method':kind,'rank':rank,'embedding_shape':[V,D],'relative_squared_error':err,'weighted_squared_error':weighted_err,'heldout_kl_nats_per_token':kl/n,'heldout_ce_nats_per_token':ce/n,'teacher_top1_agreement':agree/n,'factor_parameters':rank*(V+D),'original_parameters':V*D,'elapsed_s':time.monotonic()-start}
            results.append(record);emit(record);save()
            if rank==128 and kind=='calibration_weighted_svd':
                torch.save({'embedding_factor':factor.half().cpu(),'basis':B.half().cpu(),'teacher':name},root/('teacher-'+str(j)+'-rank128.pt'))
            del factor,approx,B
            assert time.monotonic()-start<480,'Time budget exceeded'
        del basis
    del teacher,weight,E,base,sample
    gc.collect();torch.cuda.empty_cache()
assert len(results)==12
emit({'status':'passed','cases':len(results),'scope':'Actual teacher embedding matrix reconstruction and heldout behavioral perturbation; not full student weight transfer or retention. The embedding/output may be tied.'})
