"""Bounded evaluation on frozen prepared development rows; no download at import."""
import math,re,time
import torch
from torch.nn import functional as F
def normalize(s):
    return re.sub(r'\b(a|an|the)\b',' ',re.sub(r'[^\w\s]','',s.lower())).strip().split()
@torch.no_grad()
def evaluate(model,held,tokenizer,device,pro,deadline):
    model.eval();sums={};samples=[]
    pad=tokenizer.pad_token_id
    stops=sorted(set([0,2,7,tokenizer.eos_token_id,pad]))
    for start in range(0,len(held),8):
        if time.monotonic()>deadline:raise TimeoutError("Evaluation budget exhausted")
        rows=held[start:start+8]
        x=torch.full((len(rows),128),pad,dtype=torch.long,device=device);y=x.clone();mask=torch.zeros_like(x,dtype=torch.bool)
        for j,r in enumerate(rows):
            ids=torch.tensor(r["ids"],dtype=torch.long,device=device);n=len(ids)-1
            if not 0<=r["start"]<n<=128:raise ValueError("Invalid evaluation row")
            x[j,:n]=ids[:-1];y[j,:n]=ids[1:];mask[j,r["start"]:n]=True
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
            z=model.one(x,pro)[0].float()
        for j,r in enumerate(rows):
            m=mask[j];v=z[j,m];yy=y[j,m];a=sums.setdefault(r["kind"],[0.,0,0])
            a[0]+=float(F.cross_entropy(v,yy,reduction="sum"));a[1]+=int((v.argmax(-1)==yy).sum());a[2]+=int(m.sum())
    scores={k:dict(ce=a[0]/a[2],accuracy=a[1]/a[2],tokens=a[2],perplexity=math.exp(min(40,a[0]/a[2]))) for k,a in sums.items()}
    selected=[]
    for kind,n in [("qa",4),("raw",3),("story",4),("instruction",3)]:
        selected.extend([r for r in held if r["kind"]==kind][:n])
    for r in selected:
        if time.monotonic()>deadline:raise TimeoutError("Generation budget exhausted")
        x=torch.tensor([r["prefix"]],device=device);out=[];stopmass=None
        for step in range(12 if r["kind"]=="qa" else 20):
            if time.monotonic()>deadline:raise TimeoutError("Generation budget exhausted")
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                z=model.one(x,pro)[0][0,-1].float()
            if step==0:stopmass=float(z.softmax(-1)[stops].sum())
            t=int(z.argmax())
            if t in stops:break
            out.append(t);x=torch.cat([x,torch.tensor([[t]],device=device)],dim=1)
        text=tokenizer.decode(out,skip_special_tokens=True);words=normalize(text)
        exact=r["kind"]=="qa" and bool(words) and any(words==normalize(a) for a in r["answers"])
        samples.append(dict(kind=r["kind"],prompt=r["prompt"],text=text,reference=r["answer"][:400],stop_mass=stopmass,nonempty=bool(text.strip()),exact=exact,repetitive=len(words)>=4 and len(set(words))/len(words)<.4))
    qa=[s for s in samples if s["kind"]=="qa"]
    return dict(scores=scores,samples=samples,qa_exact=sum(s["exact"] for s in qa),qa_n=len(qa),nonempty=sum(s["nonempty"] for s in samples),n=len(samples),repetitive=sum(s["repetitive"] for s in samples))
