"""Frozen validation-only contextual QA panel and paired retention checks."""
import hashlib,json,math,random,re,string,time
from collections import Counter
import torch
from torch.nn import functional as F
from pixel2.datasets.balanced import row_hash

N=256
REV="7b6d24c440a36b6815f21b70d25016731768db1f"
def normalized(s):
    s="".join(c for c in s.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b"," ",s).split()
def scores(pred,answers):
    p=normalized(pred);refs=[normalized(x) for x in answers]
    def f(r):
        if not p or not r:return float(p==r)
        overlap=sum((Counter(p)&Counter(r)).values())
        return 2*overlap/(len(p)+len(r))
    return float(any(p==r for r in refs)),max(f(r) for r in refs)
def panel_sha(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
def build_panel(tok,prepared,deadline,progress):
    from datasets import load_dataset
    blocked={row_hash(r) for rows in [*prepared["train"].values(),prepared["held"]] for r in rows}
    docs={r["document_sha256"] for rows in [*prepared["train"].values(),prepared["held"]] for r in rows if r.get("document_sha256")}
    # Recover exact known context strings from prepared QA prompts when present.
    for r in [*prepared["train"]["qa"],*prepared["held"]]:
        p=r.get("prompt","")
        if r["kind"]=="qa" and "\nQuestion: " in p:
            docs.add(hashlib.sha256(p.rsplit("\nQuestion: ",1)[0].encode()).hexdigest())
    ds=load_dataset("rajpurkar/squad",split="validation",streaming=True,revision=REV)
    rows=[];seen=set();ids=set()
    for i,item in enumerate(ds):
        if time.monotonic()>deadline:raise TimeoutError("QA panel preparation deadline")
        ctx=item["context"];q=item["question"];ans=item["answers"];answers=list(dict.fromkeys(str(x) for x in ans["text"] if normalized(str(x))))
        key=hashlib.sha256(ctx.encode()).hexdigest()
        if key in seen or key in docs or not answers or not ans["answer_start"]:continue
        a=ans["text"][0];pos=int(ans["answer_start"][0])
        if not normalized(a) or ctx[pos:pos+len(a)]!=a or len(tok.encode(a,add_special_tokens=False))>10:continue
        for radius in (None,350,240,160,96,48,24):
            context=ctx if radius is None else ctx[max(0,pos-radius):min(len(ctx),pos+len(a)+radius)]
            prompt=context+"\nQuestion: "+q
            pre=tok.encode(tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True),add_special_tokens=False)
            full=tok.encode(tok.apply_chat_template([{"role":"user","content":prompt},{"role":"assistant","content":a}],tokenize=False,add_generation_prompt=False),add_special_tokens=False)
            if not 0<len(pre)<=112 or full[:len(pre)]!=pre or not len(pre)<len(full)<=129:continue
            h=row_hash(dict(ids=full))
            if h in blocked or h in ids:continue
            rows.append(dict(id=str(item["id"]),document_sha256=key,ids=full,prefix=pre,start=len(pre)-1,kind="qa",answers=answers,row_sha256=h))
            seen.add(key);ids.add(h);break
        if (i+1)%256==0:progress("qa_panel_progress",scanned=i+1,selected=len(rows))
        if len(rows)==N:break
    if len(rows)!=N or len({r["id"] for r in rows})!=N:raise ValueError("Independent QA panel incomplete")
    return rows

def hidden(model,x,pro):
    h=model.up(model.emb(x))
    for b in model.blocks:h,_=b(h,pro)
    return model.norm(h)
def project(model,h):
    return F.linear(F.linear(h,model.up.weight.T),model.emb.weight).float()
@torch.no_grad()
def evaluate_panel(model,rows,tok,device,pro,deadline,progress,batch_size=16):
    if len(rows)!=N:raise ValueError("QA panel size")
    model.eval();out=[];pad=tok.pad_token_id;stops=set([0,2,7,tok.eos_token_id,pad]);amp=device.type=="cuda"
    # Right padding is causal; project only supervised or last-prefix positions.
    # Same batched evaluator for baseline and candidate; no comparison to scalar decoder.
    for base in range(0,N,batch_size):
        if time.monotonic()>deadline:raise TimeoutError("QA panel evaluation deadline")
        rr=rows[base:base+batch_size];b=len(rr);x=torch.full((b,max(len(r["ids"])-1 for r in rr)),pad,device=device,dtype=torch.long)
        for j,r in enumerate(rr):x[j,:len(r["ids"])-1]=torch.tensor(r["ids"][:-1],device=device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
            h=hidden(model,x,pro)
            ce=[]
            for j,r in enumerate(rr):
                z=project(model,h[j,r["start"]:len(r["ids"])-1])
                y=torch.tensor(r["ids"][r["start"]+1:],device=device)
                ce.append((float(F.cross_entropy(z,y,reduction="sum")),len(y)))
        del h,x,z
        seq=[list(r["prefix"]) for r in rr];gen=[[] for r in rr];active=list(range(b))
        for _ in range(12):
            if not active:break
            if time.monotonic()>deadline:raise TimeoutError("QA panel generation deadline")
            x=torch.full((len(active),max(len(seq[j]) for j in active)),pad,device=device,dtype=torch.long)
            for i,j in enumerate(active):x[i,:len(seq[j])]=torch.tensor(seq[j],device=device)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                h=hidden(model,x,pro);z=project(model,h[torch.arange(len(active),device=device),torch.tensor([len(seq[j])-1 for j in active],device=device)])
                nexts=z.argmax(-1).tolist()
            nxt=[]
            for j,t in zip(active,nexts):
                if t not in stops:seq[j].append(t);gen[j].append(t);nxt.append(j)
            active=nxt;del h,x,z
        for j,r in enumerate(rr):
            pred=tok.decode(gen[j],skip_special_tokens=True);em,f1=scores(pred,r["answers"])
            out.append(dict(id=r["id"],em=em,f1=f1,ce_sum=ce[j][0],tokens=ce[j][1],prediction=pred))
        progress("qa_eval_progress",completed=len(out),total=N)
    return dict(panel_sha256=panel_sha(rows),n=N,em=sum(x["em"] for x in out)/N,f1=sum(x["f1"] for x in out)/N,ppl=math.exp(sum(x["ce_sum"] for x in out)/sum(x["tokens"] for x in out)),samples=out)
def paired_retention(base,current):
    if base["panel_sha256"]!=current["panel_sha256"] or base["n"]!=N or current["n"]!=N:raise ValueError("QA panel identity mismatch")
    a,b=base["samples"],current["samples"]
    if len(a)!=N or len(b)!=N or [x["id"] for x in a]!=[x["id"] for x in b] or len({x["id"] for x in a})!=N:raise ValueError("QA paired IDs mismatch")
    report={};fail=[]
    for k in ("em","f1"):
        ds=[float(x[k])-float(y[k]) for x,y in zip(a,b)]
        if any(not math.isfinite(v) or abs(v)>1 for v in ds):raise ValueError("Invalid QA score")
        mean=sum(ds)/N;se=math.sqrt(sum((v-mean)**2 for v in ds)/(N-1)/N)
        lower=mean-1.645*se
        # Practical degradation >5pp with nominal one-sided evidence of harm,
        # or >=10pp observed loss regardless of uncertainty. Operational rule,
        # not a multiple-look-adjusted statistical inference.
        bad=(mean>.05 and lower>0) or mean>=.10
        report[k]=dict(before=base[k],after=current[k],drop=mean,lower_95_one_sided=lower,failed=bad)
        if bad:fail.append(k)
    ratio=current["ppl"]/base["ppl"]
    if not math.isfinite(ratio) or ratio>1.2:fail.append("ppl")
    report["ppl"]=dict(before=base["ppl"],after=current["ppl"],ratio=ratio)
    return report,fail
