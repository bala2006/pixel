"""Bounded rank-zero seven-domain live source cursor. No silent replay or wrap."""
import copy,gzip,hashlib,json,random,urllib.request
from pathlib import Path
from pixel2.datasets.balanced import DOMAINS,row_hash,validate_row
from pixel2.research.recorder import atomic_json

SOURCES={
 "fineweb":("HuggingFaceFW/fineweb-edu","sample-10BT","87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"),
 "story":("roneneldan/TinyStories",None,"f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"),
 "math":("HuggingFaceTB/finemath","finemath-3plus","e92b25a616738fe95dc186b64dfb19f9c8525594"),
 "science":("allenai/peS2o","v2","214d71ee91966ed493468c6a2d4fa3dbc8d63d8b"),
 "code":("codeparrot/codeparrot-clean-train",None,"3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4"),
 "reasoning":("tasksource/ruletaker",None,"a3e0880baeb6ec3d478f4c4d85afe04b21b6cf7f"),
 "qa":("rajpurkar/squad",None,"7b6d24c440a36b6815f21b70d25016731768db1f"),
}
CODE_LICENSES={"mit","apache-2.0","bsd-2-clause","bsd-3-clause","isc","0bsd","unlicense","cc0-1.0","mit-0"}
def resolve_sources():
    from huggingface_hub import HfApi
    api=HfApi();out={}
    for k,(repo,config,rev) in SOURCES.items():
        info=api.dataset_info(repo,revision=rev,timeout=20)
        if len(info.sha or "")!=40 or (rev and info.sha!=rev):raise ValueError("Source revision mismatch: "+k)
        card=info.card_data
        license=str(getattr(card,"license",None) or "unspecified")
        out[k]=dict(repo=repo,config=config,revision=info.sha,license=license,split="train")
        if k=="science":
            names=sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("data/v2/train-") and s.rfilename.endswith(".json.gz"))
            if not names:raise ValueError("Missing pinned science shards")
            out[k]["shards"]=names
    return out

def split_counts(step,batch=24,world=2):
    base,extra=divmod(batch,len(DOMAINS))
    return [{k:base+int(j in {(step*world*extra+rank*extra+i)%len(DOMAINS) for i in range(extra)}) for j,k in enumerate(DOMAINS)} for rank in range(world)]

def qa_counts():
    # 24 rows/rank, all seven domains present. Increase answer-only coverage.
    return [{k:5 if k=="qa" else 4 if k=="reasoning" else 3 for k in DOMAINS} for _ in range(2)]

class LiveCursor:
    def __init__(self,tok,sources,prepared,state=None,mixture="rotating"):
        self.mixture=mixture
        if mixture not in ("rotating","qa_enriched"):raise ValueError("Unknown live mixture")
        self.tok=tok;self.sources=copy.deepcopy(sources);self.step=0;self.opened={};self.iterators={}
        self.blocked={row_hash(r) for rows in prepared["train"].values() for r in rows}|{row_hash(r) for r in prepared["held"]}
        self.blocked_docs={r["document_sha256"] for rows in [*prepared["train"].values(),prepared["held"]] for r in rows if r.get("document_sha256")}
        self.seen=set();self.docs=set();self.pending={k:[] for k in DOMAINS};self.offsets={k:0 for k in DOMAINS};self.source_state={};self.issued=None
        if state:
            if state["sources"]!=self.sources or state.get("mixture","rotating")!=self.mixture:raise ValueError("Live source identity mismatch")
            self.step=state["step"];self.seen=set(state["seen"]);self.docs=set(state["docs"]);self.pending=copy.deepcopy(state["pending"]);self.offsets=dict(state["offsets"]);self.source_state=copy.deepcopy(state["source_state"])
            if self.seen&self.blocked:raise ValueError("Restored cursor overlaps blocked rows")
    def _open(self,k):
        from datasets import load_dataset
        s=self.sources[k]
        if k=="science":
            def gen():
                for name in s["shards"]:
                    url="https://huggingface.co/datasets/"+s["repo"]+"/resolve/"+s["revision"]+"/"+name
                    with urllib.request.urlopen(url,timeout=25) as response,gzip.GzipFile(fileobj=response) as gz:
                        for line in gz:yield json.loads(line)
            it=gen()
            for _ in range(self.offsets[k]):next(it)
        else:
            kw=dict(split=s["split"],streaming=True,revision=s["revision"])
            ds=load_dataset(s["repo"],s["config"],**kw) if s["config"] else load_dataset(s["repo"],**kw)
            if k in self.source_state:ds.load_state_dict(copy.deepcopy(self.source_state[k]))
            self.opened[k]=ds;it=iter(ds)
        self.iterators[k]=it
    def _chat(self,prompt,answer,k):
        tok=self.tok
        p=tok.encode(tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True),add_special_tokens=False)
        full=tok.encode(tok.apply_chat_template([{"role":"user","content":prompt},{"role":"assistant","content":answer}],tokenize=False,add_generation_prompt=False),add_special_tokens=False)
        if len(p)>112 or full[:len(p)]!=p or not len(p)<len(full)<=129:return []
        return [dict(ids=full,start=len(p)-1,kind=k)]
    def _rows(self,k,item):
        if k=="code":
            lic=item.get("license") or []
            if isinstance(lic,str):lic=[lic]
            if not lic or not set(str(x).lower() for x in lic)<=CODE_LICENSES:return []
        if k=="qa":
            context=str(item.get("context",""));answer=item.get("answers",{}).get("text",[])
            if not answer:return []
            key=hashlib.sha256(context.encode()).hexdigest()
            rows=self._chat(context+"\nQuestion: "+str(item.get("question","")),str(answer[0]),k)
        elif k=="reasoning":
            context=str(item["context"]);key=hashlib.sha256(context.encode()).hexdigest()
            rows=self._chat(context+"\nQuestion: "+str(item["question"]),str(item["label"]),k)
        else:
            doc=item.get("text") or item.get("content") or ""
            if not isinstance(doc,str) or not doc.strip():return []
            key=hashlib.sha256(doc.encode()).hexdigest()
            ids=self.tok.encode(doc[:30000],add_special_tokens=False)+[self.tok.eos_token_id]
            rows=[dict(ids=ids[i:i+129],start=0,kind=k) for i in range(0,len(ids)-1,129) if len(ids[i:i+129])>=24]
        if int(key,16)%100<(15 if k in ("fineweb","qa") else 10) or key in self.blocked_docs:return []
        # Keep related questions in the same split; multiple distinct QA/reasoning rows allowed.
        if k not in ("qa","reasoning") and key in self.docs:return []
        self.docs.add(key)
        return rows
    def take(self,k,n):
        if k not in self.iterators:self._open(k)
        out=[]
        while len(out)<n:
            if not self.pending[k]:
                item=next(self.iterators[k]);self.offsets[k]+=1
                self.pending[k].extend(self._rows(k,item))
                continue
            r=self.pending[k].pop(0);validate_row(r);h=row_hash(r)
            if h in self.blocked or h in self.seen:continue
            self.seen.add(h);out.append(r)
        return out
    def plan(self):
        if self.issued is not None:raise ValueError("Uncommitted live batch")
        batches=[]
        for rank,counts in enumerate(qa_counts() if self.mixture=="qa_enriched" else split_counts(self.step)):
            rows=[]
            for k,n in counts.items():rows.extend(self.take(k,n))
            random.Random(731827+2*self.step+rank).shuffle(rows);batches.append(rows)
        self.issued=batches
        return batches
    def commit(self):
        if self.issued is None:raise ValueError("No issued live batch")
        self.step+=1;self.issued=None
    def state_dict(self):
        if self.issued is not None:raise ValueError("Cannot checkpoint uncommitted batch")
        states=dict(self.source_state)
        for k,ds in self.opened.items():states[k]=copy.deepcopy(ds.state_dict())
        return dict(sources=self.sources,mixture=self.mixture,step=self.step,seen=sorted(self.seen),docs=sorted(self.docs),pending=copy.deepcopy(self.pending),offsets=dict(self.offsets),source_state=states)
