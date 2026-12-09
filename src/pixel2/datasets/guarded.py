"""Guarded foundation cursor: explicit raw offsets are authoritative.
Opaque HF iterable implementation state is not used for this new trajectory.
Every restored update is compared with an independently captured reference.
"""
import copy,hashlib,json,random
from pixel2.datasets.live_balanced import LiveCursor,qa_counts
from pixel2.datasets.balanced import DOMAINS,row_hash,validate_row

SCHEMA="raw-offset-qa-rehearsal-v1"
REHEARSAL_PER_RANK=3
class GuardedCursor(LiveCursor):
    def __init__(self,tok,sources,prepared,state=None):
        held={row_hash(r) for r in prepared["held"]}
        pool=[];seen=set()
        for r in prepared["train"]["qa"]:
            validate_row(r)
            h=row_hash(r)
            if r["kind"]!="qa" or h in held:raise ValueError("QA rehearsal overlaps held data")
            if h not in seen:
                pool.append(dict(ids=list(r["ids"]),start=r["start"],kind="qa",origin="qa_rehearsal"))
                seen.add(h)
        if len(pool)<6:raise ValueError("Insufficient QA rehearsal rows")
        random.Random(731828).shuffle(pool)
        self.pool=pool
        self.pool_sha=hashlib.sha256(json.dumps(pool,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        self.rehearsal_pos=0
        if state is not None:
            if state.get("schema")!=SCHEMA or state.get("rehearsal_sha")!=self.pool_sha:raise ValueError("Guarded cursor identity mismatch")
            if set(state["offsets"])!=set(DOMAINS) or set(state["pending"])!=set(DOMAINS):raise ValueError("Guarded cursor domain mismatch")
            if any(type(v) is not int or v<0 for v in state["offsets"].values()):raise ValueError("Invalid raw offset")
            self.rehearsal_pos=state["rehearsal_pos"]
            if type(state["step"]) is not int or state["step"]<0 or self.rehearsal_pos!=6*state["step"]:raise ValueError("Invalid rehearsal position")
            if state.get("source_state")!={}:raise ValueError("Opaque state is not authoritative")
        super().__init__(tok,sources,prepared,state,mixture="qa_enriched")
    def _open(self,k):
        if k=="science":
            return super()._open(k)
        from datasets import load_dataset
        s=self.sources[k];kw=dict(split=s["split"],streaming=True,revision=s["revision"])
        ds=load_dataset(s["repo"],s["config"],**kw) if s["config"] else load_dataset(s["repo"],**kw)
        # Reopen the pinned, unshuffled raw stream at the committed example count.
        # No HF implementation-specific state is loaded or compared.
        self.opened[k]=ds.skip(self.offsets[k])
        self.iterators[k]=iter(self.opened[k])
    def _rows(self,k,item):
        if k!="qa":return super()._rows(k,item)
        ctx=str(item.get("context",""));q=str(item.get("question",""));ans=item.get("answers",{})
        texts=ans.get("text",[]);starts=ans.get("answer_start",[])
        if not texts or not starts:return []
        a=str(texts[0]);pos=int(starts[0])
        if not a or pos<0 or ctx[pos:pos+len(a)]!=a:return []
        key=hashlib.sha256(ctx.encode()).hexdigest()
        if int(key,16)%100<15 or key in self.blocked_docs:return []
        # Retain the answer-bearing context, including for longer passages.
        rows=self._chat(ctx+"\nQuestion: "+q,a,k)
        if not rows:
            for radius in (350,240,160,96,48,24):
                left=max(0,pos-radius);right=min(len(ctx),pos+len(a)+radius)
                rows=self._chat(ctx[left:right]+"\nQuestion: "+q,a,k)
                if rows:break
        if rows:
            self.docs.add(key)
            for r in rows:r["origin"]="qa_fresh"
        return rows
    def plan(self):
        if self.issued is not None:raise ValueError("Uncommitted guarded batch")
        batches=[]
        for rank,counts in enumerate(qa_counts()):
            rows=[]
            for k,n in counts.items():
                if k!="qa":rows.extend(self.take(k,n));continue
                for _ in range(REHEARSAL_PER_RANK):
                    rows.append(copy.deepcopy(self.pool[self.rehearsal_pos%len(self.pool)]))
                    self.rehearsal_pos+=1
                rows.extend(self.take(k,n-REHEARSAL_PER_RANK))
            random.Random(731827+2*self.step+rank).shuffle(rows)
            if len(rows)!=24 or len({row_hash(r) for r in rows})!=24:raise ValueError("Guarded batch size/duplicate")
            batches.append(rows)
        self.issued=batches;return batches
    def state_dict(self):
        if self.issued is not None:raise ValueError("Cannot save issued batch")
        if self.rehearsal_pos!=6*self.step:raise ValueError("Rehearsal progress mismatch")
        return dict(schema=SCHEMA,sources=copy.deepcopy(self.sources),mixture=self.mixture,step=self.step,seen=sorted(self.seen),docs=sorted(self.docs),pending=copy.deepcopy(self.pending),offsets=dict(self.offsets),source_state={},rehearsal_sha=self.pool_sha,rehearsal_pos=self.rehearsal_pos)
