"""Transactional buffered stream. A checkpoint contains committed state AND
the next batches with their complete post-commit state. Recovery consumes these
exact rows, not a newly reconstructed iterator. The physical stream is opened
at the tail of the buffer only when more rows are needed."""
import copy,hashlib,json
from pixel2.datasets.guarded import GuardedCursor
from pixel2.datasets.balanced import DOMAINS,row_hash,validate_row
SCHEMA="buffered-raw-offset-v2"
def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
class RawCursor(GuardedCursor):
    def _open(self,k):
        if k=="science":return super()._open(k)
        from datasets import load_dataset
        s=self.sources[k];kw=dict(split=s["split"],streaming=True,revision=s["revision"])
        ds=load_dataset(s["repo"],s["config"],**kw) if s["config"] else load_dataset(s["repo"],**kw)
        # Explicit raw iteration, not HF skip transformations. The pinned raw
        # count includes rejected examples, not just accepted training rows.
        it=iter(ds)
        for _ in range(self.offsets[k]):next(it)
        self.opened[k]=ds;self.iterators[k]=it

class BufferedCursor:
    def __init__(self,tok,sources,prepared,state,blocked_rows=(),blocked_docs=(),raw_factory=RawCursor):
        self.queue=[];self.issued=None
        if state.get("schema")==SCHEMA:
            self.committed=copy.deepcopy(state["committed"]);self.queue=copy.deepcopy(state["queue"])
            if len(self.queue)>3:raise ValueError("Oversize lookahead")
        else:self.committed=copy.deepcopy(state)
        prev=self.committed
        self.blocked=set(blocked_rows);self.blocked_docs=set(blocked_docs)
        for item in self.queue:
            self.validate_item(prev,item);prev=item["after"]
        self.raw=raw_factory(tok,sources,prepared,prev)
        self.raw.blocked.update(self.blocked);self.raw.blocked_docs.update(self.blocked_docs)
        if self.raw.seen&self.raw.blocked or self.raw.docs&self.blocked_docs:raise ValueError("Evaluation leakage")
        if self.raw.state_dict()!=prev:raise ValueError("Tail cursor differs from committed buffer")
    @property
    def iterators(self):return self.raw.iterators
    @property
    def opened(self):return self.raw.opened
    def validate_item(self,before,item):
        after=item["after"];rows=item["rows"]
        if item["before_sha256"]!=fingerprint(before) or after["step"]!=before["step"]+1 or after["rehearsal_pos"]!=before["rehearsal_pos"]+6:raise ValueError("Invalid buffered transition")
        if any(after["offsets"][k]<before["offsets"][k] for k in DOMAINS):raise ValueError("Raw offsets rewound")
        if not set(before["seen"])<=set(after["seen"]) or not set(before["docs"])<=set(after["docs"]):raise ValueError("Dedup history rewound")
        if any(after[k]!=before[k] for k in ("sources","schema","mixture","rehearsal_sha","source_state")):raise ValueError("Stream identity changed")
        if len(rows)!=2 or any(len(rr)!=24 for rr in rows):raise ValueError("Invalid buffered dimensions")
        fresh=[]
        for rr in rows:
            for r in rr:validate_row(r)
            if sum(r.get("origin")=="qa_rehearsal" for r in rr)!=3:raise ValueError("QA rehearsal count")
            if len({row_hash(r) for r in rr})!=24:raise ValueError("Duplicate rank rows")
            fresh.extend(row_hash(r) for r in rr if r.get("origin")!="qa_rehearsal")
        if len(set(fresh))!=len(fresh) or set(fresh)!=set(after["seen"])-set(before["seen"]) or set(fresh)&self.blocked:raise ValueError("Buffered row ledger mismatch")
    def freeze(self,n=3):
        if self.issued is not None or not 0<=n<=3:raise ValueError("Freeze at committed boundary")
        if not self.queue:self.committed=self.raw.state_dict()
        while len(self.queue)<n:
            before=self.queue[-1]["after"] if self.queue else self.committed
            if self.raw.state_dict()!=before:raise ValueError("Physical tail mismatch")
            rows=self.raw.plan();self.raw.commit()
            item=dict(before_sha256=fingerprint(before),rows=copy.deepcopy(rows),after=self.raw.state_dict())
            self.validate_item(before,item);self.queue.append(item)
    def plan(self):
        if self.issued is not None:raise ValueError("Uncommitted batch")
        self.issued=copy.deepcopy(self.queue[0]["rows"]) if self.queue else self.raw.plan()
        return self.issued
    def commit(self):
        if self.issued is None:raise ValueError("Missing issued batch")
        if self.queue:
            if self.issued!=self.queue[0]["rows"]:raise ValueError("Stale buffered commit")
            self.validate_item(self.committed,self.queue[0])
            self.committed=self.queue.pop(0)["after"]
        else:
            self.raw.commit();self.committed=None
        self.issued=None
    def state_dict(self):
        if self.issued is not None:raise ValueError("Uncommitted buffered batch")
        return dict(schema=SCHEMA,committed=copy.deepcopy(self.committed) if self.queue else self.raw.state_dict(),queue=copy.deepcopy(self.queue))
    def committed_state(self):return self.state_dict()["committed"]
