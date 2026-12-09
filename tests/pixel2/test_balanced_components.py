import copy, math, unittest, tempfile, json
from pathlib import Path
import torch
from pixel2.datasets.balanced import DOMAINS,BalancedCursor,pack_rows,row_hash
from pixel2.training.objectives import domain_ce
from pixel2.quality_guard import retention_failures
from pixel2.research import AttemptRecorder

def pools(n=20):
    return {k:[dict(kind=k,ids=[1,3+100*j+i,2],start=i%2) for i in range(n)] for j,k in enumerate(DOMAINS)}

class BalancedTests(unittest.TestCase):
    def test_disjoint_and_replay(self):
        c=BalancedCursor(pools())
        p=c.plan();self.assertEqual(p,c.plan())
        self.assertEqual([len(x) for x in p.rank_rows],[16,16])
        self.assertFalse({row_hash(x) for x in p.rank_rows[0]}&{row_hash(x) for x in p.rank_rows[1]})
        c.commit(p)
        with self.assertRaises(ValueError):c.commit(p)
        restored=BalancedCursor(pools(),state=c.state_dict())
        self.assertEqual(restored.plan(),c.plan())
    def test_exhaustion_and_invalid_state(self):
        c=BalancedCursor(pools(1))
        with self.assertRaises(EOFError):c.plan()
        self.assertEqual(c.step,0)
        a=BalancedCursor(pools());state=a.state_dict();state["step"]=1
        with self.assertRaises(ValueError):BalancedCursor(pools(),state=state)
    def test_restore_rejects_redistributed_domain_positions(self):
        c=BalancedCursor(pools())
        c.commit(c.plan())
        state=c.state_dict()
        state["positions"][0]-=1
        state["positions"][1]+=1
        # Total consumed rows is unchanged but the per-domain replay is wrong.
        with self.assertRaises(ValueError):
            BalancedCursor(pools(),state=state)
    def test_cursor_counts_match_all_batch_sizes(self):
        for batch in range(7,49):
            for world in (1,2,3):
                p={k:[dict(kind=k,ids=[1,3+1000*j+i,2],start=i%2) for i in range(160)] for j,k in enumerate(DOMAINS)}
                c=BalancedCursor(p,batch_per_rank=batch,world_size=world)
                for _ in range(5):
                    c.commit(c.plan())
                    self.assertEqual(c.state_dict()["positions"],c._expected_positions(c.step))
                restored=BalancedCursor(p,batch_per_rank=batch,world_size=world,state=c.state_dict())
                self.assertEqual(restored.plan(),c.plan())
    def test_mutated_input_or_issued_plan_cannot_rewrite_pool(self):
        p=pools()
        c=BalancedCursor(p)
        original=c.plan()
        p["fineweb"][0]["ids"][1]=65535
        self.assertEqual(c.plan(),original)
        issued=c.plan()
        issued.rank_rows[0][0]["ids"][1]=65535
        with self.assertRaises(ValueError):
            c.commit(issued)
        self.assertEqual(c.step,0)
        self.assertEqual(c.plan(),original)
    def test_overlap(self):
        p=pools();p["qa"][0]["ids"]=p["story"][0]["ids"]
        with self.assertRaises(ValueError):BalancedCursor(p)
    def test_weighted_loss_and_gradients(self):
        b=pack_rows(BalancedCursor(pools()).plan().rank_rows[0],0,sequence_length=4)
        # Use small logits; actual labels fit 1024. Unequal label counts remain.
        torch.manual_seed(3);z=torch.randn(16,4,1024,requires_grad=True)
        a=domain_ce(z,b,"baseline");g=torch.autograd.grad(a,z,retain_graph=True)[0]
        v=domain_ce(z,b,"weighted");h=torch.autograd.grad(v,z)[0]
        self.assertTrue(torch.allclose(a,v,atol=1e-6))
        self.assertTrue(torch.allclose(g,h,atol=1e-7,rtol=1e-5))
        self.assertAlmostEqual(float(b["weights"].sum()),1.,places=6)
        self.assertEqual(sum(b["counts"].values()),int(b["mask"].sum()))
    def test_quality_ratio_not_ce_ratio(self):
        def report(ce):return {k:dict(scores={"story":{"ce":ce}},n=14,nonempty=14,repetitive=0) for k in ("flash","pro")}
        self.assertFalse(retention_failures(report(3),report(3+math.log(1.3)),{"story":1.3}))
        self.assertTrue(retention_failures(report(3),report(3.5),{"story":1.3}))
    def test_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            r=AttemptRecorder(d,"exp","v1",{"source":"abc"})
            r.event("update",step=1,loss=2.);r.finish("COMPLETE")
            self.assertEqual(json.loads((r.path/"run.json").read_text())["state"],"COMPLETE")
            self.assertEqual(len((r.path/"events.jsonl").read_text().splitlines()),2)
            with self.assertRaises(FileExistsError):AttemptRecorder(d,"exp","v1",{})
            with self.assertRaises(ValueError):AttemptRecorder(d,"../exp","v1",{})
if __name__=="__main__":unittest.main()
