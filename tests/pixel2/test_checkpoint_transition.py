import tempfile,unittest
from pathlib import Path
import torch
from pixel2 import persistent_checkpoint as ck
from pixel2.checkpoint_transition import migrate_generations,validate_transition

class TransitionTests(unittest.TestCase):
    def identities(self):
        core={k:"same" for k in ("__init__.py","model.py","losses.py","data.py")}
        old={"config":{"batch":16},"schedule":{"warmup":1},"source_revision":"old","runner_sha256":"a","source":{**core,"session1_stream_worker.py":"a"}}
        new={**old,"source_revision":"new","runner_sha256":"b","source":{**core,"session1_stream_worker.py":"b"}}
        return old,new
    def state(self,step,identity,parent):
        return dict(model={"weight":torch.tensor([float(step)])},optimizer={"state":{"x":torch.tensor([2.])}},scheduler={"last_epoch":step},scaler={"scale":128.},step=step,total_tokens=4096*step,dataset_cursor={"source_row":step},pending_data=[1,2],rank_states=[{"cpu":torch.get_rng_state()}],sampling_state=[{"seed":42}],identity=identity,metrics={"loss":2.},parent_checkpoint=parent,training_history=[{"step":step}])
    def evidence(self,old,sha):
        return dict(status="passed",identity=old,checkpoint_sha=sha,source_runs={"training":16,"recovery":17,"control":20},quality_pass=True,resume_pass=True,remote_verified=True,metrics_verified=True,process_exit_pass=True)
    def test_migration_preserves_state(self):
        old,new=self.identities()
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/"original";b=Path(tmp)/"new"
            first=ck.write_generation(a,self.state(2,old,None),old)
            second=ck.write_generation(a,self.state(12,old,first["sha256"]),old)
            original,_=ck.load_latest(a)
            mapping=migrate_generations(a,b,self.evidence(old,second["sha256"]),new,"new")
            restored,entry=ck.load_latest(b)
            self.assertEqual(len(mapping),2)
            self.assertEqual(restored["identity"],new)
            for k in ("step","total_tokens","scheduler","scaler","dataset_cursor","pending_data","metrics","training_history"):
                self.assertEqual(restored[k],original[k])
            self.assertTrue(torch.equal(restored["model"]["weight"],original["model"]["weight"]))
            self.assertTrue(torch.equal(restored["optimizer"]["state"]["x"],original["optimizer"]["state"]["x"]))
            self.assertTrue(torch.equal(restored["rank_states"][0]["cpu"],original["rank_states"][0]["cpu"]))
            self.assertEqual(ck._read_manifest(a)["generations"][0],second)
            self.assertEqual(entry["sha256"],mapping[-1]["new_sha256"])
    def test_reject_changed_training_identity(self):
        old,new=self.identities()
        new["config"]={"batch":8}
        with self.assertRaisesRegex(ValueError,"configuration"):validate_transition(self.evidence(old,"x"),new,"new")
    def test_reject_changed_core(self):
        old,new=self.identities();new["source"]["model.py"]="changed"
        with self.assertRaisesRegex(ValueError,"Core training"):validate_transition(self.evidence(old,"x"),new,"new")
if __name__=="__main__":unittest.main()
