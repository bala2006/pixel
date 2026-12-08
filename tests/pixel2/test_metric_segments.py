import csv,json,tempfile,unittest
from pathlib import Path
from pixel2.metric_segments import write_segment,verify_segment,resume_segment,CATALOG,CSV

class SegmentTests(unittest.TestCase):
    def rows(self,a,b):
        return [dict(step=i,total_tokens=i*4096,loss=1/i,grad_norm=1,lr=.01,allocated_gib=1,reserved_gib=2,tokens_per_second=100,elapsed_s=i) for i in range(a,b+1)]
    def test_two_intervals_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);a=p/"a";b=p/"b";a.mkdir();b.mkdir()
            e1={"step":3,"sha256":"a"*64};e2={"step":6,"sha256":"b"*64}
            rows=self.rows(1,3);r1,i1=write_segment(a,e1,rows,[])
            catalog=verify_segment(a,r1,i1)
            pending,restored=resume_segment(a,e1,rows,[])
            self.assertEqual(pending,[]);self.assertEqual(restored,catalog)
            r2,i2=write_segment(b,e2,self.rows(4,6),catalog)
            self.assertEqual(verify_segment(b,r2,i2),[r1,r2])
            self.assertEqual(len(list(csv.DictReader((b/CSV).read_text().splitlines()))),3)
            pending,restored=resume_segment(b,e1,rows,[])
            self.assertEqual(pending,rows);self.assertEqual(restored,[])
    def test_corruption_never_acknowledges(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);e={"step":2,"sha256":"c"*64};rows=self.rows(1,2)
            record,index=write_segment(p,e,rows,[])
            with (p/CSV).open("a") as f:f.write("corrupt")
            with self.assertRaisesRegex(ValueError,"checksum"):verify_segment(p,record,index)
            with self.assertRaisesRegex(ValueError,"checksum"):resume_segment(p,e,rows,[])
    def test_resume_rejects_metrics_value_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);entry={"step":2,"sha256":"e"*64};rows=self.rows(1,2)
            write_segment(p,entry,rows,[])
            rows[0]["loss"]=100
            with self.assertRaisesRegex(ValueError,"differ"):resume_segment(p,entry,rows,[])
    def test_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=self.rows(1,2);rows[0]["loss"]=float("nan")
            with self.assertRaisesRegex(ValueError,"Nonfinite"):write_segment(Path(tmp),{"step":2,"sha256":"f"*64},rows,[])
    def test_gap_and_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);e={"step":3,"sha256":"d"*64}
            for rows in (self.rows(2,3),self.rows(1,2)+self.rows(2,3)):
                with self.assertRaisesRegex(ValueError,"Missing"):write_segment(p,e,rows,[])
if __name__=="__main__":unittest.main()
