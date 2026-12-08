import os,sys,tempfile,unittest
from pathlib import Path
from pixel2.process_watchdog import run_bounded

@unittest.skipUnless(sys.platform.startswith("linux"),"Linux /proc watchdog")
class WatchdogTests(unittest.TestCase):
    def test_success_and_metrics_not_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            events=run_bounded("test",[sys.executable,"-u","-c",'print(\'{"stage":"update","step":1}\');print(\'{"stage":"complete"}\')'],tmp,timeout=5,retain_updates=False)
            self.assertEqual(events,[{"stage":"complete"}])
    def test_completed_but_hanging_process_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TimeoutError):
                run_bounded("hang",[sys.executable,"-u","-c",'import time;print(\'{"stage":"complete"}\');time.sleep(20)'],tmp,timeout=3,completion_grace=.5)
    def test_nonzero_exit_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,"returned 7"):
                run_bounded("failure",[sys.executable,"-c","raise SystemExit(7)"],tmp,timeout=5)
if __name__=="__main__":unittest.main()
