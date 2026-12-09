"""Bound the shared prepared-data DDP candidate with the existing Linux watchdog."""
import argparse,sys,os
from pathlib import Path
from pixel2.process_watchdog import run_bounded
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seconds",type=int,default=400)
    args,remaining=p.parse_known_args()
    if not 1<=args.seconds<=480:raise ValueError("Maximum 480s candidate time")
    cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2","-m","pixel2.training.run_prepared","--seconds",str(args.seconds),*remaining]
    run_bounded("prepared_candidate",cmd,Path.cwd(),env=dict(os.environ,OMP_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false"),timeout=args.seconds+30,completion_grace=15,stall_timeout=120,failure_grace=3)
if __name__=="__main__":main()
