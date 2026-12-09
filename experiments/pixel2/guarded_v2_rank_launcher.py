"""Direct dual-rank launcher: same env:// NCCL world, bounded by outer watchdog.
Successful worker exit is explicit ONLY after worker main() returns and its
finally block has completed. Exceptions propagate as nonzero process exits.
"""
import json,os,socket,subprocess,sys,time
from pathlib import Path

def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    entry=Path(__file__).with_name("guarded_v2_rank_entry.py")
    children=[]
    try:
        for rank in range(2):
            env=dict(os.environ,MASTER_ADDR="127.0.0.1",MASTER_PORT=str(port),WORLD_SIZE="2",RANK=str(rank),LOCAL_RANK=str(rank),LOCAL_WORLD_SIZE="2",OMP_NUM_THREADS="1")
            children.append(subprocess.Popen([sys.executable,"-u",str(entry),*sys.argv[1:]],env=env))
        while True:
            rc=[p.poll() for p in children]
            if any(v is not None and v!=0 for v in rc):
                raise RuntimeError(f"Rank exit failure: {rc}")
            if rc==[0,0]:
                print(json.dumps({"stage":"rank_processes_exited","returncodes":rc}),flush=True)
                return
            time.sleep(.2)
    finally:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:
            if p.poll() is None:
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=2)
if __name__=="__main__":main()
