"""Bounded explicit process termination only after successful live worker return."""
import json,os,sys,traceback
from guarded_foundation_v2_worker import main
if __name__=="__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush();sys.stderr.flush()
        os._exit(1)
    print(json.dumps({"stage":"rank_exit_ready","rank":int(os.environ["RANK"])}),flush=True)
    sys.stdout.flush();sys.stderr.flush()
    os._exit(0)
