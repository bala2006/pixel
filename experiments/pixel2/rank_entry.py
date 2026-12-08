"""Explicit successful exit after normal worker cleanup, never on exceptions."""
import json,os,sys
from pixel2.session1_stream_worker import main
if __name__=="__main__":
    main()
    print(json.dumps({"stage":"rank_exit_ready","rank":int(os.environ["RANK"])}),flush=True)
    sys.stdout.flush();sys.stderr.flush()
    os._exit(0)
