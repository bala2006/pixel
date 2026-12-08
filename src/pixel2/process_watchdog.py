"""Linux child process watchdog; never waits for pipe EOF."""
import json, os, signal, subprocess, tempfile, time

def run_bounded(label, cmd, cwd, env=None, timeout=300, completion_grace=None, retain_updates=True, isolated_group=True):
    start=time.monotonic(); last=start; complete=None; events=[]; offset=0; pending=b""
    def log(stage, **extra):
        print(json.dumps({"stage":stage,"phase":label,**extra}),flush=True)
    log("process_start",timeout_s=timeout)
    with tempfile.TemporaryFile(mode="w+b",dir=cwd) as out:
        reader=os.open(f"/proc/self/fd/{out.fileno()}",os.O_RDONLY)
        p=None; succeeded=False
        def drain():
            nonlocal offset,pending,complete
            while True:
                chunk=os.pread(reader,65536,offset)
                if not chunk: break
                offset+=len(chunk); pending+=chunk
                lines=pending.split(b"\n"); pending=lines.pop()
                for line in lines:
                    line=line.decode("utf-8",errors="replace").rstrip()
                    print(line,flush=True)
                    try: e=json.loads(line)
                    except ValueError: continue
                    if isinstance(e,dict) and "stage" in e:
                        if retain_updates or e["stage"]!="update":events.append(e)
                        if e["stage"]=="complete": complete=time.monotonic()
        try:
            p=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=isolated_group)
            while True:
                drain(); now=time.monotonic(); rc=p.poll()
                if rc is not None:
                    drain(); log("process_exit",returncode=rc,elapsed_s=round(now-start,2))
                    if rc: raise RuntimeError(f"{label} returned {rc}")
                    succeeded=True
                    return events
                if now-start>=timeout or (complete is not None and completion_grace is not None and now-complete>=completion_grace):
                    raise TimeoutError(f"{label} deadline exceeded; complete_seen={complete is not None}")
                if now-last>=10:
                    log("process_heartbeat",elapsed_s=round(now-start,1),output_bytes=offset,complete_seen=complete is not None)
                    last=now
                time.sleep(.25)
        finally:
            # Root supervisors own a process group; nested upload/download
            # commands stay in it so root cancellation also kills them.
            if p is not None and not succeeded:
                def send(sig):
                    try:
                        if isolated_group:os.killpg(p.pid,sig)
                        elif p.poll() is None:p.send_signal(sig)
                    except ProcessLookupError:pass
                send(signal.SIGTERM)
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:pass
                if isolated_group or p.poll() is None:send(signal.SIGKILL)
                p.wait(timeout=3)
            os.close(reader)
