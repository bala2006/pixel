"""Flat immutable checkpoint releases, with byte-identical reconstruction.
Avoid Kaggle's nested archive extraction/ingestion path. Binary envelopes prevent
archive sniffing; all evidence and checkpoint parts are independently verified.
"""
import gzip,hashlib,io,json,os,shutil,subprocess,tarfile,time
from pathlib import Path
from pixel2.research.recorder import atomic_json
from pixel2.research.qualification_release import digest,remaining,INTERVAL

HEADER=b"PIXEL2-OPAQUE-V1\n"
PART_BYTES=256*1024*1024
BLOCK=8*1024*1024
def emit(stage,**kw):print(json.dumps(dict(stage=stage,**kw),allow_nan=False),flush=True)
def classify(stderr):
    s=(stderr or "").lower()
    if "429" in s or "rate limit" in s:return "rate_limited"
    if "403" in s or "401" in s or "unauthorized" in s:return "auth_or_permission"
    if "404" in s or "not found" in s or "not ready" in s or "processing" in s:return "not_ready_or_not_found"
    if "timeout" in s or "timed out" in s:return "network_timeout"
    if "quota" in s or "storage limit" in s:return "quota"
    if "connection" in s:return "network_connection"
    return "cli_nonzero"
class CLIError(RuntimeError):
    pass
def safe_cli(args,deadline,cap):
    # Retain only classified stderr, never signed URLs, credentials or raw API errors.
    try:
        p=subprocess.run(["kaggle",*args],timeout=remaining(deadline,cap),capture_output=True,text=True,errors="replace")
    except subprocess.TimeoutExpired as e:raise CLIError("cli_timeout") from None
    if p.returncode:raise CLIError(classify(p.stderr+" "+p.stdout))
def entry(path):
    return dict(sha256=digest(path),bytes=path.stat().st_size)
def snapshot(root,stage,seq,parent,checkpoint=None,part_bytes=PART_BYTES):
    root=Path(root);stage=Path(stage);stage.mkdir(parents=True,exist_ok=False)
    if part_bytes<=0:raise ValueError("part size")
    evidence={};parts=[]
    archive=stage/"evidence.bin"
    # All small artifacts in one opaque compressed stream. No expanding 80+
    # individually ingested members on every version.
    with archive.open("wb") as stream:
        stream.write(HEADER)
        with gzip.GzipFile(fileobj=stream,mode="wb",compresslevel=3,mtime=0) as compressed, tarfile.open(fileobj=compressed,mode="w|") as tf:
            for p in sorted(root.rglob("*")):
                if not p.is_file() or p.is_symlink() or p.suffix==".pt" or p.name.endswith(".tmp"):continue
                n="evidence/"+p.relative_to(root).as_posix()
                evidence[n]=entry(p);tf.add(p,arcname=n,recursive=False)
            if checkpoint is not None:
                cp=Path(checkpoint)
                for p in (cp.with_name(cp.name+".sha256"),cp.parent/"manifest.json"):
                    if not p.is_file():raise ValueError("Missing checkpoint metadata")
                    n="checkpoint/"+p.name;evidence[n]=entry(p);tf.add(p,arcname=n,recursive=False)
    sha=parent["sha256"];filename=None;size=0
    if checkpoint is not None:
        cp=Path(checkpoint);filename=cp.name;size=cp.stat().st_size
        h=hashlib.sha256()
        with cp.open("rb") as src:
            while True:
                first=src.read(min(BLOCK,part_bytes))
                if not first:break
                p=stage/("part-%04d.bin"%len(parts));n=len(first)
                with p.open("wb") as out:
                    out.write(HEADER);out.write(first);h.update(first)
                    while n<part_bytes:
                        b=src.read(min(BLOCK,part_bytes-n))
                        if not b:break
                        out.write(b);h.update(b);n+=len(b)
                parts.append(dict(name=p.name,payload_bytes=n,**entry(p)))
        sha=h.hexdigest()
        if not parts or sum(p["payload_bytes"] for p in parts)!=size or cp.with_name(cp.name+".sha256").read_text().strip()!=sha:raise ValueError("Checkpoint staging mismatch")
    manifest=dict(schema="pixel2-flat-v1",sequence=seq,parent=parent,checkpoint_kind="candidate" if checkpoint else "durable_candidate_reference",checkpoint_sha256=sha,checkpoint_file=filename,checkpoint_bytes=size,parts=parts,evidence=evidence,evidence_archive=entry(archive))
    atomic_json(stage/"release-manifest.json",manifest)
    return manifest

def safe_name(name):
    p=Path(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name
def verify(remote,expected,restored):
    remote=Path(remote);restored=Path(restored)
    m=json.loads((remote/"release-manifest.json").read_text())
    if m!=expected or m["schema"]!="pixel2-flat-v1":raise ValueError("Remote manifest mismatch")
    names={"release-manifest.json","evidence.bin"}|{p["name"] for p in m["parts"]}
    if any(p.is_symlink() for p in remote.rglob("*")) or {p.relative_to(remote).as_posix() for p in remote.rglob("*") if p.is_file()}!=names:raise ValueError("Remote inventory mismatch")
    archive=remote/"evidence.bin"
    if entry(archive)!=m["evidence_archive"]:raise ValueError("Evidence archive hash mismatch")
    restored.mkdir(parents=True,exist_ok=False)
    seen=set()
    with archive.open("rb") as stream:
        if stream.read(len(HEADER))!=HEADER:raise ValueError("Evidence header")
        with tarfile.open(fileobj=stream,mode="r|gz") as tf:
            for member in tf:
                n=member.name
                if not member.isfile() or not safe_name(n) or n in seen or n not in m["evidence"]:raise ValueError("Evidence member identity")
                seen.add(n);h=hashlib.sha256();size=0
                target=None
                if n.startswith("checkpoint/"):
                    target=(restored/Path(n).name).open("wb")
                try:
                    with tf.extractfile(member) as src:
                        for b in iter(lambda:src.read(BLOCK),b""):
                            size+=len(b);h.update(b)
                            if target:target.write(b)
                finally:
                    if target:target.close()
                if dict(sha256=h.hexdigest(),bytes=size)!=m["evidence"][n]:raise ValueError("Evidence member hash mismatch")
    if seen!=set(m["evidence"]):raise ValueError("Missing evidence members")
    if m["checkpoint_kind"]=="candidate":
        name=m["checkpoint_file"]
        if not name or Path(name).name!=name or not name.endswith(".pt"):raise ValueError("Checkpoint filename")
        h=hashlib.sha256();size=0
        with (restored/name).open("wb") as out:
            for i,p in enumerate(m["parts"]):
                if p["name"]!="part-%04d.bin"%i:raise ValueError("Part order")
                src=remote/p["name"]
                if entry(src)!={k:p[k] for k in ("sha256","bytes")}:raise ValueError("Part checksum")
                with src.open("rb") as f:
                    if f.read(len(HEADER))!=HEADER:raise ValueError("Part header")
                    n=0
                    for b in iter(lambda:f.read(BLOCK),b""):out.write(b);h.update(b);n+=len(b)
                    if n!=p["payload_bytes"]:raise ValueError("Part length")
                    size+=n
        if size!=m["checkpoint_bytes"] or h.hexdigest()!=m["checkpoint_sha256"]:raise ValueError("Reconstructed checkpoint mismatch")
    elif m["parts"] or m["checkpoint_file"] is not None:raise ValueError("Invalid reference release")
    return m

def publish(root,work,dataset,seq,parent,deadline,checkpoint=None):
    work=Path(work);stage=work/("flat-stage-"+str(seq));remote=work/("flat-remote-"+str(seq));restored=work/("flat-restored-"+str(seq))
    started=time.monotonic();m=snapshot(root,stage,seq,parent,checkpoint)
    manifest_sha=digest(stage/"release-manifest.json")
    atomic_json(stage/"dataset-metadata.json",dict(id=dataset,title=dataset.split("/")[-1].replace("-"," ").title(),licenses=[{"name":"other"}],isPrivate=True))
    action=["datasets","create","-p",str(stage),"-r","skip"] if seq==1 else ["datasets","version","-p",str(stage),"-m","flat release "+str(seq)+" "+manifest_sha[:12],"-r","skip"]
    upload_error=None
    try:safe_cli(action,deadline,300)
    except (OSError,RuntimeError,TimeoutError) as e:upload_error=str(e) if isinstance(e,CLIError) else type(e).__name__
    emit("release_upload_attempt",sequence=seq,upload_error=upload_error,parts=len(m["parts"]),staging_and_upload_seconds=time.monotonic()-started)
    wait=3;attempt=0
    while time.monotonic()+20<deadline:
        attempt+=1
        shutil.rmtree(remote,ignore_errors=True);remote.mkdir()
        shutil.rmtree(restored,ignore_errors=True)
        try:
            safe_cli(["datasets","download","-d",dataset+"/"+str(seq),"-p",str(remote),"--unzip","-o"],deadline,240)
            verify(remote,m,restored)
            if checkpoint is not None:
                from pixel2.persistent_checkpoint import load_latest
                state,entry_=load_latest(restored)
                if entry_["sha256"]!=m["checkpoint_sha256"]:raise ValueError("Wrong restored candidate")
                del state
            now=time.monotonic()
            if now>deadline:raise TimeoutError("Remote verification deadline")
            receipt=dict(sequence=seq,dataset=dataset,dataset_version=seq,verification="FULL_BYTES_VERIFIED",representation="flat_binary_parts_v1",manifest_sha256=manifest_sha,checkpoint_sha256=m["checkpoint_sha256"],checkpoint_kind=m["checkpoint_kind"],parts=len(m["parts"]),upload_error=upload_error,download_attempts=attempt,publication_seconds=now-started,verified_monotonic=now)
            atomic_json(Path(root)/("release-"+str(seq)+".json"),receipt)
            shutil.rmtree(remote);shutil.rmtree(stage)
            return receipt,restored
        except (OSError,ValueError,KeyError,RuntimeError,TimeoutError,tarfile.TarError) as e:
            emit("release_verify_retry",sequence=seq,attempt=attempt,error_type=type(e).__name__,reason=str(e) if isinstance(e,CLIError) else type(e).__name__)
            time.sleep(min(wait,max(0,deadline-time.monotonic()-20)));wait=min(15,wait*1.5)
    raise RuntimeError("Remote release not verified before deadline; local checkpoint and staging retained")
