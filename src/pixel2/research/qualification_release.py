"""Private qualification evidence release; immutable remote version, full-byte verify.

Between isolated experiments there is no active optimizer trajectory; the
verified durable parent is the checkpoint until a candidate is produced.
Never publish to the production checkpoint dataset.
"""
import hashlib,json,os,shutil,subprocess,tarfile,time
from pathlib import Path
from pixel2.research.recorder import atomic_json

INTERVAL=900
def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()

def remaining(deadline,cap):
    n=min(cap,int(deadline-time.monotonic()))
    if n<5:raise TimeoutError("Release deadline")
    return n
def cli(args,deadline,cap=240):
    # Never emit signed URLs or CLI credential output.
    subprocess.run(["kaggle",*args],check=True,timeout=remaining(deadline,cap),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def snapshot(root,stage,seq,parent,checkpoint=None):
    root=Path(root);stage=Path(stage);stage.mkdir(parents=True,exist_ok=False)
    names={}
    bundle=stage/"release.tar"
    with tarfile.open(bundle,"w") as tf:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.is_symlink() or p.suffix==".pt" or p.name.endswith(".tmp"):continue
            rel="evidence/"+p.relative_to(root).as_posix()
            names[rel]=digest(p);tf.add(p,arcname=rel,recursive=False)
        if checkpoint:
            checkpoint=Path(checkpoint)
            for p in (checkpoint,checkpoint.with_name(checkpoint.name+".sha256"),checkpoint.parent/"manifest.json"):
                if not p.is_file():raise ValueError("Incomplete candidate checkpoint")
                rel="checkpoint/"+p.name;names[rel]=digest(p);tf.add(p,arcname=rel,recursive=False)
        manifest=dict(schema_version=1,sequence=seq,checkpoint_kind="candidate" if checkpoint else ("durable_candidate_reference" if parent.get("kind")=="verified_candidate" else "durable_parent_reference"),parent=parent,checkpoint_sha256=digest(checkpoint) if checkpoint else parent["sha256"],files=names,production_authorized=False)
        data=json.dumps(manifest,sort_keys=True,allow_nan=False).encode()
        import io
        info=tarfile.TarInfo("release-manifest.json");info.size=len(data);tf.addfile(info,io.BytesIO(data))
    atomic_json(stage/"release-metadata.json",dict(sequence=seq,sha256=digest(bundle),bytes=bundle.stat().st_size,checkpoint_sha256=manifest["checkpoint_sha256"]))
    return manifest

def verify_bundle(bundle,expected,extract=None):
    if digest(bundle)!=expected:raise ValueError("Remote bundle SHA mismatch")
    with tarfile.open(bundle,"r") as tf:
        manifest=json.load(tf.extractfile("release-manifest.json"))
        members=tf.getmembers()
        if set(m.name for m in members)!=set(manifest["files"])|{"release-manifest.json"} or len(members)!=len(manifest["files"])+1:raise ValueError("Archive inventory mismatch")
        for name,want in manifest["files"].items():
            m=tf.getmember(name)
            if not m.isfile() or Path(name).is_absolute() or ".." in Path(name).parts:raise ValueError("Unsafe member")
            h=hashlib.sha256()
            out=None
            if extract is not None and name.startswith("checkpoint/"):
                p=Path(extract)/Path(name).name;p.parent.mkdir(parents=True,exist_ok=True);out=p.open("wb")
            try:
                with tf.extractfile(m) as f:
                    for b in iter(lambda:f.read(8*1024*1024),b""):
                        h.update(b)
                        if out:out.write(b)
            finally:
                if out:out.close()
            if h.hexdigest()!=want:raise ValueError("Member hash mismatch")
    return manifest

def verify_expanded(root,expected,extract=None):
    """Kaggle expands uploaded tar files into a directory. Verify each original member."""
    root=Path(root)
    mf=root/"release-manifest.json"
    if mf.is_symlink() or not mf.is_file():raise ValueError("Expanded manifest missing")
    manifest=json.loads(mf.read_text())
    if manifest!=expected:raise ValueError("Expanded manifest mismatch")
    names=set(manifest["files"])
    if any(not isinstance(n,str) or Path(n).is_absolute() or ".." in Path(n).parts or n=="release-manifest.json" for n in names):raise ValueError("Unsafe manifest path")
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual!=names|{"release-manifest.json"}:raise ValueError("Expanded inventory mismatch")
    if any(p.is_symlink() for p in root.rglob("*")):raise ValueError("Symlink in expanded release")
    for name,want in manifest["files"].items():
        p=root/name
        if digest(p)!=want:raise ValueError("Expanded member SHA mismatch: "+name)
        if extract is not None and name.startswith("checkpoint/"):
            out=Path(extract)/Path(name).name;out.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(p,out)
            except OSError:shutil.copyfile(p,out)
    return manifest

def verify_download(remote,meta,manifest,extract=None):
    remote=Path(remote)
    if json.loads((remote/"release-metadata.json").read_text())!=meta:raise ValueError("Stale release")
    archive=remote/"release.tar"
    if archive.is_file():
        got=verify_bundle(archive,meta["sha256"],extract)
        representation="original_tar"
    else:
        got=verify_expanded(remote/"release",manifest,extract)
        representation="expanded_members"
    if got!=manifest:raise ValueError("Manifest mismatch")
    return representation

def publish(root,work,dataset,seq,parent,deadline,checkpoint=None):
    work=Path(work);stage=work/("stage-"+str(seq));remote=work/("remote-"+str(seq));remote.mkdir(parents=True,exist_ok=False)
    m=snapshot(root,stage,seq,parent,checkpoint)
    meta=json.loads((stage/"release-metadata.json").read_text())
    atomic_json(stage/"dataset-metadata.json",dict(id=dataset,title=dataset.split("/")[-1].replace("-"," ").title(),licenses=[{"name":"other"}],isPrivate=True))
    # Each release is a new dataset version; no --public flag.
    action=["datasets","create","-p",str(stage),"-r","zip"] if seq==1 else ["datasets","version","-p",str(stage),"-m","qualification release "+str(seq)+" "+meta["sha256"][:12],"-r","zip"]
    upload_error=None
    try:cli(action,deadline,230)
    except (OSError,subprocess.SubprocessError,TimeoutError) as e:upload_error=type(e).__name__
    print(json.dumps(dict(stage="release_upload_attempt",sequence=seq,upload_error=upload_error)),flush=True)
    # Kaggle expands release.tar on ingestion. Retrieve the exact version as a
    # whole dataset, then validate all expanded bytes (or original tar if retained).
    # Sequence numbers are dataset versions in this fresh, single-writer dataset.
    versioned=dataset+"/"+str(seq)
    while time.monotonic()+15<deadline:
        try:
            for p in remote.glob("*"):
                if p.is_dir():shutil.rmtree(p)
                else:p.unlink()
            cli(["datasets","download","-d",versioned,"-p",str(remote),"--unzip","-o"],deadline,240)
            restored=work/("restored-"+str(seq))
            shutil.rmtree(restored,ignore_errors=True)
            representation=verify_download(remote,meta,m,restored)
            if checkpoint:
                from pixel2.persistent_checkpoint import load_latest
                state,entry=load_latest(restored)
                if entry["sha256"]!=m["checkpoint_sha256"]:raise ValueError("Wrong restored candidate")
                del state
            if time.monotonic()>deadline:raise TimeoutError("Release verified too late")
            receipt=dict(sequence=seq,dataset=dataset,dataset_version=seq,verification="FULL_BYTES_VERIFIED",representation=representation,local_bundle_sha256=meta["sha256"],checkpoint_sha256=m["checkpoint_sha256"],checkpoint_kind=m["checkpoint_kind"],upload_error=upload_error,verified_monotonic=time.monotonic())
            atomic_json(Path(root)/("release-"+str(seq)+".json"),receipt)
            shutil.rmtree(remote);shutil.rmtree(stage)
            return receipt,restored
        except (OSError,ValueError,KeyError,RuntimeError,TimeoutError,subprocess.SubprocessError) as e:
            print(json.dumps(dict(stage="release_verify_retry",sequence=seq,error_type=type(e).__name__,returncode=getattr(e,"returncode",None),representation="full_dataset_version")),flush=True)
            time.sleep(min(3,max(0,deadline-time.monotonic())))
    raise RuntimeError("Remote release not verified before deadline; local evidence retained")
