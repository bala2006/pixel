"""Crash-safe, immutable checkpoint generations for Pixel 2.

A manifest is advanced only after a generation and its SHA-256 sidecar are
atomically written and verified. Publication snapshots include two complete,
independently loadable generations; pruning is an explicit post-publication
operation so an interrupted upload cannot remove the last local recovery point.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch

SCHEMA_VERSION = 1
REQUIRED_STATE = {
    "model", "optimizer", "scheduler", "scaler", "step", "total_tokens",
    "dataset_cursor", "pending_data", "rank_states", "sampling_state",
    "identity", "metrics", "parent_checkpoint",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _read_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        return {"schema_version": SCHEMA_VERSION, "identity": None, "generations": []}
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("schema_version") != SCHEMA_VERSION or not isinstance(m.get("generations"), list):
        raise ValueError("Unsupported checkpoint manifest")
    return m


def _verify_entry(root: Path, entry: dict[str, Any]) -> Path:
    path = root / entry["file"]
    sidecar = root / f"{entry['file']}.sha256"
    expected = entry["sha256"]
    if not path.is_file() or not sidecar.is_file():
        raise ValueError(f"Checkpoint generation is incomplete: {entry.get('file')}")
    if sidecar.read_text(encoding="ascii").strip() != expected or _sha256(path) != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {entry.get('file')}")
    return path


def write_generation(
    root: str | Path,
    state: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    """Write one immutable generation and atomically advance the latest-two manifest."""
    missing = REQUIRED_STATE - state.keys()
    if missing:
        raise ValueError(f"Checkpoint is incomplete: {sorted(missing)}")
    if state["identity"] != identity:
        raise ValueError("Checkpoint identity does not match the requested identity")
    step = int(state["step"])
    tokens = int(state["total_tokens"])
    if step < 0 or tokens < 0:
        raise ValueError("Negative checkpoint progress")

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    old = _read_manifest(root)
    if old["identity"] not in (None, identity):
        raise ValueError("Checkpoint identity changed within a generation chain")
    previous = old["generations"]
    parent = previous[0]["sha256"] if previous else None
    if state["parent_checkpoint"] != parent:
        raise ValueError("Checkpoint parent does not match the current latest generation")

    fd, raw = tempfile.mkstemp(prefix=".generation.", suffix=".tmp", dir=root)
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        sha = _sha256(tmp)
        name = f"checkpoint-step-{step:012d}-{sha[:12]}.pt"
        final = root / name
        if final.exists():
            raise FileExistsError(f"Immutable checkpoint already exists: {name}")
        os.replace(tmp, final)
        sidecar = root / f"{name}.sha256"
        side_tmp = root / f".{name}.sha256.tmp"
        side_tmp.write_text(sha + "\n", encoding="ascii")
        with side_tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(side_tmp, sidecar)
        _fsync_dir(root)
        entry = {
            "file": name,
            "sha256": sha,
            "step": step,
            "total_tokens": tokens,
            "bytes": final.stat().st_size,
            "parent_sha256": parent,
            "identity_sha256": hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
        _verify_entry(root, entry)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "identity": identity,
            "latest_verified_sha256": sha,
            "generations": [entry, *previous[:1]],
        }
        _atomic_json(root / "manifest.json", manifest)
        return entry
    finally:
        tmp.unlink(missing_ok=True)


def load_latest(root: str | Path, map_location: str = "cpu") -> tuple[dict[str, Any], dict[str, Any]]:
    """Load latest verified generation, falling back to the previous intact one."""
    root = Path(root)
    manifest = _read_manifest(root)
    failures = []
    for entry in manifest["generations"][:2]:
        try:
            path = _verify_entry(root, entry)
            # These artifacts are privately produced by this training job; Python
            # objects in RNG and streaming state require weights_only=False.
            state = torch.load(path, map_location=map_location, weights_only=False)
            if state.get("identity") != manifest.get("identity"):
                raise ValueError("Checkpoint identity/manifest mismatch")
            if REQUIRED_STATE-state.keys() or state["step"]!=entry["step"] or state["total_tokens"]!=entry["total_tokens"] or state["parent_checkpoint"]!=entry["parent_sha256"]:
                raise ValueError("Checkpoint payload/manifest progress mismatch")
            return state, entry
        except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            failures.append(f"{entry.get('file')}: {exc}")
    raise RuntimeError("No valid checkpoint generation: " + "; ".join(failures))


def repair_local_manifest(root, recovered_entry):
    """Branch from the verified older generation; never change remote evidence."""
    root=Path(root)
    manifest=_read_manifest(root)
    entries=manifest["generations"]
    if recovered_entry not in entries:raise ValueError("Recovery entry absent from manifest")
    _verify_entry(root,recovered_entry)
    if entries[0]==recovered_entry:return manifest
    # A deterministic replay may produce exactly the same filename as the bad
    # generation. Move abandoned files outside the live generation namespace
    # first, keeping the verified older checkpoint accessible even on a crash.
    quarantine=root/"quarantine"
    quarantine.mkdir(exist_ok=True)
    for item in entries:
        if item==recovered_entry:continue
        for name in (item["file"],item["file"]+".sha256"):
            source=root/name
            if source.exists() or source.is_symlink():
                target=quarantine/name
                if target.exists() or target.is_symlink():target=quarantine/(name+"."+next(tempfile._get_candidate_names()))
                os.replace(source,target)
    _fsync_dir(quarantine)
    repaired={**manifest,"generations":[recovered_entry],"latest_verified_sha256":recovered_entry["sha256"]}
    _atomic_json(root/"manifest.json",repaired)
    return repaired


def make_publication_snapshot(
    root: str | Path,
    destination_parent: str | Path,
) -> Path:
    """Copy the newest two verified generations into an immutable upload directory."""
    root = Path(root)
    destination_parent = Path(destination_parent)
    manifest = _read_manifest(root)
    entries = manifest["generations"][:2]
    if len(entries) < 2:
        raise ValueError("At least two complete generations are required before publication")
    destination_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="pixel2-publish-", dir=destination_parent))
    try:
        for entry in entries:
            source = _verify_entry(root, entry)
            for src in (source, root / f"{entry['file']}.sha256"):
                target = staging / src.name
                # Immutable files can be linked safely; cross-device fallback preserves bytes.
                try: os.link(src,target)
                except OSError: shutil.copyfile(src,target)
                with target.open("rb") as f:
                    os.fsync(f.fileno())
        _atomic_json(staging / "manifest.json", {
            "schema_version": SCHEMA_VERSION,
            "identity": manifest["identity"],
            "latest_verified_sha256": manifest["latest_verified_sha256"],
            "generations": entries,
        })
        copied = _read_manifest(staging)
        for entry in copied["generations"]:
            _verify_entry(staging, entry)
        _fsync_dir(staging)
        return staging
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def prune_local_generations(root: str | Path, keep: int = 2) -> list[str]:
    """Prune only after external publication and independent retrieval have passed."""
    if keep < 2:
        raise ValueError("At least two local generations must be retained")
    root = Path(root)
    manifest = _read_manifest(root)
    retained = {entry["file"] for entry in manifest["generations"][:keep]}
    deleted = []
    for path in root.glob("checkpoint-step-*.pt"):
        if path.name not in retained:
            path.unlink()
            path.with_name(path.name + ".sha256").unlink(missing_ok=True)
            deleted.append(path.name)
    _fsync_dir(root)
    return deleted
