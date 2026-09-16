"""Run directories, metadata, checkpointing and metric logging.

No model or training logic lives here: this module only knows how to lay out a
run directory, describe the environment, and persist/restore state atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

MANIFEST_NAME = "manifest.json"
CONFIG_NAME = "config.json"
METRICS_NAME = "metrics.jsonl"
LAST_CKPT = "last.pt"
BEST_CKPT = "best.pt"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_count"] = torch.cuda.device_count()
    return info


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def create_run_dir(base: str | Path, run_name: str, resume: bool = False) -> Path:
    """Create (or reuse) ``<base>/<run_name>/``.

    Refuses to silently overwrite a finished run: an existing ``manifest.json``
    means the directory belongs to an earlier execution.
    """
    run_dir = Path(base) / run_name
    manifest = run_dir / MANIFEST_NAME
    if manifest.is_file() and not resume:
        raise FileExistsError(
            f"run directory already exists: {run_dir}. "
            "Pass resume=True (or --resume) to continue it, or choose a new run_id."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy and torch RNG state for exact resumption."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def to_cpu_byte_tensor(value: Any) -> torch.Tensor:
    """Coerce an RNG state into the CPU ByteTensor ``set_rng_state`` requires.

    Checkpoints are often loaded with ``map_location=<device>``, which drags the
    RNG blob onto CUDA. ``torch.set_rng_state`` rejects that, so normalise here
    rather than relying on every caller to load correctly.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.uint8).clone()
    return torch.tensor(bytearray(value), dtype=torch.uint8)


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(to_cpu_byte_tensor(state["torch"]))
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([to_cpu_byte_tensor(s) for s in state["cuda"]])


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write a checkpoint (write-then-rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def describe_checkpoint(payload: dict[str, Any]) -> dict[str, Any]:
    """Small, loggable summary of a checkpoint payload."""
    return {
        "step": payload.get("step"),
        "tokens_seen": payload.get("tokens_seen"),
        "best_val_loss": payload.get("best_val_loss"),
        "experiment_id": payload.get("experiment_id"),
        "run_name": payload.get("run_name"),
    }


def total_gpu_hours(records: Iterable[dict[str, Any]]) -> float:
    """Sum GPU-hours across records (sum over devices, not wall-clock only)."""
    return float(sum(float(r.get("gpu_hours", 0.0) or 0.0) for r in records))


def autocast_context(device: str, dtype_name: str, enabled: bool):
    """Mixed-precision context matching the configured dtype."""
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    return torch.autocast(device_type=device_type, dtype=dtype, enabled=enabled)


def make_grad_scaler(dtype_name: str, amp_enabled: bool):
    """GradScaler is only needed for fp16.

    bf16 shares fp32's exponent range, so it needs no loss scaling and is the
    safer default on Ada (sm_89) hardware.
    """
    if not amp_enabled or dtype_name != "fp16":
        return None
    return torch.amp.GradScaler("cuda", enabled=True)
