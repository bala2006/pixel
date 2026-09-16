"""Validation loss, throughput benchmarking and qualitative sample generation.

Deterministic by construction: evaluation builds its own sampler from a fixed
seed, so every checkpoint is scored on the *same* validation windows and the
training sampler's RNG is never disturbed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from . import runtime
from .config import IGNORE_INDEX, load_config, resolve_device
from .data import ByteBPETokenizer, TokenShard, load_shard, make_sampler
from .generate import generate
from .model import PixelLM, build_model

EVAL_SEED_OFFSET = 1000


@torch.no_grad()
def evaluate_loss(
    model: PixelLM,
    shard: TokenShard,
    *,
    block_size: int,
    batch_size: int,
    n_batches: int,
    seed: int,
    device: str,
    pad_id: int = 0,
    pack: bool = False,
) -> float:
    """Mean cross-entropy over a fixed set of validation windows."""
    was_training = model.training
    model.to(device)
    model.eval()
    sampler = make_sampler(shard, block_size, seed + EVAL_SEED_OFFSET, pack=pack)
    losses: list[float] = []
    try:
        for _ in range(n_batches):
            batch = sampler.next_batch(batch_size, pad_id)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            if bool((labels != IGNORE_INDEX).sum() == 0):  # pragma: no cover - defensive
                continue
            _, loss = model(input_ids, labels)
            losses.append(float(loss.detach()))
    finally:
        model.train(was_training)
    if not losses:
        raise RuntimeError("no usable validation batches; is the valid shard empty?")
    return sum(losses) / len(losses)


def _run_step(
    model: PixelLM,
    batch: dict[str, torch.Tensor],
    device: str,
    optimizer: torch.optim.Optimizer | None,
    amp: bool,
    amp_dtype: str,
    scaler: torch.amp.GradScaler | None,
) -> float:
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    autocast = runtime.autocast_context(device, amp_dtype, amp)
    with autocast:
        _, loss = model(input_ids, labels)
    if optimizer is None:
        return float(loss.detach())
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def benchmark(
    model: PixelLM,
    shard: TokenShard,
    *,
    block_size: int,
    batch_size: int,
    steps: int,
    seed: int,
    device: str,
    pad_id: int = 0,
    warmup: int = 2,
    train_step: bool = True,
    amp_dtype: str = "bf16",
    pack: bool = False,
) -> dict[str, Any]:
    """Measure throughput and peak memory. Useful tokens exclude padding."""
    was_training = model.training
    model.to(device)
    model.train(train_step)
    sampler = make_sampler(shard, block_size, seed, pack=pack)
    optimizer = None
    if train_step:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-3)

    amp = device.startswith("cuda")
    scaler = runtime.make_grad_scaler(amp_dtype, amp and train_step)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    try:
        for _ in range(max(0, warmup)):
            _run_step(
                model,
                sampler.next_batch(batch_size, pad_id),
                device,
                optimizer,
                amp,
                amp_dtype,
                scaler,
            )

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        useful_tokens = 0
        for _ in range(steps):
            batch = sampler.next_batch(batch_size, pad_id)
            useful_tokens += int((batch["labels"] != IGNORE_INDEX).sum())
            _run_step(model, batch, device, optimizer, amp, amp_dtype, scaler)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    finally:
        model.train(was_training)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device.startswith("cuda") else 0.0
    )
    return {
        "device": device,
        "seconds": elapsed,
        "steps": steps,
        "useful_tokens": useful_tokens,
        "tokens_per_sec": useful_tokens / elapsed if elapsed > 0 else 0.0,
        "steps_per_sec": steps / elapsed if elapsed > 0 else 0.0,
        "peak_vram_mb": peak_vram_mb,
    }


@torch.no_grad()
def generate_samples(
    model: PixelLM,
    tokenizer: ByteBPETokenizer,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 32,
    temperature: float | None = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    device: str = "cpu",
) -> list[dict[str, str]]:
    """Decode a few prompts for a qualitative look at a checkpoint.

    Prompts are generated one at a time. Batching unequal-length prompts would
    require right-padding, and generation reads the *last* position's logits —
    which for a shorter prompt is a pad token, so the model would continue from
    ``<pad>`` and emit garbage. Batched generation needs an attention mask and
    per-sequence positions, which this model does not implement yet.
    """
    results = []
    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long)
        output = generate(
            model,
            ids.to(device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=eos_id,
        )
        results.append(
            {
                "prompt": prompt,
                "completion": tokenizer.decode(output[0].tolist()),
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate or benchmark a Pixel checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="defaults to best.pt")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--mode", choices=("eval", "benchmark", "sample", "all"), default="eval")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--prompt", action="append", default=None, help="repeatable; used by --mode sample"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config, train={"device": args.device} if args.device else {})
    device = resolve_device(cfg.train.device)
    checkpoint = args.checkpoint or Path(cfg.train.out_dir) / cfg.run_name / "best.pt"

    model = build_model(cfg.model)
    payload = runtime.load_checkpoint(checkpoint, map_location=device)
    model.load_state_dict(payload["model"])
    model.to(device)

    report: dict[str, Any] = {
        "checkpoint": str(checkpoint),
        "step": payload.get("step"),
        "tokens_seen": payload.get("tokens_seen"),
        "parameters": payload.get("n_params"),
        "device": device,
    }

    if args.mode in ("eval", "all"):
        shard = load_shard(cfg.data.data_dir, args.split)
        report["loss"] = evaluate_loss(
            model,
            shard,
            block_size=cfg.model.max_seq_len,
            batch_size=cfg.data.batch_size,
            n_batches=cfg.train.eval_batches,
            seed=cfg.data.seed,
            device=device,
            pad_id=cfg.data.pad_id,
            pack=cfg.data.pack,
        )

    if args.mode in ("benchmark", "all"):
        shard = load_shard(cfg.data.data_dir, "train")
        report["benchmark"] = benchmark(
            model,
            shard,
            block_size=cfg.model.max_seq_len,
            batch_size=cfg.data.batch_size,
            steps=10,
            seed=cfg.data.seed,
            device=device,
            pad_id=cfg.data.pad_id,
            amp_dtype=cfg.train.amp_dtype,
            pack=cfg.data.pack,
        )

    if args.mode in ("sample", "all"):
        tokenizer = ByteBPETokenizer.load(Path(cfg.data.data_dir) / "tokenizer.json")
        prompts = args.prompt or ["The cat", "Question: What is 3 + 4?"]
        report["samples"] = generate_samples(
            model,
            tokenizer,
            prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            device=device,
        )

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
