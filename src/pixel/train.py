"""One training loop: AdamW, gradient accumulation, clipping, cosine schedule.

Kept as a single readable function on purpose. Distributed training is added
here later, after single-device correctness, rather than abstracted up front.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch

from . import runtime
from .config import IGNORE_INDEX, Config, check_param_budget, load_config, resolve_device
from .data import TokenShard, load_manifest, load_shard, make_sampler
from .evaluate import evaluate_loss
from .moe import moe_modules
from .model import build_model, count_active_parameters, count_parameters, parameter_breakdown


def lr_factor(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    """Linear warmup then cosine decay to ``min_lr_ratio`` of the peak LR."""
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(model: torch.nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """AdamW over every trainable parameter. Weight decay is applied to matrices
    only: normalisation scales and biases are excluded, as is standard practice.
    """
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
        betas=(cfg.train.beta1, cfg.train.beta2),
    )


def _expert_load_stats(moe_blocks: list) -> dict[str, float]:
    """Summarise routing load across blocks (PRD §42, §60).

    ``expert_load_entropy`` is normalised: 1.0 is perfectly even routing, 0.0
    means every token went to one expert — i.e. collapse.
    """
    loads = torch.stack([block.expert_load for block in moe_blocks])
    total = loads.sum()
    if float(total) <= 0:
        return {}
    fraction = loads.sum(dim=0) / total
    count = fraction.numel()
    entropy = (
        -(fraction * (fraction + 1e-9).log()).sum() / math.log(count) if count > 1 else 1.0
    )
    return {
        "expert_load_max_frac": float(fraction.max()),
        "expert_load_min_frac": float(fraction.min()),
        "expert_load_entropy": float(entropy),
    }


def _checkpoint_payload(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    sampler: Any,
    cfg: Config,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    n_params: int,
) -> dict[str, Any]:
    """Everything needed to resume: weights, optimizer, RNG, data position."""
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "sampler": sampler.state_dict(),
        "rng": runtime.capture_rng_state(),
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "experiment_id": cfg.experiment_id,
        "run_name": cfg.run_name,
        "n_params": n_params,
        "config": cfg.to_dict(),
    }


def train(
    cfg: Config,
    *,
    resume: bool = False,
    run_dir: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Train a model and return the run directory."""
    cfg.validate()
    device = resolve_device(cfg.train.device)
    torch.manual_seed(cfg.train.seed)

    model = build_model(cfg.model)  # constructed on CPU, counted before any GPU use
    n_params = count_parameters(model)
    n_active = count_active_parameters(model)
    check_param_budget(n_params, cfg.model)
    breakdown = parameter_breakdown(model)
    moe_blocks = moe_modules(model)
    model.to(device)

    manifest = load_manifest(cfg.data.data_dir)
    tokenizer_vocab = int(manifest["tokenizer"]["vocab_size"])
    if tokenizer_vocab > cfg.model.vocab_size:
        raise ValueError(
            f"tokenizer vocab ({tokenizer_vocab}) exceeds model vocab_size "
            f"({cfg.model.vocab_size}); raise vocab_size in the config"
        )

    train_shard: TokenShard = load_shard(cfg.data.data_dir, "train")
    valid_shard: TokenShard = load_shard(cfg.data.data_dir, "valid")

    optimizer = build_optimizer(model, cfg)
    amp = bool(cfg.train.amp) and device.startswith("cuda")
    scaler = runtime.make_grad_scaler(cfg.train.amp_dtype, amp)
    sampler = make_sampler(
        train_shard, cfg.model.max_seq_len, cfg.data.seed, pack=cfg.data.pack
    )

    if run_dir is None:
        run_dir = runtime.create_run_dir(cfg.train.out_dir, cfg.run_name, resume=resume)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / runtime.LAST_CKPT

    step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    if resume and last_path.is_file():
        # Load to CPU, not to `device`: optimizer.load_state_dict casts state
        # onto each parameter's device itself, and the RNG blob must stay on CPU
        # for torch.set_rng_state.
        payload = runtime.load_checkpoint(last_path, map_location="cpu")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        sampler.load_state_dict(payload.get("sampler") or {})
        runtime.restore_rng_state(payload.get("rng"))
        step = int(payload["step"])
        tokens_seen = int(payload["tokens_seen"])
        best_val_loss = float(payload.get("best_val_loss", float("inf")))
        log(f"resumed {run_dir.name} from step {step}")

    runtime.write_json(run_dir / runtime.CONFIG_NAME, cfg.to_dict())
    manifest_path = run_dir / runtime.MANIFEST_NAME
    if not manifest_path.is_file():
        runtime.write_json(
            manifest_path,
            {
                "experiment_id": cfg.experiment_id,
                "run_name": cfg.run_name,
                "parameters": {"total": n_params, "breakdown": breakdown},
                "dataset": {
                    "dir": str(cfg.data.data_dir),
                    "manifest": manifest,
                },
                "environment": runtime.environment_info(),
            },
        )

    log(
        f"model: {n_params:,} unique parameters ({n_active:,} active/token) "
        f"{breakdown} | budget {cfg.model.param_budget:,} | device {device}"
    )

    metrics_path = run_dir / runtime.METRICS_NAME
    accum = cfg.train.grad_accum
    total_steps = cfg.train.steps
    device_count = torch.cuda.device_count() if device.startswith("cuda") else 0
    # tokens_seen is cumulative across resumes, but elapsed_s is only this
    # process. Rate must be computed from the delta or a resumed run reports a
    # wildly inflated tokens/sec.
    tokens_at_start = tokens_seen

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    started = time.perf_counter()

    while step < total_steps:
        batch = sampler.next_batch(cfg.data.batch_size, cfg.data.pad_id)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        autocast = runtime.autocast_context(device, cfg.train.amp_dtype, amp)
        with autocast:
            _, loss = model(input_ids, labels)
        (loss / accum).backward()

        micro += 1
        if micro % accum != 0:
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        lr = cfg.train.lr * lr_factor(
            step, cfg.train.warmup_steps, total_steps, cfg.train.min_lr_ratio
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        tokens_seen += int((labels != IGNORE_INDEX).sum())

        # Loss-free load balancing: steer the router with a bias rather than an
        # auxiliary loss term, so it does not distort the task gradient.
        if moe_blocks and cfg.model.router_bias_gamma > 0:
            for block in moe_blocks:
                block.update_balance_bias(cfg.model.router_bias_gamma)

        if step % cfg.train.log_interval == 0 or step == total_steps:
            elapsed = time.perf_counter() - started
            session_tokens = tokens_seen - tokens_at_start
            record: dict[str, Any] = {
                "step": step,
                "tokens_seen": tokens_seen,
                "session_tokens": session_tokens,
                "loss": float(loss.detach()),
                "lr": lr,
                "grad_norm": float(grad_norm),
                "elapsed_s": elapsed,
                "tokens_per_sec": session_tokens / elapsed if elapsed > 0 else 0.0,
                "gpu_hours": elapsed * device_count / 3600.0,
            }
            if moe_blocks:
                record.update(_expert_load_stats(moe_blocks))
                for block in moe_blocks:
                    block.reset_load()
            runtime.append_jsonl(metrics_path, record)
            log(
                f"step {step}/{total_steps} loss {float(loss.detach()):.4f} "
                f"lr {lr:.2e} |grad| {float(grad_norm):.3f}"
            )

        if step % cfg.train.eval_interval == 0 or step == total_steps:
            val_loss = evaluate_loss(
                model,
                valid_shard,
                block_size=cfg.model.max_seq_len,
                batch_size=cfg.data.batch_size,
                n_batches=cfg.train.eval_batches,
                seed=cfg.data.seed,
                device=device,
                pad_id=cfg.data.pad_id,
                pack=cfg.data.pack,
            )
            runtime.append_jsonl(metrics_path, {"step": step, "val_loss": val_loss})
            log(f"step {step} val_loss {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                runtime.save_checkpoint(
                    run_dir / runtime.BEST_CKPT,
                    _checkpoint_payload(
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        sampler=sampler,
                        cfg=cfg,
                        step=step,
                        tokens_seen=tokens_seen,
                        best_val_loss=best_val_loss,
                        n_params=n_params,
                    ),
                )

        if step % cfg.train.checkpoint_interval == 0 or step == total_steps:
            runtime.save_checkpoint(
                last_path,
                _checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    sampler=sampler,
                    cfg=cfg,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    n_params=n_params,
                ),
            )

    log(f"done: {run_dir} (step {step}, {tokens_seen:,} tokens, best val {best_val_loss:.4f})")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Pixel.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.steps is not None:
        overrides["steps"] = args.steps
    if args.device is not None:
        overrides["device"] = args.device
    cfg = load_config(args.config, train=overrides)
    train(cfg, resume=args.resume, run_dir=args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
