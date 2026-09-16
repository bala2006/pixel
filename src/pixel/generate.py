"""Autoregressive decoding and sampling. Model-only; no training imports."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .model import PixelLM


def apply_repetition_penalty(
    logits: torch.Tensor, previous_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    """Divide positive logits and multiply negative ones for seen tokens."""
    if penalty == 1.0:
        return logits
    adjusted = logits.clone()
    for row in range(logits.size(0)):
        seen = torch.unique(previous_ids[row])
        values = adjusted[row, seen]
        adjusted[row, seen] = torch.where(values > 0, values / penalty, values * penalty)
    return adjusted


def _filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    k = min(int(top_k), logits.size(-1))
    threshold = torch.topk(logits, k, dim=-1).values[:, [-1]]
    return logits.masked_fill(logits < threshold, float("-inf"))


def _filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_index = torch.sort(logits, dim=-1, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cumulative = probs.cumsum(dim=-1)
    # Keep the smallest set whose cumulative probability first exceeds top_p.
    drop = (cumulative - probs) > top_p
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
    return sorted_logits.scatter(1, sorted_index, sorted_logits)


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float | None = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    previous_ids: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Turn ``[B, vocab]`` logits into ``[B, 1]`` next-token ids."""
    if previous_ids is not None and repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, previous_ids, repetition_penalty)

    if temperature is None or temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / float(temperature)
    if top_k is not None and top_k > 0:
        logits = _filter_top_k(logits, top_k)
    if top_p is not None and 0.0 < top_p < 1.0:
        logits = _filter_top_p(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    if not torch.isfinite(probs).all():  # pragma: no cover - defensive
        return logits.argmax(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: PixelLM,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    temperature: float | None = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    eos_id: int | None = None,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Continue ``input_ids`` with ``max_new_tokens`` sampled tokens.

    With ``use_cache`` the prompt is prefilled uncached and subsequent steps feed
    a single token against the returned per-layer key/value caches. Cached and
    uncached paths must agree; ``tests/test_model.py`` asserts that.
    """
    if input_ids.dim() != 2:
        raise ValueError("input_ids must be [batch, sequence]")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    generated = input_ids.to(device)
    caches: Sequence[Any] | None = None
    next_token: torch.Tensor | None = None
    finished = torch.zeros(generated.size(0), dtype=torch.bool, device=device)

    try:
        for step in range(max_new_tokens):
            if not use_cache:
                logits, _ = model(generated)
            elif step == 0:
                logits, caches = model.forward_with_cache(generated)
            else:
                if next_token is None:  # pragma: no cover - defensive
                    raise RuntimeError("cached decode lost its previous token")
                logits, caches = model.forward_with_cache(next_token, caches)

            next_token = sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                previous_ids=generated,
                repetition_penalty=repetition_penalty,
                generator=generator,
            )
            generated = torch.cat([generated, next_token], dim=1)
            if eos_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_id)
                if bool(finished.all()):
                    break
    finally:
        model.train(was_training)
    return generated


def chat(
    model: PixelLM,
    tokenizer: Any,
    *,
    max_new_tokens: int = 80,
    temperature: float | None = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.95,
    repetition_penalty: float = 1.1,
    device: str = "cpu",
    seed: int | None = None,
) -> None:
    """Interactive loop: read a prompt, continue it, print the result.

    Pixel 1.0 is a TinyStories model trained on narrative text. It *continues*
    text rather than following instructions, so story openings work and
    questions ("what is 2+2?") do not. Type 'exit' to stop.
    """
    generator = None
    if seed is not None:
        # Must match the device the logits live on: torch.multinomial rejects a
        # generator from a different device.
        generator = torch.Generator(device=device).manual_seed(seed)

    print("Pixel 1.0 - a 10M-parameter TinyStories model.")
    print("Type a story opening and press Enter. Type 'exit' to quit.")
    while True:
        try:
            prompt = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", ":q", "q"}:
            print("bye.")
            break
        ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long)
        output = generate(
            model,
            ids.to(device),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generator=generator,
        )
        print("pixel>", tokenizer.decode(output[0].tolist()))


def main(argv: list[str] | None = None) -> int:
    """Prompt-level CLI.

    Imports the tokenizer lazily so that ``import pixel.generate`` stays free of
    the data stack; only running the command pulls it in.
    """
    import argparse
    import json
    from pathlib import Path

    from .config import load_config, resolve_device
    from .data import ByteBPETokenizer
    from .model import build_model
    from .runtime import load_checkpoint

    parser = argparse.ArgumentParser(description="Sample from a Pixel checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="defaults to best.pt")
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--chat", action="store_true", help="interactive prompt loop")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, train={"device": args.device} if args.device else {})
    device = resolve_device(cfg.train.device)
    checkpoint = args.checkpoint or Path(cfg.train.out_dir) / cfg.run_name / "best.pt"

    model = build_model(cfg.model)
    model.load_state_dict(load_checkpoint(checkpoint, map_location=device)["model"])
    model.to(device)

    tokenizer = ByteBPETokenizer.load(Path(cfg.data.data_dir) / "tokenizer.json")

    if args.chat:
        chat(
            model,
            tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=device,
            seed=args.seed,
        )
        return 0

    prompts = args.prompt or ["The cat"]
    generator = torch.Generator(device=device).manual_seed(args.seed)

    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long)
        output = generate(
            model,
            ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            generator=generator,
        )
        print(
            json.dumps(
                {"prompt": prompt, "completion": tokenizer.decode(output[0].tolist())},
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
