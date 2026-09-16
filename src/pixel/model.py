"""Pixel model: a pre-norm decoder with GQA, RoPE and tied embeddings.

Pure tensor computation. This module never touches the filesystem, the
tokenizer, or the training loop, so it can be constructed and inspected on CPU
before any GPU memory is allocated.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IGNORE_INDEX, ModelConfig
from .moe import build_ffn


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias)."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.to(torch.float32)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(dtype) * self.weight


def build_rope_cache(
    head_dim: int, max_seq_len: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape ``[max_seq_len, head_dim // 2]``."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0
) -> torch.Tensor:
    """Rotate ``x`` of shape ``[B, H, T, head_dim]`` by absolute positions."""
    dtype = x.dtype
    t = x.shape[-2]
    if offset + t > cos.shape[0]:
        raise ValueError(
            f"RoPE cache too short: need positions {offset}..{offset + t}, "
            f"have {cos.shape[0]}"
        )
    c = cos[offset : offset + t].to(torch.float32).unsqueeze(0).unsqueeze(0)
    s = sin[offset : offset + t].to(torch.float32).unsqueeze(0).unsqueeze(0)
    xf = x.to(torch.float32)
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    rotated = torch.stack((x_even * c - x_odd * s, x_even * s + x_odd * c), dim=-1)
    return rotated.flatten(-2).to(dtype)


class Attention(nn.Module):
    """Grouped-query causal attention.

    ``n_kv_heads == n_heads`` gives multi-head attention; ``n_kv_heads == 1``
    gives multi-query attention. The same class therefore covers both sides of
    the GQA comparison, so it is never counted as two separate ablations.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        d = cfg.d_model
        self.q_proj = nn.Linear(d, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(d, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(d, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        if cache is not None and t != 1:
            raise ValueError(
                "cached attention supports single-token decode only; "
                "run a full uncached prefill first"
            )
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        offset = 0 if cache is None else cache[0].shape[-2]
        q = apply_rope(q, cos, sin, offset)
        k = apply_rope(k, cos, sin, offset)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=-2)
            v = torch.cat([cache[1], v], dim=-2)
        new_cache = (k, v)

        # Expand the shared KV heads explicitly rather than passing
        # enable_gqa=True. Measured on the RTX 4050 / torch 2.9.1+cu128
        # (2026-09-16, batch 32, seq 512):
        #   repeat_interleave  100,869 tok/s   3,345 MB peak
        #   enable_gqa=True     44,634 tok/s   5,023 MB peak
        # This build's SDPA backends do not accept the GQA flag, so it falls back
        # to the math kernel and materialises the full score matrix. Do not
        # "optimise" this back to enable_gqa without re-measuring.
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # Causal masking is only needed when query and key lengths match; during
        # single-token decode the new token is already last in the key axis.
        is_causal = t == k.shape[-2]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out), new_cache


class FeedForward(nn.Module):
    """Bias-free two-projection FFN. Width is a config knob, not a constant."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm transformer block: attention then FFN, both residual.

    The feed-forward half is dense or sparse depending on ``cfg.ffn_type``.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = build_ffn(cfg)

    def forward(self, x, cos, sin, cache=None):
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class PixelLM(nn.Module):
    """The dense control model: embeddings, blocks, final norm, tied LM head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)

        cos, sin = build_rope_cache(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual-branch output projections by depth (GPT-2 style). The
        # MoE expert output projections sit on the same residual path, so they
        # get the same treatment.
        residual_scale = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_scale)
            elif name.endswith("experts.w2"):
                nn.init.normal_(param, mean=0.0, std=residual_scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # -- trunk -------------------------------------------------------------

    def _trunk(self, x: torch.Tensor, cache: Sequence[Any] | None):
        out_caches = None if cache is None else []
        for index, block in enumerate(self.blocks):
            layer_cache = None if cache is None else cache[index]
            x, new_cache = block(x, self.rope_cos, self.rope_sin, layer_cache)
            if out_caches is not None:
                out_caches.append(new_cache)
        return self.norm_f(x), out_caches

    def _check_length(self, t: int) -> None:
        if t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

    # -- public paths ------------------------------------------------------

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Training path: returns ``(logits, loss)`` with no cache."""
        _, t = input_ids.shape
        self._check_length(t)
        x = self.tok_emb(input_ids)
        x, _ = self._trunk(x, None)
        logits = F.linear(x, self.tok_emb.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return logits, loss

    @torch.no_grad()
    def forward_with_cache(
        self, input_ids: torch.Tensor, cache: Sequence[Any] | None = None
    ) -> tuple[torch.Tensor, list[Any]]:
        """Inference path: returns ``(logits, new_caches)``.

        Pass ``cache=None`` to prefill a full prompt uncached, then feed single
        tokens with the returned caches.
        """
        _, t = input_ids.shape
        self._check_length(t)
        if cache is None:
            cache = [None] * self.cfg.n_layers
        x = self.tok_emb(input_ids)
        x, new_caches = self._trunk(x, cache)
        logits = F.linear(x, self.tok_emb.weight)
        return logits, new_caches

    # -- introspection -----------------------------------------------------

    def num_parameters(self) -> int:
        return count_parameters(self)

    def parameter_breakdown(self) -> dict[str, int]:
        return parameter_breakdown(self)


def build_model(cfg: ModelConfig) -> PixelLM:
    """Construct a model on CPU. Count parameters before moving to a device."""
    return PixelLM(cfg)


def count_parameters(model: nn.Module) -> int:
    """Count *unique* parameters.

    Tied weights (the embedding used as the LM head) are counted exactly once,
    which is what the 10M budget refers to.
    """
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total


def count_active_parameters(model: nn.Module) -> int:
    """Parameters touched by a single token's forward pass (PRD §57).

    For a dense model this equals the unique parameter count. For MoE it
    excludes the experts that are not selected, so it is the count that actually
    predicts FLOPs. Tied weights still count once.
    """
    cfg = getattr(model, "cfg", None)
    top_k = getattr(cfg, "top_k", None)
    total = 0
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        is_expert_stack = name.endswith("experts.w1") or name.endswith("experts.w2")
        if is_expert_stack and top_k is not None and param.dim() == 3:
            total += param.numel() // param.shape[0] * top_k
        else:
            total += param.numel()
    return total


def parameter_breakdown(model: nn.Module) -> dict[str, int]:
    """Unique parameters bucketed by role, for the PRD's per-experiment report."""
    buckets: dict[str, int] = {}
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if "tok_emb" in name:
            key = "embedding"
        elif ".attn." in name:
            key = "attention"
        elif ".ffn.experts." in name:
            key = "experts"
        elif ".ffn.shared." in name:
            key = "shared_expert"
        elif ".ffn.router." in name:
            key = "router"
        elif ".ffn." in name:
            key = "ffn"
        elif "norm" in name:
            key = "norm"
        else:
            key = "other"
        buckets[key] = buckets.get(key, 0) + param.numel()
    return dict(sorted(buckets.items()))


def model_summary(cfg: ModelConfig) -> dict[str, Any]:
    """Parameter report without building on a device; used by logging and tests."""
    model = build_model(cfg)
    breakdown = parameter_breakdown(model)
    return {
        "total": count_parameters(model),
        "active": count_active_parameters(model),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "breakdown": breakdown,
        "budget": cfg.param_budget,
        "tolerance": cfg.param_tolerance,
    }
