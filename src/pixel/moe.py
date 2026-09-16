"""Sparse Mixture-of-Experts: top-k router, fine-grained experts, shared expert.

Grounded in DeepSeekMoE (arXiv:2401.06066), which introduces fine-grained expert
segmentation and isolated shared experts. That work starts at 2B parameters, so
nothing here is evidence that MoE helps at 10M — it is the hypothesis the
PX-001 ablation exists to test.

This module is a sibling of ``model``, not a dependency of it: ``model`` imports
``moe``, never the reverse.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class Router(nn.Module):
    """Top-k expert selection with a loss-free balancing bias.

    The bias is added only to the *selection* scores, never to the returned
    mixture weights, so it steers load without distorting the gradient the
    experts receive. See PRD §21.
    """

    def __init__(self, d_model: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k ({top_k}) must be in [1, n_experts ({n_experts})]")
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        # Not a parameter: updated by a control rule, not by gradients.
        self.register_buffer("bias", torch.zeros(n_experts), persistent=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(expert_indices [N, k], mixture_weights [N, k])``."""
        scores = self.gate(x)
        probabilities = F.softmax(scores, dim=-1)
        _, indices = torch.topk(scores + self.bias, self.top_k, dim=-1)
        weights = torch.gather(probabilities, 1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return indices, weights

    @torch.no_grad()
    def update_balance_bias(self, load: torch.Tensor, gamma: float) -> None:
        """Nudge the bias against measured load imbalance (DeepSeek-V3 style).

        Under-loaded experts gain bias, over-loaded ones lose it. Sign-based, so
        the step size does not depend on the scale of the counts.
        """
        total = load.sum()
        if float(total) <= 0 or gamma == 0:
            return
        actual = load / total
        target = 1.0 / self.n_experts
        self.bias.add_(gamma * torch.sign(target - actual))


class Experts(nn.Module):
    """Fine-grained experts, each a bias-free 2-projection MLP.

    Dispatch sorts tokens by expert and runs one dense matmul per expert. A
    per-token gather (``weight[expert_index]``) would materialise an
    ``[N, d, h]`` tensor per slot, which at 16k tokens is gigabytes.
    """

    def __init__(self, d_model: int, n_experts: int, hidden: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.w1 = nn.Parameter(torch.empty(n_experts, d_model, hidden))
        self.w2 = nn.Parameter(torch.empty(n_experts, hidden, d_model))
        nn.init.normal_(self.w1, mean=0.0, std=0.02)
        nn.init.normal_(self.w2, mean=0.0, std=0.02)

    def forward(
        self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens, top_k = indices.shape
        flat_expert = indices.reshape(-1)
        flat_weight = weights.reshape(-1)
        token_of = torch.arange(n_tokens, device=x.device).repeat_interleave(top_k)

        order = torch.argsort(flat_expert, stable=True)
        sorted_expert = flat_expert[order]
        sorted_token = token_of[order]
        sorted_weight = flat_weight[order]
        counts = torch.bincount(sorted_expert, minlength=self.n_experts)

        out = torch.zeros_like(x)
        start = 0
        # One host sync instead of one per expert.
        for expert, count in enumerate(counts.tolist()):
            if count == 0:
                continue
            rows = sorted_token[start : start + count]
            gate = sorted_weight[start : start + count].unsqueeze(-1)
            hidden = F.gelu(x.index_select(0, rows) @ self.w1[expert])
            out = out.index_add(0, rows, (hidden @ self.w2[expert]) * gate)
            start += count
        return out, counts


class SharedExpert(nn.Module):
    """Always-on dense expert that captures common structure (DeepSeekMoE).

    Deliberately its own small class rather than reusing ``model.FeedForward``,
    which would make this module and ``model`` import each other.
    """

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MoEFFN(nn.Module):
    """Drop-in replacement for the dense FFN in a transformer block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = Router(cfg.d_model, cfg.n_experts, cfg.top_k)
        self.experts = Experts(cfg.d_model, cfg.n_experts, cfg.expert_hidden)
        self.shared = SharedExpert(cfg.d_model, cfg.shared_hidden) if cfg.shared_expert else None
        # Running expert load since the last reset, for collapse detection.
        self.register_buffer("expert_load", torch.zeros(cfg.n_experts), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        indices, weights = self.router(flat)
        routed, counts = self.experts(flat, indices, weights)
        if self.shared is not None:
            routed = routed + self.shared(flat)
        if self.training:
            # Accumulate for the load-balancing bias and collapse detection.
            # Training only: eval batches would otherwise pollute the window
            # the balancing rule reacts to.
            self.expert_load += counts.detach().to(self.expert_load.dtype)
        return routed.reshape(shape)

    @torch.no_grad()
    def reset_load(self) -> None:
        self.expert_load.zero_()

    @torch.no_grad()
    def update_balance_bias(self, gamma: float) -> None:
        self.router.update_balance_bias(self.expert_load, gamma)


def build_ffn(cfg: ModelConfig) -> nn.Module:
    """Construction-time choice between the dense and sparse FFN.

    An ``if`` here is clearer than a registry for exactly two implementations.
    """
    if cfg.ffn_type == "moe":
        return MoEFFN(cfg)
    from .model import FeedForward  # local import avoids a module-level cycle

    return FeedForward(cfg)


def moe_modules(model: nn.Module) -> list[MoEFFN]:
    return [m for m in model.modules() if isinstance(m, MoEFFN)]
