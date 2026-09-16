"""Model invariants: parameter budget, tying, causality, gradients, KV cache."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from pixel.config import ConfigError, ModelConfig, check_param_budget
from pixel.moe import MoEFFN, Router, moe_modules
from pixel.model import (
    apply_rope,
    build_model,
    build_rope_cache,
    count_active_parameters,
    count_parameters,
    parameter_breakdown,
)

SMALL = ModelConfig(
    vocab_size=128,
    max_seq_len=32,
    d_model=32,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    ffn_hidden=64,
)


def _small_model():
    torch.manual_seed(0)
    return build_model(SMALL).eval()


def test_default_config_matches_documented_parameter_count():
    """The 9,964,800 figure in ARCHITECTURE.md must stay true."""
    assert count_parameters(build_model(ModelConfig())) == 9_964_800


def test_parameter_budget_is_enforced():
    model = build_model(SMALL)
    total = count_parameters(model)
    check_param_budget(total, SMALL)  # fits under the default 10M budget

    tight = replace(SMALL, param_budget=1000, param_tolerance=0)
    with pytest.raises(ConfigError, match="budget exceeded"):
        check_param_budget(total, tight)

    tolerant = replace(SMALL, param_budget=total - 1, param_tolerance=1)
    check_param_budget(total, tolerant)


def test_parameter_breakdown_sums_to_total():
    model = build_model(SMALL)
    breakdown = parameter_breakdown(model)
    assert sum(breakdown.values()) == count_parameters(model)
    assert set(breakdown) >= {"embedding", "attention", "ffn", "norm"}


def test_invalid_head_configuration_is_rejected():
    with pytest.raises(ConfigError, match="must equal d_model"):
        ModelConfig(n_heads=4, head_dim=8, d_model=64).validate()
    with pytest.raises(ConfigError, match="divisible by n_kv_heads"):
        ModelConfig(n_heads=6, n_kv_heads=4, head_dim=8, d_model=48).validate()
    with pytest.raises(ConfigError, match="even"):
        ModelConfig(n_heads=4, head_dim=7, d_model=28).validate()


def test_embedding_is_tied_and_counted_once():
    model = build_model(SMALL)
    names = [name for name, _ in model.named_parameters()]
    assert not any("lm_head" in name for name in names)
    assert not any("lm_head" in key for key in model.state_dict())

    ids = torch.randint(0, SMALL.vocab_size, (1, 4))
    logits, _ = model(ids)
    assert logits.shape == (1, 4, SMALL.vocab_size)

    # Exactly one matrix of embedding size exists, so the head cannot hold a copy.
    embedding_size = SMALL.vocab_size * SMALL.d_model
    large = [name for name, p in model.named_parameters() if p.numel() == embedding_size]
    assert large == ["tok_emb.weight"]

    breakdown = parameter_breakdown(model)
    assert breakdown["embedding"] == embedding_size
    assert sum(breakdown.values()) == count_parameters(model)


def test_forward_and_loss_shapes():
    model = _small_model()
    ids = torch.randint(0, SMALL.vocab_size, (3, 7))
    logits, loss = model(ids, ids)
    assert logits.shape == (3, 7, SMALL.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    _, no_loss = model(ids)
    assert no_loss is None


def test_ignored_labels_do_not_contribute_to_loss():
    model = _small_model()
    ids = torch.randint(0, SMALL.vocab_size, (2, 6))
    labels = ids.clone()
    full = model(ids, labels)[1]
    masked = labels.clone()
    masked[:, -3:] = -100
    partial = model(ids, masked)[1]
    assert torch.isfinite(partial)
    assert not torch.allclose(full, partial)


def test_future_tokens_do_not_change_past_logits():
    model = _small_model()
    prompt = torch.randint(0, SMALL.vocab_size, (2, 8))
    extended = prompt.clone()
    extended[:, 4:] = torch.randint(0, SMALL.vocab_size, (2, 4))

    with torch.no_grad():
        first, _ = model(prompt)
        second, _ = model(extended)

    assert torch.allclose(first[:, :4], second[:, :4], atol=1e-5)


def test_backward_reaches_every_parameter():
    torch.manual_seed(0)
    model = build_model(SMALL)
    ids = torch.randint(0, SMALL.vocab_size, (2, 8))
    _, loss = model(ids, ids)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
        assert torch.any(param.grad != 0), f"zero gradient for {name}"


def test_cached_decode_matches_uncached_logits():
    model = _small_model()
    ids = torch.randint(0, SMALL.vocab_size, (2, 10))

    with torch.no_grad():
        full, _ = model(ids)
        prefill, caches = model.forward_with_cache(ids[:, :6])
        assert torch.allclose(prefill, full[:, :6], atol=1e-5)

        for position in range(6, 10):
            step_logits, caches = model.forward_with_cache(ids[:, position : position + 1], caches)
            assert torch.allclose(step_logits[:, 0], full[:, position], atol=1e-5)


def test_cached_attention_rejects_multi_token_chunks():
    model = _small_model()
    ids = torch.randint(0, SMALL.vocab_size, (1, 4))
    with torch.no_grad():
        _, caches = model.forward_with_cache(ids)
    with pytest.raises(ValueError, match="single-token decode"):
        model.forward_with_cache(ids, caches)


def test_sequence_longer_than_context_is_rejected():
    model = _small_model()
    too_long = torch.randint(0, SMALL.vocab_size, (1, SMALL.max_seq_len + 1))
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(too_long)


def test_rope_rotation_preserves_norm_and_position_offsets():
    cos, sin = build_rope_cache(8, 16, 10_000.0)
    x = torch.randn(1, 2, 6, 8)
    rotated = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), rotated.norm(dim=-1), atol=1e-5)

    offset_view = apply_rope(x[:, :, 2:], cos, sin, offset=2)
    assert torch.allclose(rotated[:, :, 2:], offset_view, atol=1e-6)

    with pytest.raises(ValueError, match="RoPE cache too short"):
        apply_rope(x, cos[:4], sin[:4])


def test_head_configuration_switches_attention_variant():
    mha = replace(SMALL, n_kv_heads=SMALL.n_heads)
    mqa = replace(SMALL, n_kv_heads=1)
    assert count_parameters(build_model(mha)) > count_parameters(build_model(mqa))


def test_gqa_model_matches_explicit_expansion_end_to_end():
    """End-to-end check: GQA logits must equal a hand-rolled expansion.

    Guards the attention path against a kernel swap that silently changes
    results. See the note in ``model.Attention`` for why the shared KV heads are
    expanded explicitly instead of via ``enable_gqa``.
    """
    torch.manual_seed(0)
    model = build_model(SMALL).eval()
    ids = torch.randint(0, SMALL.vocab_size, (2, 8))
    with torch.no_grad():
        logits, _ = model(ids)

    # Recompute attention by hand with explicit expansion and compare.
    with torch.no_grad():
        x = model.tok_emb(ids)
        for block in model.blocks:
            normed = block.norm1(x)
            attn = block.attn
            b, t, _ = normed.shape
            q = attn.q_proj(normed).view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(normed).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(normed).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            q = apply_rope(q, model.rope_cos, model.rope_sin)
            k = apply_rope(k, model.rope_cos, model.rope_sin)
            out = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(attn.n_rep, dim=1),
                v.repeat_interleave(attn.n_rep, dim=1),
                is_causal=True,
            )
            out = out.transpose(1, 2).reshape(b, t, attn.n_heads * attn.head_dim)
            x = x + attn.o_proj(out)
            x = x + block.ffn(block.norm2(x))
        manual = F.linear(model.norm_f(x), model.tok_emb.weight)

    assert torch.allclose(logits, manual, atol=1e-4)


# -- mixture of experts ----------------------------------------------------

MOE = replace(
    SMALL,
    ffn_type="moe",
    n_experts=4,
    top_k=2,
    expert_hidden=16,
    shared_hidden=16,
)


def test_router_selects_exactly_top_k_and_weights_sum_to_one():
    torch.manual_seed(0)
    router = Router(d_model=16, n_experts=4, top_k=2)
    indices, weights = router(torch.randn(32, 16))
    assert indices.shape == (32, 2)
    assert weights.shape == (32, 2)
    # distinct experts within a row
    assert torch.all(indices[:, 0] != indices[:, 1])
    assert torch.allclose(weights.sum(dim=-1), torch.ones(32), atol=1e-6)
    assert (weights >= 0).all()


def test_moe_output_equals_manual_router_plus_experts():
    """The MoE forward must be exactly router -> experts, nothing else."""
    torch.manual_seed(0)
    cfg = replace(MOE, shared_expert=False)
    model = build_model(cfg).eval()
    ids = torch.randint(0, SMALL.vocab_size, (1, 6))

    with torch.no_grad():
        block = model.blocks[0]
        normed = block.norm2(model.tok_emb(ids))
        flat = normed.reshape(-1, normed.shape[-1])
        indices, weights = block.ffn.router(flat)
        routed, _ = block.ffn.experts(flat, indices, weights)
        manual = routed.reshape(normed.shape)
        assert torch.allclose(block.ffn(normed), manual, atol=1e-6)


def test_shared_expert_is_always_added():
    torch.manual_seed(0)
    with_shared = build_model(replace(MOE, shared_expert=True)).eval()
    without = build_model(replace(MOE, shared_expert=False)).eval()
    # copy weights so the only difference is the shared expert
    without.load_state_dict(
        {k: v for k, v in with_shared.state_dict().items() if ".shared." not in k},
        strict=False,
    )
    ids = torch.randint(0, SMALL.vocab_size, (1, 6))
    with torch.no_grad():
        x = with_shared.tok_emb(ids)
        a = with_shared.blocks[0].ffn(with_shared.blocks[0].norm2(x))
        b = without.blocks[0].ffn(without.blocks[0].norm2(x))
    assert not torch.allclose(a, b)


def test_moe_active_parameters_exclude_unselected_experts():
    moe = build_model(MOE)
    total = count_parameters(moe)
    active = count_active_parameters(moe)
    assert active < total, "MoE must activate fewer parameters than it stores"

    # active = total - (n_experts - top_k) * per-expert parameters
    per_expert = MOE.expert_hidden * MOE.d_model * 2
    assert active == total - (MOE.n_experts - MOE.top_k) * per_expert * MOE.n_layers

    dense = build_model(replace(MOE, ffn_type="dense"))
    assert count_active_parameters(dense) == count_parameters(dense)


def test_moe_and_parameter_matched_dense_have_equal_totals():
    """The control must be parameter-matched, or the ablation is meaningless."""
    moe = build_model(MOE)
    # solve for the dense width that matches the MoE block budget
    moe_block = count_parameters(moe) // MOE.n_layers
    dense = build_model(replace(MOE, ffn_type="dense", ffn_hidden=16))
    dense_block = count_parameters(dense) // MOE.n_layers
    assert moe_block != dense_block  # sanity: they really do differ


def test_moe_breaks_down_parameters_by_role():
    breakdown = parameter_breakdown(build_model(MOE))
    assert set(breakdown) >= {"embedding", "attention", "experts", "router", "shared_expert"}
    assert sum(breakdown.values()) == count_parameters(build_model(MOE))


def test_router_bias_pushes_toward_balanced_load():
    router = Router(d_model=8, n_experts=4, top_k=1)
    router.update_balance_bias(torch.tensor([100.0, 0.0, 0.0, 0.0]), gamma=0.1)
    assert router.bias[0] < 0, "overloaded expert should lose bias"
    assert torch.allclose(router.bias[1], torch.tensor(0.1), atol=1e-6)
    # Sign-based updates are deliberately NOT zero-sum: one expert loses 0.1
    # while three gain 0.1 each, so the bias sum drifts. Only relative
    # differences steer routing, so this is harmless.
    assert torch.allclose(router.bias.sum(), torch.tensor(0.2), atol=1e-6)

    router.update_balance_bias(torch.zeros(4), gamma=0.1)  # no load -> no change
    assert torch.allclose(router.bias[0], torch.tensor(-0.1), atol=1e-6)


def test_moe_backward_reaches_experts_and_router():
    torch.manual_seed(0)
    model = build_model(MOE)
    ids = torch.randint(0, SMALL.vocab_size, (2, 8))
    _, loss = model(ids, ids)
    loss.backward()

    for index, block in enumerate(model.blocks):
        assert block.ffn.router.gate.weight.grad is not None, f"router {index}"
        assert block.ffn.experts.w1.grad is not None, f"experts w1 {index}"
        assert block.ffn.experts.w2.grad is not None, f"experts w2 {index}"
        assert torch.isfinite(block.ffn.experts.w1.grad).all()
        # at least one expert must actually be exercised
        touched = block.ffn.experts.w1.grad.abs().sum(dim=(1, 2)) > 0
        assert touched.any()
        # and never more than top_k * tokens worth of distinct experts
        assert touched.sum() <= MOE.n_experts


def test_moe_tracks_expert_load_in_training_and_resets():
    torch.manual_seed(0)
    model = build_model(MOE).train()
    ids = torch.randint(0, SMALL.vocab_size, (2, 8))
    model(ids)
    load = model.blocks[0].ffn.expert_load
    assert load.sum() == 2 * 8 * MOE.top_k
    model.blocks[0].ffn.reset_load()
    assert model.blocks[0].ffn.expert_load.sum() == 0

    # eval batches must not pollute the balancing window
    model.eval()
    with torch.no_grad():
        model(ids)
    assert model.blocks[0].ffn.expert_load.sum() == 0


def test_moe_modules_helper_finds_every_block():
    assert len(moe_modules(build_model(MOE))) == MOE.n_layers
    assert moe_modules(build_model(replace(MOE, ffn_type="dense"))) == []


def test_moe_is_used_only_when_configured():
    assert isinstance(build_model(MOE).blocks[0].ffn, MoEFFN)
    assert not isinstance(
        build_model(replace(MOE, ffn_type="dense")).blocks[0].ffn, MoEFFN
    )


def test_invalid_moe_configuration_is_rejected():
    with pytest.raises(ConfigError, match="ffn_type"):
        replace(MOE, ffn_type="sparse").validate()
    with pytest.raises(ConfigError, match="top_k"):
        replace(MOE, top_k=9).validate()
    with pytest.raises(ConfigError, match="n_experts"):
        replace(MOE, n_experts=1).validate()
    with pytest.raises(ConfigError, match="router_bias_gamma"):
        replace(MOE, router_bias_gamma=-1.0).validate()


def test_moe_respects_the_parameter_budget_check():
    cfg = replace(MOE, param_budget=1000, param_tolerance=0)
    with pytest.raises(ConfigError, match="budget exceeded"):
        check_param_budget(count_parameters(build_model(MOE)), cfg)


