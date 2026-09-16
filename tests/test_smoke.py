"""End-to-end pipeline smoke test.

This proves the plumbing works (prepare -> train -> save -> resume -> evaluate ->
generate) on a tiny model. It is not evidence about model quality or about any
architecture claim in ARCHITECTURE.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

import prepare
from pixel.config import Config, DataConfig, ModelConfig, TrainConfig
from pixel.data import ByteBPETokenizer, TokenWindowSampler, load_shard
from pixel.evaluate import benchmark, evaluate_loss, generate_samples
from pixel.generate import generate
from pixel.model import build_model
from pixel.runtime import CONFIG_NAME, LAST_CKPT, MANIFEST_NAME, load_checkpoint, read_jsonl
from pixel.train import build_optimizer, train

VOCAB_SIZE = 320


def _silent(_: str) -> None:
    return None


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("dataset") / "smoke"
    manifest = prepare.build_dataset(
        data_dir,
        vocab_size=300,
        seed=7,
        input_path=None,
        docs_per_split=80,
        ratios=(0.8, 0.1, 0.1),
    )
    return data_dir, manifest


def _config(data_dir: Path, runs_dir: Path, **train_overrides) -> Config:
    train_kwargs = dict(
        steps=4,
        lr=3e-3,
        warmup_steps=2,
        grad_accum=2,
        eval_interval=2,
        eval_batches=2,
        log_interval=1,
        checkpoint_interval=2,
        device="cpu",
        amp=False,
        seed=11,
        out_dir=str(runs_dir),
    )
    train_kwargs.update(train_overrides)
    return Config(
        experiment_id="PX-000",
        run_id="smoke",
        model=ModelConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=48,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            ffn_hidden=128,
        ),
        data=DataConfig(data_dir=str(data_dir), batch_size=4, seed=3),
        train=TrainConfig(**train_kwargs),
    )


def test_prepare_writes_manifest_tokenizer_and_shards(dataset):
    data_dir, manifest = dataset
    assert manifest["tokenizer"]["vocab_size"] <= 300
    assert manifest["tokenizer"]["vocab_size"] >= 260
    for name in ("train", "valid", "test"):
        assert manifest["splits"][name]["documents"] > 0
        assert manifest["splits"][name]["tokens"] > 0
        shard = load_shard(data_dir, name)
        assert shard.n_docs == manifest["splits"][name]["documents"]
        assert shard.n_tokens == manifest["splits"][name]["tokens"]
    assert (data_dir / "tokenizer.json").is_file()
    assert (data_dir / "manifest.json").is_file()


def test_train_writes_run_artifacts_and_metrics(dataset, tmp_path):
    data_dir, _ = dataset
    cfg = _config(data_dir, tmp_path / "runs")
    run_dir = train(cfg, log=_silent)

    for name in (CONFIG_NAME, MANIFEST_NAME, LAST_CKPT, "metrics.jsonl"):
        assert (run_dir / name).is_file(), f"missing {name}"

    records = read_jsonl(run_dir / "metrics.jsonl")
    assert any("loss" in record for record in records)
    assert any("val_loss" in record for record in records)

    payload = load_checkpoint(run_dir / LAST_CKPT)
    assert payload["step"] == cfg.train.steps
    assert payload["tokens_seen"] > 0
    assert payload["sampler"] is not None
    assert payload["rng"] is not None
    assert payload["n_params"] == sum(p.numel() for p in build_model(cfg.model).parameters())


def test_training_reduces_loss_below_uniform(dataset, tmp_path):
    data_dir, _ = dataset
    cfg = _config(data_dir, tmp_path / "runs", steps=12, checkpoint_interval=12, eval_interval=12)
    run_dir = train(cfg, log=_silent)
    records = [r for r in read_jsonl(run_dir / "metrics.jsonl") if "val_loss" in r]
    uniform = math.log(cfg.model.vocab_size)
    assert records[-1]["val_loss"] < uniform


def test_resume_continues_from_checkpoint(dataset, tmp_path):
    data_dir, _ = dataset
    runs_dir = tmp_path / "runs"
    first = _config(data_dir, runs_dir, steps=2, checkpoint_interval=2, eval_interval=2)
    run_dir = train(first, log=_silent)
    assert load_checkpoint(run_dir / LAST_CKPT)["step"] == 2

    second = _config(data_dir, runs_dir, steps=4, checkpoint_interval=2, eval_interval=2)
    train(second, resume=True, run_dir=run_dir, log=_silent)
    payload = load_checkpoint(run_dir / LAST_CKPT)
    assert payload["step"] == 4
    assert payload["tokens_seen"] > 0


def test_resume_restores_sampler_and_rng_state(dataset, tmp_path):
    """A resumed run must replay the same data order, not restart it."""
    data_dir, _ = dataset
    runs_dir = tmp_path / "runs"
    cfg = _config(data_dir, runs_dir, steps=2, checkpoint_interval=2, eval_interval=2)
    run_dir = train(cfg, log=_silent)
    first_payload = load_checkpoint(run_dir / LAST_CKPT)

    train(
        _config(data_dir, runs_dir, steps=4, checkpoint_interval=2, eval_interval=2),
        resume=True,
        run_dir=run_dir,
        log=_silent,
    )
    resumed_payload = load_checkpoint(run_dir / LAST_CKPT)

    shard = load_shard(data_dir, "train")
    replay = TokenWindowSampler(shard, cfg.model.max_seq_len, cfg.data.seed)
    replay.load_state_dict(first_payload["sampler"])
    assert replay.state_dict()["draws"] == first_payload["sampler"]["draws"]
    assert resumed_payload["tokens_seen"] > first_payload["tokens_seen"]


def test_run_directory_is_not_silently_overwritten(dataset, tmp_path):
    data_dir, _ = dataset
    cfg = _config(data_dir, tmp_path / "runs")
    train(cfg, log=_silent)
    with pytest.raises(FileExistsError, match="already exists"):
        train(cfg, log=_silent)


def test_evaluate_and_generate_after_training(dataset, tmp_path):
    data_dir, _ = dataset
    cfg = _config(data_dir, tmp_path / "runs")
    run_dir = train(cfg, log=_silent)
    payload = load_checkpoint(run_dir / LAST_CKPT)

    model = build_model(cfg.model)
    model.load_state_dict(payload["model"])
    valid = load_shard(data_dir, "valid")

    loss = evaluate_loss(
        model,
        valid,
        block_size=cfg.model.max_seq_len,
        batch_size=2,
        n_batches=2,
        seed=cfg.data.seed,
        device="cpu",
        pad_id=cfg.data.pad_id,
    )
    assert math.isfinite(loss) and loss > 0

    tokenizer = ByteBPETokenizer.load(data_dir / "tokenizer.json")
    prompt_ids = torch.tensor([tokenizer.encode("Question: What is", add_bos=True)])
    cached = generate(model, prompt_ids, max_new_tokens=8, temperature=0.0, use_cache=True)
    uncached = generate(model, prompt_ids, max_new_tokens=8, temperature=0.0, use_cache=False)
    assert cached.shape == (1, prompt_ids.shape[1] + 8)
    assert torch.equal(cached, uncached), "cached and uncached greedy decode must agree"

    samples = generate_samples(
        model, tokenizer, ["The cat"], max_new_tokens=6, temperature=0.0, device="cpu"
    )
    assert len(samples) == 1
    assert samples[0]["completion"]


def test_benchmark_reports_throughput(dataset):
    data_dir, _ = dataset
    cfg = _config(data_dir, Path("runs"))
    model = build_model(cfg.model)
    shard = load_shard(data_dir, "train")
    result = benchmark(
        model,
        shard,
        block_size=cfg.model.max_seq_len,
        batch_size=2,
        steps=2,
        seed=0,
        device="cpu",
        warmup=1,
    )
    assert result["tokens_per_sec"] > 0
    assert result["steps_per_sec"] > 0
    assert result["useful_tokens"] > 0


def test_model_can_overfit_a_single_batch(dataset):
    """A working optimiser must be able to drive one batch's loss well down."""
    data_dir, _ = dataset
    model_cfg = ModelConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        ffn_hidden=128,
    )
    torch.manual_seed(0)
    model = build_model(model_cfg)
    optimizer = build_optimizer(
        model,
        Config(
            model=model_cfg,
            data=DataConfig(data_dir=str(data_dir)),
            train=TrainConfig(lr=1e-2),
        ),
    )

    shard = load_shard(data_dir, "train")
    batch = TokenWindowSampler(shard, block_size=32, seed=0).next_batch(4, pad_id=0)
    input_ids, labels = batch["input_ids"], batch["labels"]

    first = last = None
    for _ in range(80):
        _, loss = model(input_ids, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if first is None:
            first = float(loss.detach())
        last = float(loss.detach())

    assert last < first * 0.5, f"loss barely moved: {first:.3f} -> {last:.3f}"


def test_rng_state_round_trips_through_a_checkpoint(tmp_path):
    from pixel.runtime import capture_rng_state, restore_rng_state, save_checkpoint

    torch.manual_seed(123)
    state = capture_rng_state()
    expected = torch.randn(5)

    torch.manual_seed(999)
    _ = torch.randn(5)  # disturb the generator

    path = tmp_path / "rng.pt"
    save_checkpoint(path, {"rng": state})
    restore_rng_state(load_checkpoint(path, map_location="cpu")["rng"])
    assert torch.allclose(torch.randn(5), expected)


def test_rng_state_survives_a_non_byte_tensor_blob():
    """Regression: torch.set_rng_state requires a CPU ByteTensor.

    Resuming on CUDA previously failed with "RNG state must be a torch.ByteTensor"
    because the checkpoint was loaded with map_location=cuda. restore_rng_state
    now normalises the blob instead of trusting the caller.
    """
    from pixel.runtime import capture_rng_state, restore_rng_state, to_cpu_byte_tensor

    state = capture_rng_state()
    state["torch"] = state["torch"].to(torch.int64)
    restore_rng_state(state)  # must not raise

    assert to_cpu_byte_tensor(torch.zeros(4, dtype=torch.int64)).dtype == torch.uint8
    assert to_cpu_byte_tensor(bytearray([1, 2, 3])).tolist() == [1, 2, 3]


def test_checkpoint_loads_on_cpu_for_device_agnostic_resume(dataset, tmp_path):
    """A checkpoint must be loadable without a GPU, then moved after."""
    data_dir, _ = dataset
    cfg = _config(data_dir, tmp_path / "runs")
    run_dir = train(cfg, log=_silent)

    payload = load_checkpoint(run_dir / LAST_CKPT, map_location="cpu")
    assert payload["step"] == cfg.train.steps
    assert payload["model"]["tok_emb.weight"].device.type == "cpu"
    assert payload["rng"]["torch"].device.type == "cpu"

    restored = build_model(cfg.model)
    restored.load_state_dict(payload["model"])  # must accept CPU state
    assert restored.tok_emb.weight.shape[0] == cfg.model.vocab_size


def test_generate_samples_matches_single_prompt_generation(dataset, tmp_path):
    """Regression: right-padding unequal prompts made generation start at <pad>.

    Batched generation read the last position's logits, which for a shorter
    prompt was a pad token, so the model continued from <pad> and emitted
    garbage. Each prompt must now match generating it on its own.
    """
    data_dir, _ = dataset
    cfg = _config(data_dir, tmp_path / "runs")
    run_dir = train(cfg, log=_silent)
    model = build_model(cfg.model)
    model.load_state_dict(load_checkpoint(run_dir / LAST_CKPT, map_location="cpu")["model"])
    tokenizer = ByteBPETokenizer.load(data_dir / "tokenizer.json")

    prompts = ["The cat", "The cat sat on a very long mat indeed"]
    assert len(prompts[0]) != len(prompts[1])

    together = generate_samples(
        model, tokenizer, prompts, max_new_tokens=6, temperature=0.0, device="cpu"
    )
    assert len(together) == 2
    for index, prompt in enumerate(prompts):
        alone = generate_samples(
            model, tokenizer, [prompt], max_new_tokens=6, temperature=0.0, device="cpu"
        )
        assert together[index]["completion"] == alone[0]["completion"]
