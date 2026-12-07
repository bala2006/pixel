# Pixel 1.0

**A ~10M-parameter reasoning-oriented language model**

[![Tests](https://img.shields.io/badge/tests-47%20passing-brightgreen)](#testing)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1+-ee4c2c)](https://pytorch.org)

> **How much intelligence can we extract from ~10M parameters with limited compute?**

---

## Quick Facts

| Item | Value |
|------|-------|
| **Total parameters** | 9,964,800 (dense) / ~7M (MoE) |
| **Active parameters** | 9.96M (dense) / ~6.5M (MoE top-2) |
| **Dataset** | TinyStories V2 (GPT-4 generated) |
| **Training tokens** | 31.7M (full) / ~12K (smoke test) |
| **Vocabulary** | 8,192 (Byte-level BPE) |
| **Context length** | 512 tokens |
| **Training throughput** | 100,869 tok/s (packed) on RTX 4050 |
| **Peak VRAM** | 3,345 MB (batch 32 x 512) |
| **Smoke test loss** | 5.72 → 2.16 (62% reduction, 80 steps) |
| **Epoch time** | 5.2 min (packed) / 11.6 min (unpacked) |

---

## Architecture

```
INPUT → TOKENIZER → EMBEDDING [8192×256, TIED]
                          │
            ┌─────────────┴─────────────┐
            │   6× TRANSFORMER BLOCK    │
            │   ┌───────────────────┐   │
            │   │ RMSNorm           │   │
            │   │ GQA (8Q/2KV)      │   │
            │   │ RoPE              │   │
            │   │ Residual          │   │
            │   │ RMSNorm           │   │
            │   │ Router → Top-2    │   │
            │   │   ┌─Expert─┐     │   │
            │   │   ├─Expert─┤     │   │
            │   │   └────────┘     │   │
            │   │ + Shared Expert  │   │
            │   │ Residual          │   │
            │   └───────────────────┘   │
            └─────────────┬─────────────┘
                          │
                   FINAL RMSNorm
                          │
                   TIED LM HEAD
                          │
                         TEXT
```

### Parameter Breakdown

```
Embedding               2,097,152  ████████████  21.0%
6× GQA projections        983,040  █████         9.9%
6× Dense FFNs           6,881,280  █████████████████████  69.1%
Norms                     3,328    ░             0.0%
───────────────────────────────────────────────────────
TOTAL                  9,964,800                 100.0%
```

### MoE Configuration

| Component | Value |
|-----------|-------|
| Experts | 8 (fine-grained, 128-dim each) |
| Top-K | 2 (25% active per token) |
| Shared expert | 1 (always active, 256-dim) |
| Router | 256→8 (loss-free balancing bias) |
| Active params/token | ~6.5M (vs 9.96M dense) |

---

## Training Dataset

**TinyStories V2** — GPT-4 generated children's stories

| Split | Documents | Tokens | Description |
|-------|-----------|--------|-------------|
| Train | ~31K | 31.7M | Training stories |
| Valid | ~3K | ~3M | Held-out stories |
| Test | ~3K | ~3M | Final evaluation |

- **Source**: Eldan & Li (2023) — proves sub-10M models can produce coherent text
- **Tokenizer**: Byte-level BPE, 8,192 vocab
- **Packing**: Documents concatenated into uniform 512+1 blocks (no padding waste)
- **Boundary masking**: Labels at document boundaries set to -100 (ignored by loss)

---

## Throughput Benchmarks

All measurements on **RTX 4050 (6GB)**, torch 2.9.1+cu128, batch 32 × 512 tokens.

### Sequence Packing Impact

```
Tokens/second:
──────────────────────────────────────────────────────
Unpacked  ████████████████░░░░░░░░░░░░░░░░  45,638
Packed    ████████████████████████████████░  100,869
          ──────────────────────────────────────────
          0       25k      50k      75k     100k

Token utilization:
──────────────────────────────────────────────────────
Unpacked  ████████████████░░░░░░░░░░░░░░░░  39.5%
Packed    ████████████████████████████████░  99.4%
          ──────────────────────────────────────────
          0%      25%      50%      75%     100%

Epoch time (31.7M tokens):
──────────────────────────────────────────────────────
Unpacked  ████████████████████████████████░  11.6 min
Packed    ████████████░░░░░░░░░░░░░░░░░░░░  5.2 min
          ──────────────────────────────────────────
          0       4        8        12     min
```

| Metric | Unpacked | Packed | Speedup |
|--------|----------|--------|---------|
| Tokens/sec | 45,638 | 100,869 | **2.2×** |
| Token utilization | 39.5% | 99.4% | 2.5× |
| Epoch time | 11.6 min | 5.2 min | 2.2× |
| Peak VRAM | 3,345 MB | 3,345 MB | 1.0× |

**Why**: TinyStories median story = 154 tokens. Padded windows waste 60% of 512-token context on `<pad>`. Packing eliminates this with zero VRAM cost.

### GQA Implementation Methods

```
Method                          Tokens/sec    VRAM
──────────────────────────────────────────────────────
repeat_interleave (explicit)    100,869       3,345 MB  ✓ chosen
enable_gqa=True (SDPA flag)      44,634       5,023 MB  ✗ 2.3× slower
```

The SDPA flag falls back to the math kernel on this torch build, materializing the full score matrix. **Do not "optimise" back to `enable_gqa` without re-measuring.**

### Memory Profile

| Batch | Seq Length | Tokens/Batch | Peak VRAM | Status |
|-------|-----------|--------------|-----------|--------|
| 16 | 512 | 8,192 | ~2,100 MB | Safe |
| 32 | 512 | 16,384 | 3,345 MB | **Optimal** |
| 48 | 512 | 24,576 | ~5,800 MB | Near limit |
| 64 | 512 | 32,768 | >6,000 MB | OOM |

---

## Smoke Test Results

Pipeline validation: 80 optimizer steps, ~12K tokens, CPU-only, 64-dim model.

```
Validation Loss:
──────────────────────────────────────────────────────
5.7  │ ●
     │  ●●
5.0  │    ●●●
     │       ●●●
4.0  │          ●●●●
     │              ●●●●
3.0  │                  ●●●●●
     │                       ●●●●
2.0  │                           ●●●●●●●●●
     └──────────────────────────────────────────
      0   10   20   30   40   50   60   70   80
                   Optimizer Steps
```

| Metric | Value |
|--------|-------|
| Initial val loss | 5.72 (= ln(320), uniform random) |
| Final val loss | 2.16 |
| Reduction | 62.2% |
| Training time | ~80 sec (CPU) |
| Steps/sec | ~0.5 |

**Note**: This proves the pipeline works. The model is **not** useful at this scale — samples are gibberish, as expected for a 200K-param model trained on 12K tokens.

---

## Model Quality

### Expected Behavior

The model **continues text** — it does not answer questions or follow instructions. There is no instruction tuning or reasoning training yet.

**Works well:**
```
you> Once upon a time
pixel> Once upon a time a little girl named Lucy was playing in the
       park. She was having so much fun that she did not want to go home.

you> Tom and his friend went to the
pixel> Tom and his friend went to the theater. They were happy to play
       on the swings and slides.
```

**Does not work:**
```
you> What is 2 + 2?
pixel> What is 2 + 2? I think it is a good question...
       (continues text, does not answer)
```

### After Full Training (12,000 steps, 31.7M tokens)

| Metric | Target | Notes |
|--------|--------|-------|
| Validation loss | <2.0 | On TinyStories |
| Perplexity | <7.5 | exp(val_loss) |
| Grammar | Mostly correct | Occasional odd phrases |
| Coherence | Short stories | ~2-3 sentences |

---

## Project Structure

```
pixel/
├── src/pixel/          # 7 core modules
│   ├── config.py       # Typed TOML config, validation
│   ├── model.py        # Attention, FFN, blocks (348 lines)
│   ├── data.py         # BPE tokenizer, samplers (434 lines)
│   ├── train.py        # Training loop, optimizer (343 lines)
│   ├── evaluate.py     # Validation, benchmarking (278 lines)
│   ├── generate.py     # Autoregressive decoding (260 lines)
│   ├── runtime.py      # Checkpoints, logging (189 lines)
│   └── moe.py          # Sparse MoE router, experts (175 lines)
│
├── configs/            # 4 experiment configs
│   ├── smoke.toml      # 200K params, 40 steps
│   ├── dense_10m.toml  # 9.96M dense baseline
│   ├── dense_7m.toml   # 7.03M dense control
│   └── moe_7m.toml     # 7.03M MoE variant
│
├── scripts/prepare.py  # Offline data preparation
├── tests/              # 47 test cases
└── start.bat           # Windows chat launcher
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/bala2006/pixel.git && cd pixel

# Install
pip install torch numpy pytest

# Run tests (all 47 must pass)
pytest

# Prepare smoke dataset
python scripts/prepare.py --out-dir data/smoke --vocab-size 300

# Train smoke test
python -m pixel.train --config configs/smoke.toml

# Generate text
python -m pixel.generate --config configs/smoke.toml --chat
```

### Full Training

```bash
# 1. Prepare TinyStories dataset
python scripts/prepare.py \
    --out-dir data/v1 \
    --vocab-size 8192 \
    --input data/raw/TinyStoriesV2-GPT4-train.txt \
    --valid-input data/raw/TinyStoriesV2-GPT4-valid.txt \
    --max-chars 150000000

# 2. Train 10M dense baseline (~10 min on RTX 4050)
python -m pixel.train --config configs/dense_10m.toml

# 3. Evaluate
python -m pixel.evaluate --config configs/dense_10m.toml --mode all

# 4. Chat
python -m pixel.generate --config configs/dense_10m.toml --chat
```

---

## Ablation Matrix

| # | Experiment | Architecture | Params | Active | Status |
|---|------------|--------------|--------|--------|--------|
| 0 | Dense baseline | GQA+RoPE+FFN | 9.96M | 9.96M | ✅ |
| 1 | Dense + GQA | MHA vs GQA | varies | varies | ✅ |
| 2 | Dense + recurrent | Shared weights, N passes | 9.96M | 9.96M | 🔜 |
| 3 | MoE (8 experts) | Top-2 routing | 7.03M | ~4.7M | ✅ |
| 4 | MoE + shared expert | + always-on expert | 7.03M | ~4.9M | ✅ |
| 5 | MoE + recurrent | + weight reuse | 7.03M | ~4.9M | 🔜 |
| 6 | MoE + memory | + working memory | 7.03M | ~5.1M | 🔜 |
| 7 | MoE + recurrent + memory | Combined | 7.03M | ~5.1M | 🔜 |
| 8 | + MTP | Multi-token prediction | — | — | 🔜 |
| 9 | + Distillation | Teacher data | — | — | 🔜 |
| 10 | + Muon | Optimizer comparison | — | — | 🔜 |

---

## Research Questions

| # | Question | Hypothesis |
|---|----------|------------|
| Q1 | Does MoE beat dense at ~10M? | Sparse routing improves parameter efficiency |
| Q2 | Does parameter sharing help? | Reusing weights improves capability/param |
| Q3 | Does recurrent reasoning help? | More passes → better accuracy |
| Q4 | Does working memory help? | Persistent state improves multi-step tasks |
| Q5 | Does MTP help? | Auxiliary loss improves sample efficiency |
| Q6 | Does distillation help? | Teacher data improves final quality |
| Q7 | Does Muon beat AdamW? | Better optimizer → faster convergence |

---

## Hardware

| Platform | GPU | VRAM | Batch | Status |
|----------|-----|------|-------|--------|
| Local | RTX 4050 | 6GB | 32 | Primary dev |
| Kaggle | 2× T4 | 32GB | 64+ | Training target |
| CPU | — | — | 4 | Smoke tests only |

---

## Testing

47 tests across 3 files:

| File | Tests | What it verifies |
|------|-------|------------------|
| `test_model.py` | 20 | Param budget, tying, causality, gradients, KV cache, MoE routing |
| `test_data.py` | 15 | Tokenizer round-trip, label shifts, packing, sampler state |
| `test_smoke.py` | 12 | End-to-end: prepare → train → save → resume → evaluate → generate |

Key invariants:
- Parameter count = 9,964,800 (asserted)
- Embedding tied (counted once)
- Cached decode = uncached logits
- Packed labels never cross document boundaries
- Training loss < uniform random

---

## Configuration

```toml
experiment_id = "PX-000"
run_id = "r02-packed"

[model]
vocab_size = 8192      # Byte-level BPE
max_seq_len = 512      # Context window
d_model = 256          # Hidden dimension
n_layers = 6           # Transformer depth
n_heads = 8            # Query heads
n_kv_heads = 2         # KV heads (GQA)
head_dim = 32          # Per-head dimension
ffn_hidden = 2240      # FFN intermediate
param_budget = 10_000_000

[data]
data_dir = "data/v1"
batch_size = 32
pack = true            # Sequence packing

[train]
steps = 12000
lr = 3e-3
amp = true             # Mixed precision
amp_dtype = "bf16"
```

---

## References

- [TinyStories](https://arxiv.org/abs/2305.07759) — Sub-10M models, coherent text
- [GQA](https://arxiv.org/abs/2305.13245) — Grouped Query Attention
- [DeepSeekMoE](https://arxiv.org/abs/2401.06066) — Fine-grained experts
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Reference implementation
- [Recurrent Depth](https://arxiv.org/abs/2502.05171) — Latent recurrence

---

## License

MIT

---

**Pixel 1.0** — Maximizing intelligence per parameter, per GPU-hour.
