# Pixel — Lean Research Architecture

**Status:** revised proposal; supersedes the earlier large directory design. No implementation scaffold has been created.
**Scope:** repository architecture supporting `pixel_prd.md` and `plan.md`, not a claim that Pixel's final neural architecture is already known.

## 1. Decision

**Build a small research codebase, not a configurable ML framework.**

Start with seven substantive Python package modules, one offline preparation script, two configs and three test files. Keep one training loop and one model implementation. Add MoE, recurrence and memory when their experiments begin—not empty directories for every future feature.

No registries, callback framework, nested config groups, telemetry package, dashboard, separate serving stack or generic experiment runner initially. A construction-time `if` choosing a dense FFN or MoE is clearer than a plugin registry for two implementations.

## 2. What the evidence supports

Research motivates the experiments; it does not prove that a particular folder tree is optimal. The layout below is an engineering recommendation based on Pixel's scope.

| Reference | Evidence | Consequence for Pixel |
|---|---|---|
| [nanoGPT][1], reference implementation | Demonstrates a readable model definition and training loop in a compact codebase. | Keep model and training logic easy to inspect. Borrow the separation, not its old dependencies or exact architecture. Its README now marks the repository deprecated. |
| [TinyStories][2], Eldan & Li, 2023 | Reports coherent stories from models below 10M parameters using constrained synthetic data. | Establish a dense baseline and a controlled data pipeline before architectural complexity. This does not establish broad reasoning or assistant competence. |
| [GQA][3], Ainslie et al., 2023 | Reports an attention quality/inference-efficiency tradeoff using grouped KV heads and checkpoint uptraining. | Implement MHA and GQA in the same attention class through `kv_heads`. Benefits for a from-scratch 10M model still need measurement. |
| [DeepSeekMoE][4], Dai et al., 2024 | Studies fine-grained and shared experts, starting at 2B parameters and scaling upward. | Put routing, dispatch and experts in one later module. It does not establish that MoE beats dense at 10M. |
| [Recurrent depth][5], Geiping et al., 2025 | Reports latent recurrent computation with a 3.5B model trained on 800B tokens. | Test weight reuse independently. More passes are not a guaranteed improvement for Pixel. |

## 3. Initial directory structure

```text
pixel/
├── pixel_prd.md
├── plan.md
├── ARCHITECTURE.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── smoke.toml
│   └── dense_10m.toml
├── src/pixel/
│   ├── __init__.py
│   ├── config.py       # typed config and validation
│   ├── model.py        # attention, FFN, blocks, tied head, parameter count
│   ├── data.py         # BPE tokenizer, token shards, windows, masks, sampler state
│   ├── train.py        # one training loop, AdamW, AMP, validation
│   ├── evaluate.py     # validation loss, task scores, throughput benchmark
│   ├── generate.py     # autoregressive decoding and sampling
│   └── runtime.py      # checkpoints, RNG state, run metadata and JSONL logs
├── scripts/
│   └── prepare.py      # offline cleaning, splits, BPE and tokenization
├── tests/
│   ├── test_model.py   # budget, tying, causality and gradients
│   ├── test_data.py    # splits, shifts, masks and sampler restoration
│   └── test_smoke.py   # train, save, reload, resume, evaluate, generate
├── data/               # local immutable datasets; ignored by Git
└── runs/               # one directory per execution; ignored by Git
```

`train.py`, `evaluate.py` and `generate.py` are also module entry points
(`python -m pixel.train --config ...`), which is why `scripts/` stays a single
file instead of growing one wrapper per command.

Existing `.workbuddy-ai/` metadata and design deliverables are retained; they are not runtime components. Keep `src/` for installable imports, but keep the package itself flat. Do not create a new README, notebook collection or documentation hierarchy just to fill out a template.

### Ownership and boundaries

- **`config.py`:** standard-library dataclasses plus TOML loading; reject unknown fields and invalid dimensions. One complete experiment file, no inheritance DSL. Runtime path/device overrides are recorded in the resolved config.
- **`model.py`:** pure tensor computation. RMSNorm, RoPE, attention, a two-projection FFN, blocks and tied embeddings live together. Count unique parameters on a CPU-constructed model before GPU allocation. No file I/O, tokenizer or training imports.
- **`data.py`:** read prebuilt token data; return `input_ids`, shifted `labels` and masks. Never download or preprocess inside training. Record data position and sampling RNG for resumption.
- **`train.py`:** own optimization, accumulation, clipping, scheduling and validation cadence. Start with one GPU and a CPU smoke path. Add DDP here after single-device correctness; split it out only if it obscures the loop.
- **`evaluate.py`:** reusable validation/scoring and a separate benchmark command mode. Import decoding from `generate.py` when tasks require generation; do not duplicate it or import `train.py`.
- **`generate.py`:** inference-only decoding. Start with correct uncached generation at context 512. Add a cache only with equivalence tests.
- **`runtime.py`:** run directories, metadata, atomic checkpoint writes and restoration. No business logic, training loop or model construction.
- **`prepare.py`:** train-only tokenizer fitting, cleaning, deduplication, split assignment and immutable shard creation. Keep source provenance, licences and tokenizer/data hashes in the dataset manifest.

Dependency rules: `model` and `data` depend on config, not each other; `generate` uses model; `evaluate` uses model/data/generate; `train` orchestrates model/data/evaluate. Runtime helpers never import these callers. No cyclic imports and no second wrapper layer of train/evaluate scripts.

## 4. Concrete first model

The PRD specifies its MoE blocks but leaves the reasoning core and memory-update equations open. The final model is therefore not fully specified yet. Start with this **proposed dense control**, not a claim of an optimal 10M design:

| Item | Starting value |
|---|---|
| Vocabulary / context | 8,192 / 512 |
| Width / blocks | 256 / 6 |
| Query heads / KV heads / head dimension | 8 / 2 / 32 |
| FFN | Bias-free `256 -> 2240 -> 256`, GELU |
| Position / normalization | RoPE / pre-RMSNorm; final RMSNorm |
| Embedding / head | One tied weight matrix; no output bias |
| MoE / recurrent core / working memory / MTP | Absent in the first control |
| Optimizer | AdamW |

Under these explicit assumptions:

```text
Embedding                       2,097,152
6 x GQA projections                983,040
6 x two-projection dense FFNs    6,881,280
12 block RMSNorms + final norm       3,328
Total                           9,964,800
```

This is implemented, and the count is asserted by
`tests/test_model.py::test_default_config_matches_documented_parameter_count`.
It has **not** been trained to convergence or benchmarked, so it says nothing
about model quality. The wide FFN fills the parameter budget under the PRD's
fixed width and depth; tune it later. A three-projection SwiGLU FFN needs a
different count. The implementation's unique-parameter counter is authoritative;
tied weights count once. Default budget is 10,000,000; any tolerance/override
must be explicit and logged.

The PRD's embedding plus six MoE blocks totals **7,027,712**, before the remaining reasoning/memory components. Comparing that subtotal directly to a 9.96M dense control is not parameter-matched. Publish the actual counts and use matched-budget controls as well as shape-preserving ablations.

## 5. Experimental growth, not framework growth

| Add when ready | One new module | Gate before a serious run |
|---|---|---|
| Sparse FFN experiment | `moe.py` | Top-k routing/dispatch correctness, routed-branch gradients and load telemetry; compare against dense. Shared expert stays an independent switch. |
| Shared-depth experiment | `recurrent.py` | Define which blocks are shared; passes change compute, not unique parameters. Test 1/2/4 passes and stability before probing 8. |
| Working-memory experiment | `memory.py` | Specify causal read/write equations and reset rules; changing future tokens must not alter earlier logits. |

These are additions to `src/pixel/`, **not files to scaffold now**. Keep one public `PixelLM` and the same train/evaluation code. Select the FFN during construction; apply recurrence around its explicitly defined core rather than creating a separate model/trainer per experiment.

MoE and recurrence can be investigated independently. Test memory against its corresponding no-memory control, then combine only promising components. MTP, Muon, curriculum and distillation remain later experiments from the PRD; this smaller repository does not remove them from the research programme.

Important correctness constraints:

- **Sparse gradients:** an unselected expert may legitimately have no gradient in a batch. Test deliberately exercised branches; do not require every parameter to receive a gradient on every step. Initial balanced routing is not proof against later collapse.
- **Causal memory:** a shared memory that reads the whole training sequence and feeds earlier positions can leak future targets. Learned initialization alone does not define a valid memory mechanism.
- **Recurrent caching:** different passes generally produce different keys/values. Sharing weights does not imply one shared cache. Require pass-aware cache semantics and cached/uncached equivalence before enabling it.
- **DDP with sparse experts:** validate unused-parameter handling and aggregate load statistics. Do not assume the dense DDP path automatically works with dynamic routing.
- **Later MTP:** future-target shifts must respect sequence/document boundaries. Teacher-generated text is offline training data; logit distillation would require a separate tokenizer-alignment design.

Currently enforced by tests: causal masking, KV-cache equivalence, document-boundary
isolation, packed-label boundary masking and padding masks. Not yet applicable because
the mechanisms do not exist yet: sparse-expert gradient semantics, DDP routing, MTP
boundary shifts.

**A measured non-optimisation, kept as a warning.** Passing `enable_gqa=True` to
`scaled_dot_product_attention` instead of expanding the shared KV heads looks like the
obvious win. On the RTX 4050 with torch 2.9.1+cu128 it is a 2.3x *regression*
(44,634 vs 100,869 tok/s) and uses 1.5 GB more VRAM, because this build's SDPA backends
reject the flag and fall back to the math kernel, which materialises the full score
matrix. The note is repeated in `model.Attention`. Re-measure before changing it back.

## 6. Small but reproducible experiments

**Configuration:** use TOML plus validated dataclasses. Start with `smoke.toml` and `dense_10m.toml`; add one named config per actual hypothesis. A little explicit duplication is preferable to a hierarchy of config groups at this stage. Save the fully resolved config, including defaults, for every run.

**Data:** `data/v1/` contains a manifest, tokenizer and train/validation/test token shards. Split by source document or deduplication group before packing; use distinct generator seeds and held-out structures for synthetic tasks. Evaluation membership is enforced by manifests/checks, not merely a directory name.

Batches are **sequence-packed** (`data.pack = true`, the default). Documents are concatenated into uniform `block_size + 1` blocks and a per-token `doc_ids` array masks the single label position at each boundary, so no label ever crosses a document. Measured on the RTX 4050 at batch 32 / seq 512:

| layout | tok/s | token utilization | minutes per epoch |
|---|---|---|---|
| padded windows | 45,638 | 39.5% | 11.6 |
| **packed** | **100,869** | **99.4%** | **5.2** |

Same peak VRAM (3,345 MB). TinyStories' median story is 154 tokens, so padded windows wasted most of a 512-token window; packing recovers it. Set `pack = false` to reproduce the padded path.

**Runs:** distinguish experiment ID from execution ID. For example:

```text
runs/PX-000-seed42-r01/
├── config.json         # exact resolved settings
├── manifest.json       # code revision/snapshot, data/tokenizer hashes, environment
├── metrics.jsonl       # losses, scores, useful tokens/s, peak VRAM, GPU-hours
├── last.pt             # restart state
├── best.pt             # selected on validation, never on test
└── evaluation.json
```

Save model, optimizer, scheduler, AMP scaler, completed optimizer step, processed-token count, RNG states and sampler position. Checkpoint at optimizer-step boundaries; otherwise accumulated gradients would also need saving. With DDP, save per-rank RNG/sampler state and synchronize writes. Compare resumed versus uninterrupted tiny runs on deterministic CPU settings; do not promise bitwise CUDA reproducibility.

**Comparison protocol:** hold tokenizer, split, data order, seed policy and batch definition fixed. Report quality at equal training tokens and separately at equal GPU-hours—recurrence makes these different comparisons. Record parameters and inference latency alongside task scores. Use multiple seeds before declaring a winner; final test data is not used to select configurations.

**Smoke test:** tens of optimizer steps, not 10M tokens. Pass forward/backward, tiny-data overfit, save/reload/resume, finite validation loss and generation before starting a 10M-token pilot. Use AdamW and plain PyTorch first; benchmark optional compilation and memory optimizations independently.

## 7. Requirements that need explicit interpretation

1. **Hardware conflicts:** the PRD names RTX 4050 6GB as primary; the plan names Kaggle 2 x T4 16GB. For this proposal, use the plan's Kaggle training target while retaining a single-GPU 6GB acceptance profile. Fit must be measured. DDP replicates the model; it does not combine two devices into one 32GB allocation.
2. **GQA baseline conflicts:** the plan's dense baseline already has GQA, while EXP-01 is described as adding GQA. Call the initial control `dense-gqa`; label a separate MHA control explicitly rather than claiming a GQA ablation twice. Adjust FFN width when constructing parameter-matched attention controls.
3. **Unspecified mechanisms:** memory read/write rules and the size/composition of the recurrent core must be defined before their code or final budget is frozen.
4. **No speed promises:** benchmark 1 versus 2 GPUs. Throughput speedup is `tokens_per_sec_2 / tokens_per_sec_1`; for a fixed workload it is equivalently `time_1 / time_2`. Total GPU-hours is the sum across devices, not just wall-clock time.

The existing PRD and plan remain unchanged. These are proposed clarifications, not silently rewritten requirements.

## 8. Status and how to run

**Step 1 is done.** The seven modules, the preparation path and all three test
files exist and pass. Steps 2 and 3 are the research programme, not yet started.

```bash
# 1. Build a dataset version (offline; no network, no GPU).
python scripts/prepare.py --out-dir data/smoke --vocab-size 300   # tiny, synthetic
python scripts/prepare.py --out-dir data/v0 --vocab-size 8192 --input corpus.txt

# 2. Train. Resumable; writes runs/<experiment>-seed<S>-<run>/.
python -m pixel.train --config configs/smoke.toml
python -m pixel.train --config configs/dense_10m.toml --resume

# 3. Measure a checkpoint.
python -m pixel.evaluate --config configs/smoke.toml --mode all
python -m pixel.generate --config configs/smoke.toml --prompt "Given:" --temperature 0.8

# 4. Chat with a trained checkpoint. `start.bat` at the repo root does the same
#    thing on double-click, with the sample prompts and expected output inline.
python -m pixel.generate --config configs/dense_10m.toml --chat

# 5. Guard rails.
pytest
```

Pixel is a TinyStories model: it **continues text**, it does not answer questions.
Story openings work ("Once upon a time", "The little girl was"); instructions and
factual questions do not. `start.bat` states this up front so the behaviour is not
mistaken for a bug.

Verified on 2026-09-16 with a CPU-only torch 2.13: the smoke run trains 80
optimizer steps over ~12k tokens and validation loss falls from ~5.7 (uniform)
to ~2.16. That confirms the plumbing. **It is not evidence that the model is
useful** — the samples are still gibberish at this scale, as expected.

Remaining order:

1. ~~Implement the seven-module baseline and preparation path; pass the three test files.~~ done
2. Run a short dense pilot on real data; verify parameter count, data integrity, checkpoint recovery and hardware measurements.
3. Add one research mechanism and its tests at a time; compare and keep or remove it based on results.

**Rule for growth:** split a file when a real responsibility becomes hard to inspect or independently test—not because a future feature might need a folder.

## References

[1]: https://github.com/karpathy/nanoGPT
[2]: https://arxiv.org/abs/2305.07759
[3]: https://arxiv.org/abs/2305.13245
[4]: https://arxiv.org/abs/2401.06066
[5]: https://arxiv.org/abs/2502.05171

Sources reviewed on 2026-09-14. Paper summaries above are scoped to the reported results; no Pixel experiments have been run.
