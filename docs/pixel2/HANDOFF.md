# Pixel 2 handoff

**Current authority:** [STATUS.md](../../STATUS.md), [research index](../../research/pixel2/README.md), [rules](rules.md). The following is preserved historical context; outdated branch and job instructions are superseded.

# Pixel 2 — research handoff

> **Current snapshot (2026-12-09 IST):** The owner authorized consolidation of all Pixel branches into `master`. This supersedes earlier branch-isolation instructions below, which describe historical policy. V3 production failed; last remotely verified parent step 11886 (dataset v3). [Balanced DDP V2](runs/balanced-mixture-smoke/ddp-v2/evaluation-summary.json) completed 100 updates and passed retention; step 11986 is a smoke-only locally verified checkpoint. [Throughput benchmark V2](runs/throughput-benchmark/README.md) is cancelled at the owner's request; do not restart until authorized. No eight-hour launch. See [optimization plan](throughput-optimization.md).

## Research-paper scope (approved December 9)

Every future contributor must follow [rules.md](rules.md), including the required per-attempt files, checkpoint provenance, recording cadence, reproducibility and claim-evidence gate.

[Mandatory research-paper readiness plan](research-paper-readiness.md): complete claim-specific controlled comparisons, independent benchmarks, reproducibility and evidence packaging by the end of training/evaluation. Preserve null/negative findings, actual compute accounting and limitations. No paper-ready status or unverified capability claims before final evidence gate. Do not interrupt active training or launch extra jobs without authorization.

## Historical December 7 snapshot

Snapshot: 2026-12-07. Integration branch: **pixel-2-research-plan**. All future Pixel 2 work merges here, not master. Before this handoff integration HEAD was `7f9d5d8c34fd84ffcd2317ea8f27de6e15b53e72`; master HEAD was `ec03fbd342fd932dda37d762b846ab9f63d0c5bd`. Historical PRs 1 and 2 were merged into master before this policy; no history rewritten.

## Objective and constraints

Build small, fast, general-purpose agentic text/vision models for Android with efficient tool/action reasoning. Target compact nested MoE variants (Flash and Pro are currently implemented as shared branches of one checkpoint); do not claim a complete trained family, long-context support, quantized inference, or teacher parity. Three eight-hour GPU training sessions planned (24h total), only after reproducible short pilots. Training session 1 text recovery, session 2 multimodal and action grounding, session 3 targeted recovery and quantization. See [architecture](architecture.md), [distillation](distillation.md), [training plan](training.md). No long session launched. No need to spend the full allocation if a gate fails.

## Model and training facts

- Measured full-depth prototype: 162,181,760 parameters including 505,472-parameter miniature vision encoder. D512, rank128 tied factorized embedding, 65,536 output vocabulary, 12 blocks (8 causal depthwise convolution and 4 GQA blocks; 8 Q heads, 2 KV heads). Shared SwiGLU width256, routed SwiGLU width512. Flash top-1/10 experts; Pro top-2/15. Nested shared weights. Full intended vision/action budgets and final rank selection are still research. Existing prototype random initialization is not pretrained transfer.
- Text teachers: LFM2.5-350M (354,483,968 params) and 230M (229,693,184), mixture weights 0.8/0.2, temperature 2, cached top32 plus tail. Loss: 0.3 next-token CE + 0.7*4 sparse teacher cross-entropy; Flash/Pro .45/.55 plus .01 balancing loss. Vision teacher candidate LFM2.5-VL-450M; tokenizer mismatch handled through decoded sequence targets, not direct vocabulary logits.
- Hardware observed: two Tesla T4, 14.56 GiB usable per GPU, torch 2.11.0+cu130, CUDA 13.0. FP16 AMP initial scale128. DDP replicates model; do not treat aggregate VRAM as a single allocation. Limit measured allocated memory to 13 GiB per rank and inspect reserved memory too.
- Current validated baseline preference: sorted dispatch, canonical FP32 slot aggregation, original distillation loss, per-GPU microbatch16, sequence128, global batch32 = 4096 input tokens/update. Fused AdamW candidate gave +4.23% at batch8; batch16 fused-only not isolated. Test8 operational retry uses fused=True; shared config prototype.json still uses fused=False. **Align and revalidate exact chosen config before production.**

## Completed evidence

All terminal versions and source/log links in [one report per test](runs/README.md). Cancelled attempts intentionally excluded; original Git history intact.

| Test | Verified result | Decision / limitation |
|---|---|---|
| 1 | V4: 200 updates, 0 skips, 1037.51 tok/s, peak1.418 GiB, loss ~9.12 to ~2.73 | Stable four-layer toy pipeline; earlier overflow and unsupported maximum_ failures recorded |
| 2 | V1: sorted dispatch 9471.01 tok/s at B8 vs 8317.66 reference | Four-layer throughput only, 13.9–24% gain across batches |
| 3 | V3: 12 cases, best agreement 16.22%, best KL 2.90108 | Direct embedding compression alone inadequate; no recovery or full student transfer |
| 4 | V3: 40/40 updates (30 text,10 vision), peak3.1022 GiB, fresh-process step20 restore | Trainable 12-layer prototype; synthetic vision only, no held-out accuracy; cross-notebook restore not verified |
| 5 | V6: 3496.65 tok/s B8 sorted vs 3023.53 reference; zero observed FP32/FP16 output differences, FP32 gradient differences and routing disagreement | Use canonical stable dispatch; earlier numerical mismatch failures preserved |
| 6 | V5: 8 cases, 256 updates, 55.93s; best agreement 40% and KL1.212679 on 230M rank256 | Weighted SVD + recovery beat random initialization in every matched final KL/top1 comparison; 71–78% lower KL. 190 training/140 held-out tokens per teacher, frozen backbone, no transferred student checkpoint. Rank128 factors8,519,680 vs rank256 17,039,360 vs original67,108,864 (7.88x and 3.94x compression). Not 40% intelligence. |
| 7 | V2: 81/81 updates, nine configurations. B16 baseline6158.50 tok/s at8.0632 GiB; all optimizations6236.69 tok/s at9.0629 GiB | Peak +78.4% relative Test5 B8 is largely larger batch, not equal-batch speedup. Combined B16 only +1.27% over baseline and +1GiB; prefer original loss. Repeated 1536-token cache, six timed updates/case, not sustained real-data throughput. |
| 8 | V4 failed at cache preparation; V7 passed: 261 updates, 7.0759 GiB, 5487.61 resumed-phase tok/s | Standalone text smoke; production gate remains blocked |

## Latest terminal job

Test 8 V7 completed and passed operational smoke: [report](runs/test-08.md). Both ranks restored step20; 261 updates over 32,768 repeated FineWeb-Edu tokens. No active job observed at archive time. Exact source archived; output checkpoint listed, independent notebook restoration still pending. Do not launch long training. Next: actual compatible inherited initialization and production data/gate implementation.

## Repository state and blockers

Implemented and committed: modular `src/pixel2/{model,config,losses,data,checkpoint,train}.py`, `configs/pixel2/prototype.json`, `scripts/pixel2_readiness.py`, `experiments/pixel2/` standalone exact sources, chronological terminal reports, legacy Pixel1 retained. Shared trainer uses immutable teacher shards, strict state_dict load, DDP, finite-loss/gradient reduction, clip, AMP, checkpoint model/optimizer/scaler and per-rank RNG; data cursor derives from step. Shared readiness script runs two fresh processes. Pilot-only launcher `test8-readiness-pilot.py` pins older source commit and authored data; not validated as production. Unit tests currently mostly legacy; no new Pixel2 CPU CI verification yet.

Unfinished (do not infer completion from code presence):

1. Implement and verify fail-closed long-run authorization requiring real-data readiness report bound to source hashes, config, initialization, manifest, device/precision and resume identity. Previous attempted gate edit failed before commit; no gate.py persisted.
2. Prepare licensed, pinned, deduplicated real training/dev/test sources and disjoint splits. Build streaming chunked teacher-cache shards, estimate cache footprint, throughput incl teacher generation, disk, bandwidth and quota. Current data reader does not itself prove content dedup; no large production manifest or cache exists. Exact source revisions must be pinned. Do not loop tiny smoke dataset as if unique training corpus.
3. Implement actual compatible inherited student initialization and evaluate weighted-SVD rank128/192/256, transfer vs random budget-matched controls. Teacher 1024-wide factors not directly shape-compatible with student D512; transfer requires alignment, not merely copying tensors. No validated inherited checkpoint.
4. Improve durable checkpoint lifecycle and test fresh process and separate notebook recovery, data cursor, optimizer/AMP, checksums and time-based saving. Prove persistence outside temporary session storage. Add periodic validation, training schedule, disk/time budgets and failure handling. Final session cap <=7h40 training plus reserved validation/save time; current long-run trainer must not be treated as fail-closed until item1 complete.
5. Add CPU unit tests (causality, sorted/reference equivalence, sparse loss, manifest validation, checkpoint corruption/resume) and CI. Validate actual full-size GPU path using exact shared trainer, chosen batch/config and real production data, not standalone Test8 alone.
6. Run final 5-minute gate on pinned identical code/config/initialization/data pipeline, verify sustained throughput and checkpoint restoration. Compute expected token budget from measured end-to-end wall time, not cached microbenchmark. Only then authorize eight-hour session. Stop and repair failures rather than consuming hours blindly.
7. Finish multimodal/action modules, final vision encoder, mobile runtime, quantization and quality benchmarks in later sessions. No claimed benchmark parity, 64k context, inference speed or intelligence score.

## Next action

Test8 V7 terminal results archived. Complete the shared gate and production data/initialization path. Historical instruction (superseded by 2026-12-09 consolidation): use separate feature branches and PRs into `pixel-2-research-plan`, not `master`.

## Fused Tests 9–14 V1 — terminal results

All six stages executed in 51.95s internal time. [Reports](runs/README.md). Actual partial inherited checkpoint from 350M projection/FFNs and fitted mixers now exists in Kaggle, with 230M soft targets and 450M vision feature fitting. **Not validated production initialization.** Key failure of fidelity: inherited Pro top-1 agreement 1.04% versus random 32.81% after equal eight recovery updates despite lower coarse KL/CE. Joint six extra updates restore 32.81% agreement, but no equal-total-update control; CE regresses slightly. Convolution local errors remain large. Vision only synthetic feature fitting; no task evaluation. Next: diagnose argmax distribution, full KL and teacher accuracy, normalization/scale and layer rollout alignment, stronger matched controls on disjoint real data; verify checkpoint content and cross-notebook restore. Production data and fail-closed gate still pending. No eight-hour authorization.
