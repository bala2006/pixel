# Training schedule and quality gates

> **Current scope amendment (2026-12-09):** [Research-paper readiness](research-paper-readiness.md) is a mandatory completion requirement. The [latest production handoff](runs/session1-ce-production-2026-12-09/README.md) supersedes historical session sequencing: finish Session 1 text foundation, Session 2 broaden math/science/code/reasoning, Session 3 target remaining capabilities. Budget controlled comparisons and final independent evaluation within authorized compute; record unsupported claims rather than exceeding quota or claiming results. Active V3 remains unchanged. Any prospective gates in this file do not retroactively imply that V3 passed a separate smoke test.

## Budget and hardware
Kaggle account observed 30h GPU and 20h TPU unused before V1, refresh 2026-12-12 00:00 UTC. Actual dual Tesla T4 assignment (each 15,636,037,632 bytes = 14.56 GiB usable; compute capability 7.5), CUDA 13.0, torch 2.11.0+cu130. T4 FP16 tensor cores, no native BF16. Peak combined nominal FP16 130 TFLOPS. 24h planned in 3x8h sessions, not continuous; quota accounting/availability may change. Recheck before each session. DDP replicates model per GPU; 29.12 GiB aggregate is not a single memory pool.

Full Pro ~198M AdamW FP32 weight+gradient+two moments ~2.95 GiB per rank before casts, DDP buckets, activations and teachers. Preliminary 9.25–13.25 GiB/rank with all teachers, not measured. Aim peak <=13 GiB/rank, tune microbatch and sharding. Start small and profile.

Approx compute-only model: training Flash 34M and Pro 43M active => 6*(34+43)M=462M FLOP/token; both text teachers forward ~2*(350+230)M=1.16B additional; total ~1.622B FLOP/token => ~80K t/s at peak, ~12K t/s at assumed 15% utilization. Simplified formula misses attention and actual output projection/mixer/routing/communication; no actual throughput forecast until full model benchmark. Teacher cache isn't free. Use wall-clock unique input tokens/sec, separate warmup, actual optimizer updates and both model outputs.

## Before consuming full sessions
Prepare pinned licensed datasets, teacher revisions, calibration / train / dev / test splits, exact tokenizer, reproducible configs, data checks, hardware tests and persistent checkpoint destination. Avoid evaluation leakage, dedup, protect privacy, split Android trajectories by app/layout/task. Prepare teacher cache in chunks, confirm quota/disk. Benchmarks and parent scores must be reproduced with same evaluation settings; developer-reported values only reference.

## Mandatory 5–10 minute gate before EACH 8h session
1. Actual two GPUs, CUDA/NCCL, deps and available storage; short FP16/DDP sanity, compare fallback kernels.
2. Real full-size model, exact data mixture/teacher path, real optimizer forward/backward. Check finite loss/gradients, scaler, skip count, clipping, routing usage and throughput. Use controlled overfit check plus held-out data; decreasing toy loss is not proof of general intelligence.
3. Peak VRAM with actual planned sequence/microbatch, teacher and activation allocations. Test causal behavior, token counts, mixed precision, distinct rank data, eval immutability.
4. Checkpoint stop/restart from fresh process including weights, optimizer, scheduler, scaler, all RNGs/rank dataset cursor, routes, config and step; verify continued optimizer updates. Verify persistent destination and checksum; in-session reload is only partial proof.
5. Test failure handling and bounded deadline. Fix and repeat any failures. Do not proceed on warnings/errors affecting correctness.
6. Pilot must include vision path for multimodal session, INT4 path for quantization session. Full training requires both teacher baselines and initial student validation.

## Three sessions
| Session | Goal | Deliverable |
|---|---|---|
| 1 (8h) | Text teacher calibration, structured compression/inherited initialization, progressive sparsity, 350M/230M KD, shared Flash/Pro joint recovery | Text checkpoint, matched teacher/student validation and retention gaps |
| 2 (8h) | 450M vision KD, compact vision encoder/projector alignment, text replay, native actions, tool schemas, Android grounding and trajectories | Multimodal checkpoint, vision and text regression tests |
| 3 (8h) | Target weaknesses, on-policy agent training/recovery/verification, adaptive compute, INT4 functional/QAT tuning | Quantized exports, full evaluation and phone performance report |

Time allocations adapt to learning curves; recovery may require additional sessions. First session is compression/distillation recovery, not random-from-scratch pretraining. Do not pretend 1–2B tokens guarantee full teacher retention. Reserve final 15–20 minutes for validation and persistent save, checkpoint every 15–20 minutes; enforce soft deadline <=7h40 before platform kill. Save atomic checksummed versions with full state, verify access in next notebook. Use separate CPU preparation when possible. Use real data, not toy repeated examples for production.

## Data and evaluation
Text: curated education, code, math, Android/Kotlin docs, instruction and tools; vision: screenshots, OCR, grounding, diverse resolutions; agent trajectories: success, mistakes, recovery, completion and consent; use verified examples and proper licenses. AndroidControl, AndroidWorld, ScreenSpot as relevant; held-out splits, never train on benchmark test labels. General evaluations IFEval, IFBench, Multi-IF, BFCL v3/v4, MMLU-Pro, GPQA, tau2-bench. Vision RefCOCO, MMBench, OCRBench, Android UI task grounding. Native Android full task success, invalid action rate, intervention rate, action count, latency, energy, RAM.

Reference scores from earlier discussion (published figures, reproduce before using as authoritative comparison):
| Benchmark | 350M | 230M | VL-450M |
|---|---:|---:|---:|
| IFEval | 76.96 | 71.71 | 61.16 |
| IFBench | 40.69 | 38.40 | n/a |
| Multi-IF | 44.92 | n/a | 34.63 |
| BFCL v3 | 44.11 | 43.26 | n/a |
| BFCL v4 | 21.86 | 21.03 | 21.08 |
| MMLU-Pro | 20.01 | 20.25 | 19.32 |
| GPQA | 30.64 | 25.41 | 25.66 |
| tau2 Telecom | 18.86 | 5.26 | n/a |
| RefCOCO-M | n/a | n/a | 81.28 |
| MMBench | n/a | n/a | 60.91 |
| OCRBench /1000 | n/a | n/a | 684 |

Aspirational retention: Flash >=95%, Pro >=98% normalized above baseline across valid domains, report worst-domain and confidence intervals. INT4 degradation targets <=2pp Flash/<=1pp Pro, not guarantees. Seek strongest teacher parity and outperform teachers on independent Android-specific tests. Include dense matched-compute control, compressed dense teacher baseline, routing ablation, single vs multi teacher, low-rank rank sweep, and quantization comparison. Prefer real on-device batch-1 p50/p95 action latency and task success. No Pixel quality benchmark yet.
