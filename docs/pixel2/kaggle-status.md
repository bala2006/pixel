# Kaggle experiment state — 2026-12-07

Notebook title: Pixel 2 Distillation Smoke 01. Private Kaggle notebook, kernel ID 150293647. Versions 1 and 2 of the same notebook; exact V2 source archived at experiments/smoke-v2.py. No private output URLs or credentials saved.

## V1: ERROR (observed)
Dual T4s allocated, 15,636,037,632 bytes each, compute capability 7.5; torch 2.11.0+cu130, CUDA 13.0. 350M teacher loaded (354,483,968 params, 16.55s incl load + tiny inference); 230M loaded (229,693,184 params, 5.62s); shared vocabulary 65536, matching token-to-ID maps. Cache 1536 tokens, top32 at temperature 2, teacher mixture 0.8/0.2. Teacher peak allocation reported 0.826 GiB (cumulative peak). Missing causal_conv1d optimized dependency, reference implementation used. DDP started both ranks. Four-layer text-only randomly initialized prototype, 12 authored examples repeated. No vision, real corpus, weight transfer, or full architecture.

| Step | Flash loss | Pro loss | grad norm (preclip) |
|---|---:|---:|---:|
| 1 | 154.2492 | 154.2279 | 31.4454 |
| 2 | 145.8097 | 145.6909 | 36.9409 |
| 3 | 133.7092 | 133.2355 | 38.0197 |
| 4 | 123.8879 | 123.0642 | 40.5309 |
| 5 | 110.6179 | 109.6213 | 36.5497 |
| 6 | 97.0311 | 96.0456 | 44.7920 |

Step 7: both ranks AssertionError: Nonfinite gradient, pilot_worker.py line 106. Approximately 66s to error report, no OOM reported. Likely default AMP scale and oversized tied embedding initialization; not proven root causes. Loss drop on repeated tiny data proves signal flows only, no accuracy conclusion. Checkpoint stage not reached.

## V2: ERROR (latest status rechecked during GitHub handoff)
Changes: embedding normal std=.02, Xavier up projection, FP32 tied output projection, GradScaler init=128, growth_interval=1000, overflow handling, 200 attempts, checkpoint reload all ranks at attempt 100. Both real text teachers loaded again (16.49s and 5.45s), cache generated 1536 tokens. Both ranks failed with:
    AttributeError: 'Tensor' object has no attribute 'maximum_'. Did you mean: 'maximum'?
No completed V2 optimizer update or checkpoint verification reported. This is a code bug in the new explicit overflow scan, not evidence the numerical stability fix failed.

## Next change (not applied or tested as of snapshot)
Replace invalid line:
    bad.maximum_((~torch.isfinite(param.grad).all()).to(torch.int32))
with:
    bad = torch.maximum(bad, (~torch.isfinite(param.grad).all()).to(torch.int32))
or use a single device-side foreach norm/nonfinite check and all-reduce. Ensure GradScaler state remains consistent across ranks, skips do not count as updates, check nonfinite loss and parameters, test finite norm, prevent endless overflow, and do not call optimizer on a skipped step. Avoid per-parameter GPU reductions in production; profile. Verify output projection initialization and report actual loss components separately.

Rerun bounded V3, 200 attempts or time budget, all ranks checkpoint restore and continue. Then fresh-process resume, full 12-layer student with real transferred initialization and calibration, vision teacher, representative data, batch/sequence tuning, quality/retention test. Verify production code in repo and run CPU unit tests, then Kaggle full-size gate.

## Remaining gaps
- Archived pilot does not implement final GQA, 8/4 hybrid, actual compressed teacher weights, vision, native action head, production expert kernels, real tokenizer validation beyond vocab mapping, or true persistent fresh-process recovery.
- V2 only checkpoints weights, optimizer, scaler and counters; full checkpoint also needs RNG, scheduler, dataset cursor, provenance, rank state and durable storage.
- No measured final throughput, memory, accuracy, Android deployment, or INT4 evaluation. No overnight run launched.
- Notebook source is a research snapshot, not wired into current Pixel 1.x package. Keep default branch untouched.

## V3: submitted (2026-12-07)
Archived exact script: experiments/smoke-v3.py (commit c7630bf16b0773476be2c7287251db49fdf35641). Replaced unsupported maximum_ with stacked scalar nonfinite flags and amax, preserving cross-rank MAX reduction and AMP skip gate. Added T4 identity and overflow-operation preflight before teacher loading. Same private Kaggle notebook kernel 150293647, version 3; NvidiaTeslaT4, internet on, 600-second session cap, internal pilot deadline 480 seconds. No full training authorized by this experiment. Pre-submit quota 140.052 seconds used out of 108000 seconds. Latest API snapshot: {}. Output snapshot: {
  "log": ""
}. Empty status or logs are not a pass. Validate 195+ successful updates, checkpoint reload and continued training, finite losses and gradients, peak memory and throughput before proceeding. This still tests only two text teachers and a four-layer prototype on authored examples; not production quality or full three-teacher distillation.
