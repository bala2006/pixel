# Session 1 checkpoint persistence probe — 2026-12-07

## Dataset creation

A bounded Kaggle API probe ran as version 3 of the private notebook `sekhar826/pixel-2-session1-stream-readiness` (kernel ID 150326688). It created the requested private dataset `sekhar826/pixel-2-session1-checkpoints`, dataset ID 14140061. Kaggle MCP independently reports owner `sekhar826`, `is_private: true`, version 1 `Ready`, 96 bytes, containing only `README.md`.

The probe's notebook status is `ERROR`, but this was caused after the `kaggle datasets create` subprocess returned: the wrapper passed unsupported `flush=True` to `json.dumps` while printing the subprocess result. Dataset existence, privacy, version, and contents were then checked through Kaggle's dataset APIs. This proves creation of the destination only. It does not prove checkpoint upload or restore.

## Latest stream-readiness evidence

Notebook version 2 (`CANCEL_ACKNOWLEDGED` in the current Kaggle status API) emitted a `complete` event after 20 optimizer updates on the pinned FineWeb-Edu sample. The event reports an inherited initialization SHA-256 of `21f9a840dba3762ada0148c4272559e6eb9385733d5751465f7aa94e5767a39d`; the step-20 checkpoint SHA-256 is `d6c42fc0962011e3cf25d9922ff4c3e9b21beb3881f47881fa97363e9d4549c3`, 1,943,037,753 bytes. Update 20 reported cumulative throughput 3,389.44 tokens/s; peak allocated/reserved memory was 8.174/8.801 GiB. The run identity used per-GPU batch 16, sequence 128, teacher chunk 4, Top-128 plus aggregated tail, LR 2e-4, temperature 2, 0.8/0.2 teacher weights, and FP16 output head.

That checkpoint was an output artifact of the notebook, not a published dataset version. The run did not report held-out quality, a scheduler state, or an independent restore. The 20-update pilot is not a readiness pass; the current Kaggle cancellation status is preserved.

## Readiness status and next decision

The optimization sweep's short cached run favors the original optimized PyTorch loss with fused AdamW, per-GPU batch 16, Top-256 targets for better measured full-distribution KL, and the proven canonical sorted/boundary dispatch after output/gradient checks. FP16 output projection remains eligible only when the exact production path passes its equivalence gate. Keep library convolution and full FP32 sensitive reductions. Teacher chunk 4 is already exercised; online teacher compute and target sampling remain distinct costs.

Use the inherited initialization only as a candidate, not a validated default: Tests 12–14 show substantially lower coarse KL/CE but 1.04% initial teacher argmax agreement versus 32.81% for random on a very small split. A new disjoint held-out full-vocabulary comparison must diagnose this before authorization.

The dedicated private checkpoint dataset is ready for a real production-pipeline checkpoint. Still required: publish a complete checkpoint, verify a subsequent Kaggle dataset version and its privacy, retrieve it from a separate notebook, validate hashes and restore model/optimizer/scheduler/scaler/RNG/data position, perform additional updates, test corrupt/interrupted generations, and retain two verified generations. Until these pass alongside exact-path data, quality, stability, and source-bound gate checks, the eight-hour run stays fail-closed.
