# Session 1 streaming candidate — 2026-12-07

## Configuration selected for the next bounded exact-path smoke

The existing sweep supports per-GPU batch 16, teacher chunk 4, fused AdamW, the optimized PyTorch distillation loss, FP32 softmax/reductions, FP16 mixed precision, library convolution, and canonical sorted expert dispatch. Top-256 is the current target because it retained more teacher mass and improved the short held-out full-vocabulary KL over Top-128 at nearly the same cached throughput. Keep these as candidate settings until the online exact path is measured.

The output projection uses the FP16 autocast option only after its equivalence check. The trainer now encodes a token-count-based Warmup–Stable–Decay schedule (2.5M warmup tokens, stable through 225M, decay to 250M) so schedule progress resumes from global tokens. These horizon values are planning estimates and must be reconciled with sustained online throughput before the long run.

## Checkpoint destination and implementation

Kaggle dataset `sekhar826/pixel-2-session1-checkpoints` (ID 14140061) was created and independently checked through Kaggle APIs: private, version 1 Ready, starter README only. The dataset is empty of model checkpoints until the exact-path publish smoke succeeds.

The feature branch now contains immutable checkpoint generations, atomic manifest updates, SHA-256 verification, latest-two fallback, a publication snapshot, and tests for corruption, recovery, and two-generation retention. The online worker was updated to include model/optimizer/scheduler/scaler, optimizer/token progress, streaming cursor and pending data, per-rank RNG state, identity, metrics, and parent identity; it creates new immutable files and publishes the latest two generations every 900 seconds. Training progress must remain resumable if publication fails.

## Current readiness gates

The most recent successful online pilot (Kaggle notebook ID 150326688, version 2) emitted 20 completed updates and a 1.943 GB local output checkpoint. The Kaggle status API now reports that version as `CANCEL_ACKNOWLEDGED`; it did not publish to the durable dataset or verify an independent restore. Its limited 20-update output is not a production pass.

Tests 12–14 still show a mixed inherited-initialization signal: better coarse KL/CE, but only 1.04% initial argmax agreement versus 32.81% for random on 192 held-out positions. Do not treat this as a validated initialization. The next exact-path smoke must report separate Flash/Pro full-vocabulary KL, cross-entropy, agreement, ground-truth accuracy, prediction distribution, and expert routing on disjoint validation and test documents.

The next targeted Kaggle run must use the updated worker and inherited initialization, make a complete two-generation checkpoint, publish a private dataset version, and then pass retrieval/restoration from a separate notebook. The source now checks the pinned FineWeb-Edu license and tokenizer identity, but this check has not yet run. The fail-closed eight-hour gate remains closed until the real data, quality, checkpoint, restoration, and graceful-stop checks are observed.
