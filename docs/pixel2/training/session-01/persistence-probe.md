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


## Follow-up: production smoke submission blocked

At 2026-12-07 20:24 UTC, Kaggle reports 5,629.605 seconds used, zero reserved, and 108,000 seconds available until the 2026-12-12 refresh. The listed prior Pixel 2 runs (Test 8, Tests 9–14, Optimization Sweep, and Test 7/6) report `COMPLETE`. The latest stream-readiness notebook version is saved but its session status and output log are empty. No notebook is confirmed running.

Before smoke submission, source review found that the worker deleted the update loss tensor before reading it for metrics. Fixed by caching scalar loss and gradient values before deletion in commit `827487fca044a6dab27c43e7ae737c1dcf4c631a`. The exact dual-T4 production smoke was then submitted through Kaggle MCP and rejected before launch with `Maximum batch GPU session count of 2 reached`. The saved readiness notebook therefore has no new smoke output. No fallback or unrelated notebook was started.

Dataset `sekhar826/pixel-2-session1-checkpoints` remains private, version 1 Ready, 96 bytes, README only. Checkpoint publication, independent download/restore, production smoke, and eight-hour authorization remain pending. Retry only the exact production smoke after Kaggle's session cap permits it.


## Exact smoke notebook preparation

The initial attempt to QuickSave raw script text as a notebook became version 6 and failed Kaggle's nbconvert step because the source was not notebook JSON. This consumed no GPU quota. Re-encoded the same exact production smoke as valid nbformat 4 notebook JSON and QuickSaved version 7; Kaggle reports version 7 `COMPLETE`, with no cell execution and no quota change. The notebook pins source revision `827487fca044a6dab27c43e7ae737c1dcf4c631a`, the inherited Tests 9–14 output, dual T4, the exact production worker, three optimizer steps, and test-mode private checkpoint publication.

Two subsequent SaveAndRunAll submissions of this exact notebook were rejected before launch with `Maximum batch GPU session count of 2 reached`. Kaggle quota remains 5,629.605/108,000 seconds used and 0 reserved. No current Pixel 2 job is confirmed running; version 7 is prepared but has not executed. Do not start an interactive idle session or unrelated job. Resume with SaveAndRunAll once Kaggle accepts a GPU batch session.


## Version 8 continuation procedure

Updated the valid production notebook source to version 8. It now explicitly sets `PYTHONPATH` for the `torchrun` child workers (version 7 omitted it), runs the exact production smoke and private checkpoint publish, downloads the published dataset into a clean directory, verifies both checkpoint generations and checksums, tests fallback after corrupting a copied latest generation, then starts a separate `torchrun` process from the retrieved dataset with `--resume` and requires one additional update from the persisted global step. This combines the required publication and independent restore checks in one bounded Kaggle run and avoids launching a second GPU job.

The SaveAndRunAll submission for version 8 was rejected before launch with `Maximum batch GPU session count of 2 reached`. Kaggle still reports zero reserved GPU seconds; no smoke, publication, or restore has executed. Version 8 is saved as the exact next runnable notebook. Retry SaveAndRunAll only after Kaggle accepts a GPU batch session, then monitor its JSON log, verify the new private dataset version through Kaggle MCP, and proceed to the remaining quality/readiness gate before any eight-hour session.


## Version 9 session state — 2026-12-08

Kaggle accepted SaveAndRunAll and created notebook version 9; the notebook output URL references session ID `379683266`. Repeated session-status queries return an empty object, the session log and file listing are empty, and the quota remains `5663.996s used / 0s reserved`. Requests for `pixel2-smoke/smoke-results.json` and `__results__.html` return signed URLs that currently respond 404. The private checkpoint dataset remains version 1 at 96 bytes.

This is an accepted notebook version with execution **unconfirmed**; it is not evidence of a running or completed smoke. Do not submit another copy while session 379683266 is unresolved. Next, use Kaggle's available session/output APIs to establish whether the session is queued, running, or failed; only retry if it has definitively ended without running. No readiness gate or eight-hour session has passed.


## 20-minute session watch — 2026-12-08

A read-only 20-poll watch for Kaggle session `379683266` completed without any status change: `get_notebook_session_status(v9)` remained empty, session logs and file listings stayed empty, and GPU quota stayed at `5663.996s used / 0s reserved`. The checkpoint dataset remained private version 1 with 96 bytes. These results do not prove either a running job or a failed job. No cancellation or duplicate submission was issued.

Continuation blocker: the Kaggle connector does not expose whether this accepted session is queued, running, or failed, and the named `@dev-6b16a25a687881918cbcfd7cf1887fcd` executor is not available in the active tool roster. Resume by resolving the existing session in an authorized Kaggle session interface; if it definitively failed without execution, retry the saved version 8 smoke once. Do not start the eight-hour job until smoke and independent restoration pass.
