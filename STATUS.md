# Pixel — current verified status

Snapshot: 2026-12-09 IST. Canonical branch `master`. **Kaggle throughput benchmark V2 is CANCEL_ACKNOWLEDGED; keep it stopped until the owner authorizes restart.**

| Item | Verified state |
|---|---|
| Production CE V3 | ERROR; quality regression, prolonged shutdown |
| Durable parent | step 11886, private dataset version 3, SHA-256 `2b25421bccdfdc91e426d6f73cc82c8a03db7284b3e485ceb2f8541156bde952` |
| Balanced DDP smoke V2 | COMPLETE, 100 updates, 261398 supervised tokens, 3840.856 t/s, retention passed, both ranks clean exit |
| Smoke-only checkpoint | step 11986, local SHA-256 `0590fb9db3ac1767864ca941d114730c262dba422e8e62ceb502a0127c6a3ea5`; not promoted |
| Throughput V1 versions 1–3 | cancelled by user while queued, no measured result |
| Throughput V1 version 4 | ERROR, parent mount absent, no timed cases |
| Throughput V2 version 1 | cancelled by user while queued; fallback code unvalidated |
| Unified cursor replay CPU | PASS, workflow 48266628762, candidate e6a1ea22b8f1; exact domain restore and mutation isolation; GPU parity pending |
| Consolidated lab | V2 COMPLETE, 18 cases, all 5 parity trials pass; B24 repeat 7965.945 vs baseline 3956.840 supervised t/s, but peak reserved 14.285 GiB exceeds gate. B32 8740.687 unsafe; qualification INCONCLUSIVE; no candidate checkpoint. [V2 evidence](research/pixel2/runs/optimization-lab/v2/README.md) |
| Qualification | V13 COMPLETE; next-update model/optimizer/etc exact except cursor digest; actual rank exit codes [0,0] on quality arm. Half-LR QA retention FAIL, step11942 verified diagnostic checkpoint. Sustained training NOT_RUN. [V13](research/pixel2/runs/qualification/v13/README.md) |
| 15-minute durability | V13 four FULL_BYTES_VERIFIED releases at 113.304, 207.098, 258.592 and 932.263s; max interval 673.671s; new diagnostic step11942 private dataset v4. Exact cursor replay and sustained cadence pending. |
| Production readiness | Guarded foundation V1 submitted as Kaggle version14; provider status not yet reported; initial QA and exact recovery gates mandatory, fail closed. [Guarded foundation V1](research/pixel2/runs/guarded-foundation/v1/README.md) |
| Repository migration | shared bounded prepared-data candidate implemented; CPU CI and GPU parity status tracked separately; full streaming integration pending |

[Balanced results](docs/pixel2/runs/balanced-mixture-smoke/ddp-v2/evaluation-summary.json) · [Throughput attempts](docs/pixel2/runs/throughput-benchmark/README.md) · [Historical handoff](docs/pixel2/HANDOFF.md) · [Research register](research/pixel2/registry.json).

This file is the current status index. Older snapshots are historical, not live state. Recheck provider status/quota before any authorized launch.

Pre-V11 archive audit: [evidence inventory and explicit gaps](research/pixel2/archive/pre-v11/README.md). Active V11 excluded from the completed-run audit.

Guarded foundation V1 preregistered. Source: a19480d402be5adbc2044ead6240aad4074abe45. Rejected V11–V13 lineages remain diagnostic only. Eight-hour wall-clock budget includes initialization, evaluation, checkpoint publication and verification; not eight uninterrupted optimizer hours.
