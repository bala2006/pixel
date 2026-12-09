# Pixel 2 — experiment results

One chronological report per experiment. Historical index; superseded for new attempts by [the canonical research index](../../../research/pixel2/README.md). Preserve every attempt including cancellations. Version gaps are intentional. Original source snapshots live in [experiments/pixel2](../../../experiments/pixel2). Machine-readable results, logs, charts and metrics remain linked within each report.

| Test | Latest verified outcome |
|---|---|
| [01 — Smoke](test-01.md) | V4: 200 updates passed |
| [02 — Throughput](test-02.md) | V1: 9471 tok/s, 4 layers |
| [03 — Compression](test-03.md) | V3: direct compression fidelity poor |
| [04 — Full depth](test-04.md) | V3: 40 updates, fresh-process checkpoint recovery |
| [05 — Dispatch](test-05.md) | V6: 3496.65 tok/s, exact output match on validation |
| [06 — Recovery](test-06.md) | V5: best agreement 40%, partial recovery |
| [07 — Optimization](test-07.md) | V2: 6236.69 tok/s, 81 updates |
| [08 — Readiness](test-08.md) | V7: 261 updates; operational smoke passed |

| [09 — Hidden representation alignment](test-09.md) | V1 executed; preliminary evidence |
| [10 — Mixer functional transfer](test-10.md) | V1 executed; preliminary evidence |
| [11 — FFN-to-MoE initialization](test-11.md) | V1 executed; preliminary evidence |
| [12 — Inherited vs random student](test-12.md) | V1 executed; preliminary evidence |
| [13 — Vision feature fitting](test-13.md) | V1 executed; preliminary evidence |
| [14 — Joint text and vision recovery](test-14.md) | V1 executed; preliminary evidence |

[Registry](registry.json) · [Protocol](PROTOCOL.md)

Live jobs are monitored on Kaggle, not stored in this archive.

## December 9 foundational recovery and revised production

[Detailed recovery report, execution logs, structured results, checkpoint hashes and production handoff](foundation-recovery-2026-12-09/README.md). Recovery V1–V6 completed, V7 deferred. Revised CE smoke worker passed operational checks but notebook exit/timeout is unresolved; no long-run authorization.

## December 9 CE production continuation

[Production V2 terminal report, actual checkpoint metrics, V3 operational fixes and active handoff](session1-ce-production-2026-12-09/README.md). V2 published step 10532 and then failed remote verification. V3 version 2 running at snapshot; no new checkpoint or first update verified. Earlier recovery report is historical.

## Latest verified outcomes

Balanced DDP V2 completed; see [evaluation summary](balanced-mixture-smoke/ddp-v2/evaluation-summary.json). Throughput V2 cancelled; see [current status](../../../STATUS.md). No restart authorized.
