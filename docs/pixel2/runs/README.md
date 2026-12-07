# Pixel 2 — experiment results

One chronological report per experiment. Only failed or completed executions are recorded. Version gaps are intentional. Original source snapshots live in [experiments/pixel2](../../../experiments/pixel2). Machine-readable results, logs, charts and metrics remain linked within each report.

| Test | Latest verified outcome |
|---|---|
| [01 — Smoke](test-01.md) | V4: 200 updates passed |
| [02 — Throughput](test-02.md) | V1: 9471 tok/s, 4 layers |
| [03 — Compression](test-03.md) | V3: direct compression fidelity poor |
| [04 — Full depth](test-04.md) | V3: 40 updates, fresh-process checkpoint recovery |
| [05 — Dispatch](test-05.md) | V6: 3496.65 tok/s, exact output match on validation |
| [06 — Recovery](test-06.md) | V5: best agreement 40%, partial recovery |
| [07 — Optimization](test-07.md) | V2: 6236.69 tok/s, 81 updates |
| [08 — Readiness](test-08.md) | V4: cache preparation failed; no student updates |

[Registry](registry.json) · [Protocol](PROTOCOL.md)

Live jobs are monitored on Kaggle, not stored in this archive.
