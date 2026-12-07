# Test 1 — Numerical stability and smoke training

Completed and failed executions only, in chronological version order. Gaps in version numbers are intentional. Original numeric evidence is linked below.

## Smoke V1 — FAILED

Historical handoff reports failure at update 7 from non-finite gradients. No complete original log or exact V1 source has been recovered. The next version added gradient clipping/AMP safeguards. See [historical handoff](../kaggle-status.md).


---

## Smoke V2 — FAILED

Observed error: `AttributeError: 'Tensor' object has no attribute 'maximum_'`. Exact [source](../../../experiments/pixel2/smoke-v2.py) and [historical handoff](../kaggle-status.md). Original full logs not recovered. V3 replaced the unsupported operation with a valid reduction.


---

## Smoke V4 — PASS

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-distillation-smoke-01?scriptVersionId=379469570) · [Exact source](../../../experiments/pixel2/smoke-v3.py) · [Metadata](smoke-v4/metadata.json) · [All logs](smoke-v4/logs.json) · [Structured result](smoke-v4/results.json) · [200 updates CSV](smoke-v4/metrics.csv)

![Measured loss](smoke-v4/loss.svg)

| Metric | Result |
|---|---:|
| Successful updates | 200/200 |
| Skipped overflows | 0 |
| Peak allocated VRAM (max rank) | 1.41766 GiB |
| Input token occurrences/s | 1037.505 |
| Student training | 49.35 s |
| Pro text prototype | 59,878,912 parameters |
| Checkpoint restore | Both ranks at update 100 |

First 12 mean Flash/Pro losses 7.8140/7.8024; final 12 means 2.6333/2.6328. AMP scale remained 128. Random initialization, two text teachers, repeated examples: no quality/retention conclusion. The checkpoint was deleted by the original pilot after successful in-process reload; fresh-process recovery not tested. Output names are recorded, binary artifacts remain on Kaggle where available.
