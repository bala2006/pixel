# Smoke V4 — PASS

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-distillation-smoke-01?scriptVersionId=379469570) · [Exact source](../../experiments/smoke-v3.py) · [Metadata](metadata.json) · [All logs](logs.json) · [Structured result](results.json) · [200 updates CSV](metrics.csv)

![Measured loss](loss.svg)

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
