# Test 8 — Operational readiness

Only terminal executed attempts are recorded, in original version order.

## V4 — FAILED

[Exact source](../../../experiments/pixel2/test8-readiness.py) · [Logs](test8-v4/logs.json) · [Metadata](test8-v4/metadata.json) · [Results](test8-v4/results.json)

Teacher cache preparation failed at 60.135s: an in-place multiplication on an inference tensor outside InferenceMode. No student updates. Correction: out-of-place weighted addition inside inference mode and bounded chunked top-k teacher mixing; both teachers use separate GPUs. The retry remains an operational smoke, not the full real-data shared-code production gate.


## V7 — PASSED (operational text smoke only)

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test8-readiness?scriptVersionId=379513601) · [Exact source](../../../experiments/pixel2/test8-readiness-v7.py) · [Metadata](test8-v7/metadata.json) · [Raw logs](test8-v7/logs.json) · [Results](test8-v7/results.json) · [All 261 updates](test8-v7/metrics.csv)

![Repeated-cache loss](test8-v7/loss.svg)

Kaggle COMPLETE; script emitted passed at 254.810s internal elapsed (282.119s notebook log timestamp). Both teachers loaded and generated top-32 plus tail targets for 32,768 FineWeb-Edu token occurrences. Revisions captured in results. B16/rank, seq128, fused AdamW, FP16. 261 consecutive logged optimizer updates; 1,069,056 input token occurrences, repeated across the same 32,768-token cache (32.625 passes). First/last eight mean loss 7.9470/3.1937; no held-out evaluation. Peak allocated 7.0759 GiB max rank; AMP scale 128 throughout; finite preclip norms 0.4703–2.4391. Final resumed-phase throughput 5487.61 tok/s; whole-script throughput 4195.51 tok/s including setup/cache/restore/save. Different timing scope from Test 7. Both ranks restored at step20 and completed through 261. Outputs listed: checkpoint.pt, teacher-cache.pt, train_worker.py; binary contents, independent notebook restore and actual file sizes not verified. Teacher fallback causal convolution warning noted. Periodic checkpoint every 20 steps adds roughly 2.5–2.8s to the inter-update gap, not an isolated save timer. No production authorization: standalone randomly initialized model, repeated small real-text subset, no production dataset, no inherited weights, no vision validation, no shared exact-code gate. Cancelled attempts excluded.
