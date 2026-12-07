# Test 8 — Operational readiness

Only terminal executed attempts are recorded, in original version order.

## V4 — FAILED

[Exact source](../../../experiments/pixel2/test8-readiness.py) · [Logs](test8-v4/logs.json) · [Metadata](test8-v4/metadata.json) · [Results](test8-v4/results.json)

Teacher cache preparation failed at 60.135s: an in-place multiplication on an inference tensor outside InferenceMode. No student updates. Correction: out-of-place weighted addition inside inference mode and bounded chunked top-k teacher mixing; both teachers use separate GPUs. The retry remains an operational smoke, not the full real-data shared-code production gate.
