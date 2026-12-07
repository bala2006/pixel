# Test 5 — Full-depth dispatch optimization

Completed and failed executions only, in chronological version order. Gaps in version numbers are intentional.

## Test 5 standalone V1 — FAILED

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test5-full-depth-throughput) · [Source](../../../experiments/pixel2/test5-full-depth-throughput.py) · [Logs](test5-standalone-v1/logs.json) · [Metadata](test5-standalone-v1/metadata.json) · [Results](test5-standalone-v1/results.json)

Hardware, preflight and teacher cache succeeded. Both DDP ranks failed the initial torch.allclose check at rtol=.02 and atol=.02 comparing reference and sorted expert dispatch. The actual max difference was not logged before assertion. No timed benchmark configurations ran. The cause is not yet established; inspect layerwise discrepancies, FP16 rounding and routing divergence against FP32 reference before changing tolerance. No retry launched.


---

## Test 5 standalone V4 — FAILED

[Source](../../../experiments/pixel2/test5-full-depth-throughput-v2.py) · [Structured diagnostic events](test5-standalone-v4/results.json) · [All 96 layer/rank/precision records](test5-standalone-v4/diagnostics.csv).

FP32 passed (1.3113e-6 max logit difference); AMP failed (0.0345102 max logit difference, original tolerance 0.02). Flash routing and dispatch outputs identical at every layer. Pro FP16 route slot agreement first fell below 1 at zero-based layer 5 and later divergence increased. Both ranks identical diagnostics. No gradient gate or throughput benchmark reached. Canonical aggregation difference is a plausible cause, not proven until retry. Both versions' reference/optimized paths use different arithmetic ordering in V4. V5 unifies aggregation. Historical full raw log retrieval by version label failed after retry; all previously observed numerical stage events are recorded, not a fabricated raw log.


---

## Notebook V6 — PASSED

[Exact source](../../../experiments/pixel2/test5-full-depth-throughput-v3.py) · [Metadata](test5-standalone-v6/metadata.json) · [Raw logs](test5-standalone-v6/logs.json) · [Structured results](test5-standalone-v6/results.json) · [All eight cases](test5-standalone-v6/metrics.csv)

![Throughput](test5-standalone-v6/throughput.svg)

| Batch per GPU | Reference tok/s | Sorted tok/s | Improvement | Sorted peak GiB |
|---:|---:|---:|---:|---:|
|1|415.62|456.20|9.77%|3.0961|
|2|820.00|928.32|13.21%|3.3840|
|4|1585.59|1836.98|15.85%|4.0508|
|8|3023.53|3496.65|15.65%|5.3988|

FP32 and FP16 maximum output differences zero; 100% route agreement; FP32 gradient maximum difference zero on both ranks, all gradient keys matched. All eight configurations completed, 3 warmups and 6 timed updates each, FP16 AMP scale 128. Paired loss and gradient norms match. Final notebook log at 148.64s. Highest sorted throughput 3496.65 input token occurrences/s. Prefer sorted dispatch for subsequent development benchmarks. Baseline and optimized paths both use canonical FP32 slot aggregation. Small repeated 128-token text cache, no vision timing, no held-out model quality or Android inference claims. The exact implementation has passed these preflight inputs, not arbitrary trained models or sequences.
