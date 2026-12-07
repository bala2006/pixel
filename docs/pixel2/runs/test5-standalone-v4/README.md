# Test 5 standalone V4 — FAILED

[Source](../../experiments/test5-full-depth-throughput-v2.py) · [Structured diagnostic events](results.json) · [All 96 layer/rank/precision records](diagnostics.csv).

FP32 passed (1.3113e-6 max logit difference); AMP failed (0.0345102 max logit difference, original tolerance 0.02). Flash routing and dispatch outputs identical at every layer. Pro FP16 route slot agreement first fell below 1 at zero-based layer 5 and later divergence increased. Both ranks identical diagnostics. No gradient gate or throughput benchmark reached. Canonical aggregation difference is a plausible cause, not proven until retry. Both versions' reference/optimized paths use different arithmetic ordering in V4. V5 unifies aggregation. Historical full raw log retrieval by version label failed after retry; all previously observed numerical stage events are recorded, not a fabricated raw log.
