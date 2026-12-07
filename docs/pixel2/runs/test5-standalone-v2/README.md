# Test 5 standalone V2 — CANCELLED

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test5-full-depth-throughput), ID 150311865 version 2. [Corrected source](../../experiments/test5-full-depth-throughput-v2.py) · [V1 failure](../test5-standalone-v1/README.md).

V1 failed the initial FP16 output equivalence check on both ranks before any benchmark. The original maximum discrepancy was not logged. Hypothesis: accumulation rounding/order differences propagate across 12 layers and change routing. V2 uses stable expert sorting, FP32 weighted accumulation for both baseline and optimized path, and unique-slot index_copy followed by reduction for the optimized path. FP16 gate retains rtol/atol .02, FP32 gate rtol/atol .0001, FP32 gradient gate rtol .01/atol .0001. Logs per-layer dispatch error and routing agreement before the output assertion. Both benchmark paths changed, so compare V2 matched configurations, not direct V1 speedups. Requested dual T4, 600s cap; 8 cases and 72 training updates after preflight. Runtime verification pending. Test 6 V2 remains independent and was not cancelled.

Status at submission: {}.

Final lifecycle status: CANCEL_ACKNOWLEDGED; logs empty. Superseded by [V3](../test5-standalone-v3/README.md) with unchanged code.
