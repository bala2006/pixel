# Test 6 — Functional compression recovery

Only completed and failed executions appear here, in version order.

## Notebook V5 — execution passed; partial functional recovery

[Exact source](../../../experiments/pixel2/test6-functional-compression.py) · [Metadata](test6-standalone-v5/metadata.json) · [Raw logs](test6-standalone-v5/logs.json) · [Full results](test6-standalone-v5/results.json) · [Eight cases](test6-standalone-v5/metrics.csv) · [256 updates](test6-standalone-v5/updates.csv)

![Final KL](test6-standalone-v5/kl.svg)

Two frozen LFM2.5 text teacher backbones; only tied embedding/head factors optimized. 190 training tokens and 140 held-out tokens per teacher; 32 updates per case, 8 cases, 55.925s internal elapsed. Rank 128: 8,519,680 factor parameters (7.88× compression of 67,108,864 original embedding parameters); rank 256: 17,039,360 (3.94×). Not full student transfer.

|Teacher|Rank|Method|Initial KL|Final KL|Initial agreement|Final agreement|Final CE|
|---|---:|---|---:|---:|---:|---:|---:|
|LiquidAI/LFM2.5-350M|128|weighted_svd|7.731167|3.513459|10.00%|22.14%|11.825660|
|LiquidAI/LFM2.5-350M|128|random_init|20.428194|12.225747|22.14%|18.57%|17.327289|
|LiquidAI/LFM2.5-350M|256|weighted_svd|3.467968|2.638738|26.43%|33.57%|11.278385|
|LiquidAI/LFM2.5-350M|256|random_init|18.776069|11.836505|24.29%|18.57%|18.443446|
|LiquidAI/LFM2.5-230M|128|weighted_svd|3.083173|1.930641|18.57%|23.57%|7.958788|
|LiquidAI/LFM2.5-230M|128|random_init|8.637440|6.954567|4.29%|7.86%|11.221570|
|LiquidAI/LFM2.5-230M|256|weighted_svd|1.847145|1.212679|22.86%|40.00%|7.877360|
|LiquidAI/LFM2.5-230M|256|random_init|8.211521|5.292816|2.14%|23.57%|10.453601|

Weighted SVD beats random initialization in all matched final KL and top-1 comparisons, with 71–78% lower final KL. Rank 256 has better final fidelity than rank 128 for both teachers. Best observed agreement 40%, KL 1.212679 (230M, rank 256). This is not 40% of teacher intelligence; the metric is matching teacher argmax over 140 held-out tokens. Single seed, tiny authored corpus, frozen teacher backbone, no trained Pixel student, no transferable weight checkpoint in listed outputs. Next: larger diverse held-out data and a budget-matched rank sweep (128/192/256), then genuine student initialization and end-to-end distillation ablation. Do not authorize production training solely on this pilot.
