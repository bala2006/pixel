# Optimization sweep V1 — FAILED after partial measurements

Kaggle terminal ERROR. Both ranks failed at top32 case due to sparse-target slicing along sequence axis: `RuntimeError: The size of tensor a (32) must match the size of tensor b (128) at non-singleton dimension 1`. The corrected V2 was submitted. [Exact V1 source](https://github.com/bala2006/pixel/blob/10ecfc760809866eb574e2139429ce90be761841/experiments/pixel2/optimization-sweep.py). These are transcribed observed rank0 log results, not full raw log archive; historical version-label retrieval failed after retry submission. V1 output listed both per-rank reports but content not retrieved.

| Teacher chunk | Rank0 tokens/s | Peak allocated GiB |
|---|---:|---:|
|2|5822.88|1.416|
|4|9407.37|1.729|
|4 in-place|9411.42|1.604|
|8|9745.06|2.354|
|16|9646.49|3.103|

In-place mixing exact observed equality. Direct teacher-shaped convolution proxy 0.1324ms vs library 0.0762ms; retain library. Individual tokenization 57.22ms vs batched 92.39ms; blocking H2D 0.105ms vs pinned 0.123ms (setup excluded). Four separate collectives 0.310ms vs packed 0.074ms (dependency-separated checks cannot be fused). Sparse top32/64/128/256/512 mass 15.32/18.44/22.40/27.41/33.66% on 512 tokens; held-out mass 14.40/17.60/21.70/26.94/33.54%. Tail is lumped, not discarded.

| Forward configuration | Median ms | Max abs difference | Argmax agreement |
|---|---:|---:|---:|
| baseline |68.9533|0|100%|
| FP16 head |66.1649|0.001442|100%|
| reference route |94.6199|0|100%|
| boundary route |65.0564|0|100%|
| direct conv |65.5800|0.005015|99.6094%|

Direct loss 22.4319ms vs library 14.2962ms; identical observed scalar, gradient relative L2 3.57e-9. Reject direct loss as performance optimization in this workload. Combined path nevertheless selected it on correctness only; V1 baseline 6758.44 tok/s, 7.0799 allocated/7.3320 reserved GiB vs combined 6163.33, 8.0865/8.5977; foreach 6094.52, 8.0852/8.5977. Held-out Pro full KL after six updates 1.250294/1.250295/1.250293, CE 8.204910/8.204836/8.204782, teacher argmax agreement 2.6367%, label accuracy 3.9551% for all three. Cached student benchmark excludes teacher inference and preprocessing. No completed ranking, top-k or batch sweep, no production authorization. V2 should gate direct loss on speed as well as equivalence; current V2 source fixes slicing only.
