# Test 11 — FFN-to-MoE initialization

## V1 — executed; preliminary evidence

One fused notebook V1, execution COMPLETE; script elapsed 51.9486455s. This stage executed; scientific success is not implied. Calibration 12 documents ×48 tokens, held-out 4 documents ×48 tokens; single seed. See [raw logs](tests9-14-v1/logs.json), [metadata](tests9-14-v1/metadata.json), [structured stage events](tests9-14-v1/results.json), [exact source](../../../experiments/pixel2/tests9-14-transfer.py). [Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-tests9-14-transfer).

All 12 FFNs improved; mean normalized error random 1.906305, projected 0.815407, recovered 0.691741 (63.71% lower than random). 4608 source neurons assigned per target layer (55,296 placements including reused source layers), but sparse gates activate only selected experts; not all source neurons participate on each token. Actual projected 350M dense weights transferred, not 230M weights. No routing utilization or larger validation.

No production authorization. Checkpoints listed by Kaggle (`inherited-init.pt`, `recovered-pilot.pt`); contents and separate-notebook restore not verified.
