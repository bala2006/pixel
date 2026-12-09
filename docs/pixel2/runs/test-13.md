# Test 13 — Vision feature fitting

## V1 — executed; preliminary evidence

One fused notebook V1, execution COMPLETE; script elapsed 51.9486455s. This stage executed; scientific success is not implied. Calibration 12 documents ×48 tokens, held-out 4 documents ×48 tokens; single seed. See [raw logs](tests9-14-v1/logs.json), [metadata](tests9-14-v1/metadata.json), [structured stage events](tests9-14-v1/results.json), [exact source](../../../experiments/pixel2/tests9-14-transfer.py). [Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-tests9-14-transfer).

Six feature fitting updates, 8 synthetic training images and 4 held-out positions of same color families. Normalized feature error 1.001714→0.402121 (59.86% reduction). Projected image-conditioned language embedding difference, not direct vision encoder weight transfer or visual task accuracy. Cross-teacher basis alignment unverified.

No production authorization. Checkpoints listed by Kaggle (`inherited-init.pt`, `recovered-pilot.pt`); contents and separate-notebook restore not verified.
