# Test 9 — Hidden representation alignment

## V1 — executed; preliminary evidence

One fused notebook V1, execution COMPLETE; script elapsed 51.9486455s. This stage executed; scientific success is not implied. Calibration 12 documents ×48 tokens, held-out 4 documents ×48 tokens; single seed. See [raw logs](tests9-14-v1/logs.json), [metadata](tests9-14-v1/metadata.json), [structured stage events](tests9-14-v1/results.json), [exact source](../../../experiments/pixel2/tests9-14-transfer.py). [Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-tests9-14-transfer).

1024→512 PCA held-out final activation energy 84.08% (350M), 74.24% (230M). Training energy 99.89%/97.72% is not held-out fidelity. Rank-128 projected embedding relative MSE 0.49063 on held-out tokens. Only 350M basis used for student; no cross-teacher hidden alignment.

No production authorization. Checkpoints listed by Kaggle (`inherited-init.pt`, `recovered-pilot.pt`); contents and separate-notebook restore not verified.
