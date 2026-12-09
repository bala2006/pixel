# Test 10 — Mixer functional transfer

## V1 — executed; preliminary evidence

One fused notebook V1, execution COMPLETE; script elapsed 51.9486455s. This stage executed; scientific success is not implied. Calibration 12 documents ×48 tokens, held-out 4 documents ×48 tokens; single seed. See [raw logs](tests9-14-v1/logs.json), [metadata](tests9-14-v1/metadata.json), [structured stage events](tests9-14-v1/results.json), [exact source](../../../experiments/pixel2/tests9-14-transfer.py). [Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-tests9-14-transfer).

All 12 mixer errors improved after four local fitting updates/layer; mean per-layer relative reduction 44.75% (attention 50.23%, convolution 42.02%). Absolute convolution normalized errors remain very high, so this is not faithful mixer transfer. Fitting uses projected teacher inputs, not student rollout inputs or exact teacher tensor copy.

No production authorization. Checkpoints listed by Kaggle (`inherited-init.pt`, `recovered-pilot.pt`); contents and separate-notebook restore not verified.
