# Test 12 — Inherited vs random student

## V1 — executed; preliminary evidence

One fused notebook V1, execution COMPLETE; script elapsed 51.9486455s. This stage executed; scientific success is not implied. Calibration 12 documents ×48 tokens, held-out 4 documents ×48 tokens; single seed. See [raw logs](tests9-14-v1/logs.json), [metadata](tests9-14-v1/metadata.json), [structured stage events](tests9-14-v1/results.json), [exact source](../../../experiments/pixel2/tests9-14-transfer.py). [Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-tests9-14-transfer).

Eight text updates per model on identical rows; Pro coarse KL 0.516133 vs random 0.843337 (38.80% lower); CE 8.321766 vs 10.858203 (23.36% lower). Inherited argmax agreement only 1.04% vs random 32.81%; Flash similarly. Mixed result: do not select inherited initialization solely on coarse KL/CE. Only 192 held-out token positions, single seed, teacher mixture at temperature2 and top32+tail coarse KL; random argmax agreement may reflect frequent-token collapse, not verified. No full-vocabulary KL or teacher accuracy, no budget matching for initialization compute.

No production authorization. Checkpoints listed by Kaggle (`inherited-init.pt`, `recovered-pilot.pt`); contents and separate-notebook restore not verified.
