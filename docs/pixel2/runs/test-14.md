# Test 14 — Joint text and vision recovery

## V1 — executed; preliminary evidence

One fused notebook V1, execution COMPLETE; script elapsed 51.9486455s. This stage executed; scientific success is not implied. Calibration 12 documents ×48 tokens, held-out 4 documents ×48 tokens; single seed. See [raw logs](tests9-14-v1/logs.json), [metadata](tests9-14-v1/metadata.json), [structured stage events](tests9-14-v1/results.json), [exact source](../../../experiments/pixel2/tests9-14-transfer.py). [Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-tests9-14-transfer).

Six joint recovery updates; Pro coarse KL 0.516133→0.464968 (9.91% reduction), CE 8.321766→8.382657 (regression), argmax 1.04%→32.81%, equal to earlier random control but no matched 14-step control. Vision relative error 0.402121→0.269926; 73.05% reduction versus initial vision error. This is joint feature replay plus text KD, not vision-language answer learning or agentic evaluation.

No production authorization. Checkpoints listed by Kaggle (`inherited-init.pt`, `recovered-pilot.pt`); contents and separate-notebook restore not verified.
