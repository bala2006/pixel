# Test 7 — Training optimization

## V2 — PASSED

[Source](../../../experiments/pixel2/test7-training-optimization.py) · [Logs](test7-v2/logs.json) · [Results](test7-v2/results.json) · [Metadata](test7-v2/metadata.json) · [Metrics](test7-v2/metrics.csv)

|Case|Tokens/s|Peak GiB|Trajectory delta|
|---|---:|---:|---:|
|baseline8|3579.08|5.3968|0|
|fused8|3730.43|5.3991|0.00004482269287109375|
|resident8|3535.23|5.3974|0|
|combined8|3844.08|5.3997|0.00004482269287109375|
|reduced8|3738.18|5.8976|0.0000629425048828125|
|baseline12|4990.30|6.7281|0|
|reduced12|5032.44|7.4835|0.000042438507080078125|
|baseline16|6158.50|8.0632|0|
|reduced16|6236.69|9.0629|0.0000324249267578125|

81 updates, 9 cases, six timed updates each. Sorted dispatch output/gradient equivalence exact on preflight. Alternative loss gradient max difference 1.455e-11. All trajectory gates passed. Peak 6236.69 tok/s, 9.06 GiB; batch16 baseline 6158.50 tok/s, 8.06 GiB. Prefer original loss, sorted dispatch and test fused AdamW at batch16. Repeated tiny cache, no production quality or sustained throughput guarantee.
