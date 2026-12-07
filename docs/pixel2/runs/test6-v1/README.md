# test6-v1 — SUBMITTED / AFTER TEST 5

[Combined Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test5-test6-optimization), ID 150310124 version 1. [Source](../../experiments/test6-functional-compression.py) · [Runner](../../experiments/test5-test6-runner.py).

Two independent teachers; weighted SVD vs random initialization; ranks 128/256; held-out CE/KL/agreement; frozen teacher backbone.

Both experiments share a single dual-T4 allocation, execute sequentially and save independent subdirectories under /kaggle/working. Test 6 uses one GPU per teacher concurrently. Combined session cap 1080s; runner enforces 500s maximum per subprocess, experiment internal budget about 480s. Test 6 is attempted even if Test 5 fails. Actual factorized embedding and tied output head when applicable, not full Pixel weight transfer. Small authored training and disjoint evaluation passages; no general intelligence claim.

No results verified at submission. No production training.
