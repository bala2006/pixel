# test5-v1 — SUBMITTED

[Combined Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test5-test6-optimization), ID 150310124 version 1. [Source](../../experiments/test5-full-depth-throughput.py) · [Runner](../../experiments/test5-test6-runner.py).

12-layer matched GQA reference/sorted; batch 1/2/4/8; 3 warmup + 6 timed updates per case.

Both experiments share a single dual-T4 allocation, execute sequentially and save independent subdirectories under /kaggle/working. Test 6 uses one GPU per teacher concurrently. Combined session cap 1080s; runner enforces 500s maximum per subprocess, experiment internal budget about 480s. Test 6 is attempted even if Test 5 fails. Text-only repeated cache; no throughput claim until actual measurement.

No results verified at submission. No production training.
