# Test 5 standalone V5 — SUBMITTED

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test5-full-depth-throughput) version 5, ID 150311865. [Source](../../experiments/test5-full-depth-throughput-v3.py) · [Prior failure](../test5-standalone-v4/README.md).

Both paths now use the same slot-index scatter and FP32 top-k sum, followed by a single addition to shared output. They differ only in route discovery and gather. Stable sorting, original FP16 tolerance, stricter exact routing agreement, and FP32 gradient check retained. Dual T4, 600-second cap. Status {}. No measured results yet.
