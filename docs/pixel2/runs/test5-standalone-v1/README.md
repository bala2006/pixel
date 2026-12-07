# Test 5 standalone V1 — FAILED

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test5-full-depth-throughput) · [Source](../../experiments/test5-full-depth-throughput.py) · [Logs](logs.json) · [Metadata](metadata.json) · [Results](results.json)

Hardware, preflight and teacher cache succeeded. Both DDP ranks failed the initial torch.allclose check at rtol=.02 and atol=.02 comparing reference and sorted expert dispatch. The actual max difference was not logged before assertion. No timed benchmark configurations ran. The cause is not yet established; inspect layerwise discrepancies, FP16 rounding and routing divergence against FP32 reference before changing tolerance. No retry launched.
