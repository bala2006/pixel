# Test 4 V3 — RUNNING

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test4-full-depth) · [Exact source](../../experiments/test4-full-depth-v3.py) · [Previous failure](../test4-v2/README.md)

Version 3 of notebook 150301466 submitted with dual T4 and 600-second cap. The failed version saved a text cache but never trained a student. This version attaches the successful Smoke V4 notebook as an input to reuse the same cache recipe, verifies input and target token IDs, shapes and probability mass, hashes the cache and falls back to teacher generation if incompatible/unavailable. Cache reuse is not yet confirmed. Original teacher revisions were not pinned, so bitwise identity to V2 is not asserted. Vision teacher answers are generated using its own tokenizer, decoded and retokenized using the student tokenizer; prompt labels masked, answer CE only. Vocabulary differences and actual teacher answers are logged. This is sequence-level KD, not exact distribution transfer. Fresh-process checkpoint restoration and 40 full-depth updates remain required. No production model or eight-hour training launched.

Latest submission status: {"status":"RUNNING"}. Runtime behavior unverified.
