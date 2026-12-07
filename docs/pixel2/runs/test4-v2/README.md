# Test 4 V2 — FAILED

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test4-full-depth) · [Exact source](../../experiments/test4-full-depth.py) · [Metadata](metadata.json) · [Raw logs](logs.json) · [Structured results](results.json) · [Error trace](error.json)

Kaggle status ERROR. Dual T4 setup, preflight, both text teachers and 1,536-token cache succeeded. At 473.669s, the strict vision tokenizer vocabulary-map equality assertion failed. The vision model forward pass, 12-layer training and fresh-process checkpoint recovery did not run. No OOM or student instability was observed before this failure; full-depth feasibility remains untested.

## Next decision

Inspect actual text and vision tokenizer vocabularies, special tokens and tokenization behavior before loading model weights. If shared tokens have equivalent semantics but differing IDs, explicitly remap distributions and account for unmatched probability mass; otherwise use sequence-level text targets or feature distillation with separately aligned tokenization. Test mapping correctness and prompt alignment before training. Do not bypass the check. Download delays are also a concern: preserve logs and use bounded loading/preflight. No retry submitted during status check.
