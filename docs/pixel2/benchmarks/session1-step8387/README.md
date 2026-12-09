# Session 1 — checkpoint 8387: preliminary evaluation (2026-12-08)

**Status: diagnostic only; not a validated leaderboard comparison.**

- Checkpoint dataset `sekhar826/pixel-2-session1-checkpoints` version 13, step 8387, 34,353,152 tokens, SHA-256 `b1e87ad8d43fd4c3f8b09802eca0be2be66e928e74607b0188b283140e8a34bc`.
- Student implementation revision `52e51624dfa26ac2299ef0ee47550770c2f5fca7`; teacher LiquidAI/LFM2.5-350M revision `9921cd4d82c0e3986887aa4b376f9446729ef8a3`.
- CPU FP32, seed 42, max input 128 tokens, shared tokenizer; independent notebooks. Small subsamples; not official benchmark protocols. Raw prompt generation, no native chat template. Results and generation outputs preserved from completed Kaggle logs, not reconstructed from prose.

| Task | Metric | LFM2.5-350M | Flash | Pro | n |
|---|---|---:|---:|---:|---:|
| validation | ppl | 17443.46 | 183.09 | 180.62 | 8192 |
| test | ppl | 17676.97 | 181.81 | 178.21 | 8192 |
| ARC-Easy | accuracy | 31.25% | 34.38% | 34.38% | 32 |
| HellaSwag | accuracy | 28.13% | 25.00% | 25.00% | 32 |
| ARC-Challenge | accuracy | 31.25% | 25.00% | 25.00% | 16 |
| BoolQ | accuracy | 62.50% | 25.00% | 31.25% | 16 |
| Winogrande | accuracy | 43.75% | 31.25% | 31.25% | 16 |
| MMLU-4-subject mini | accuracy | 18.75% | 0.00% | 6.25% | 16 |
| GSM8K-direct-answer | accuracy | 0.00% | 0.00% | 0.00% | 8 |
| Format-and-instruction probes | accuracy | 0.00% | 0.00% | 0.00% | 8 |
| Tool-selection probes | accuracy | 33.33% | 33.33% | 33.33% | 6 |
| MBPP-reference-code | ppl | 11940.99 | 1270.75 | 1234.87 | 16 |
| PIQA | accuracy | unavailable | unavailable | unavailable | 0 |

PIQA failed because datasets no longer supports the repository's legacy Python loading script. Teacher perplexity is unexpectedly high (~17.7k) and raw generation returns empty answers; **teacher baseline is suspect**. No claims of teacher superiority, reasoning retention, or real coding/tool execution are supported. Code perplexity is reference likelihood, not pass@k. Tool selection is forced choice. Speed is batched evaluation, not decode speed. The teacher model card recommends ChatML, native generation, and tool templates; independent sanity checks are required. Some questions are truncated; datasets for these diagnostics were not uniformly pinned. Benchmark accuracy on tiny samples is highly uncertain. No pre-initialization baseline was measured. Training stopped later due to nonfinite gradient; evaluation uses only saved step 8387.

## Sources
- [foundational Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-checkpoint-8387-benchmark) V1; image `gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66`. Exact runnable source and structured log events archived here.
- [extended Kaggle notebook](https://www.kaggle.com/code/sekhar826/pixel-2-checkpoint-8387-extended-benchmark) V1; image `gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66`. Exact runnable source and structured log events archived here.
- [Teacher model card](https://huggingface.co/LiquidAI/LFM2.5-350M)
