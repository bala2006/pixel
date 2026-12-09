# Completed general benchmark V2, step 8387

Kaggle V1 status COMPLETE with task errors. Source: https://www.kaggle.com/code/sekhar826/pixel-2-8387-general-expanded-v2. Frozen checkpoint SHA b1e87ad8d43fd4c3f8b09802eca0be2be66e928e74607b0188b283140e8a34bc. CPU FP32, 128 tokens. Metrics from structured notebook logs; raw per-item output remains in the private Kaggle output benchmark/benchmark-results.json and was not retrieved by this connector. No official leaderboard claims.

| Benchmark | n/model | Teacher | Flash | Pro |
|---|---:|---:|---:|---:|
| ARC-Easy | 1024 | 31.84% | 28.91% | 28.32% |
| ARC-Challenge | 512 | 23.83% | 21.48% | 19.92% |
| HellaSwag | 1024 | 30.18% | 25.88% | 26.37% |
| PIQA | 506 | 56.32% | 53.36% | 53.36% |
| BoolQ | 512 | 53.91% | 42.38% | 40.82% |
| Winogrande | 512 | 52.15% | 48.83% | 49.41% |
| OpenBookQA | 500 | 27.80% | 26.40% | 25.20% |
| CommonsenseQA | 512 | 25.59% | 24.41% | 24.61% |
| MMLU-57-subject-stratified | 912 | 27.19% | 27.19% | 26.86% |

Teacher sanity failed with string tokenization error; GPQA gated access unavailable. Teacher perplexity anomaly remains unresolved. Preserve these as preliminary context-limited baseline, not a validated measurement of teacher retention. The separate agent retry V2.1 was still running when this archive was made.

## Next decision gate

1. Preserve immutable checkpoint and completed evidence. Do not restart GPU production until a generation/KD diagnostic and numerical recovery smoke test pass.
2. CPU read-only compare native teacher, Flash and Pro on raw continuations, ChatML, top-k logits, stop-token probability, temperature/top-p, and diagnostic stop masking. Include inherited initialization if verified. Record raw tokens, prompts, probability mass, EOS rates, and human-readable continuations. Stop masking is not a production fix. Check token IDs and label shift against native generation, actual teacher distributions in KD worker and checkpoint identity. Compare independent teacher implementation/config if available.
3. If generation wrapper or alignment is wrong, fix and repeat identical small tests. If raw continuation works but chat fails, test targeted supervised conversation/continuation mix. If raw also fails, audit training targets, teacher mixture, EOS frequency, and routing before spending GPU budget. Run a bounded short training pilot only after diagnosis; assess held-out raw continuation, chat, reasoning, and regressions. Do not interpret forced non-EOS output as proof of coherent generation.
4. Repair nonfinite gradient handling on both ranks, loss-scale overflow recovery, checkpoint/resume and finite-value gates in a 5–10 minute smoke test. Preserve original remaining session budget (approximately 5h4m as previously calculated; recompute from recorded attempt times before launching). Resume verified step 8387 only if gates pass. No main branch changes.
5. After stable foundation training, instruction/agentic training and longer-context/vision validation; run official tool/Android tests only with intact prompts and appropriate visual/device environment. Cache validated teacher outputs keyed by exact protocol. Archive each run and separate diagnostic from validated scores.
