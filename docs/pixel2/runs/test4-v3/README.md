# Test 4 V3 — PASS

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test4-full-depth) · [Exact source](../../experiments/test4-full-depth-v3.py) · [Metadata](metadata.json) · [Raw logs](logs.json) · [Structured results](results.json) · [All 40 updates](metrics.csv)

## Results

| Metric | Value |
|---|---:|
| Completed updates | 40/40 |
| Text / vision updates | 30 / 10 |
| Pro prototype parameters | 162,181,760 |
| Vision encoder parameters | 505,472 |
| Peak allocated VRAM, max rank | 3.1022 GiB |
| Phase 1 training time | 14.4511 s |
| Phase 2 training time | 13.1197 s |
| Notebook last log timestamp | 120.5875 s |
| AMP scale | 128 throughout |
| Gradient norm range, before clipping | 1.2484–34.1142 |
| Fresh-process checkpoint recovery | Passed at update 20 |
| Text cache reuse | Failed to mount compatible cache; regenerated successfully |

## Tokenizer diagnostics

Text tokenizer 64,402 entries; vision tokenizer 64,400; 64,395 common token strings all with identical IDs. Seven text-only and five vision-only strings. Output dimension of text teachers is 65,536, distinct from listed vocabulary entries. Sequence-level distillation avoids incompatible token IDs. Vision teacher has 448,718,848 parameters and answered Red/Blue correctly on two synthetic images; this is teacher accuracy, not student evaluation. All vision updates checked for nonzero vision encoder gradients. The text teachers were regenerated, not resumed from the earlier cache.

![Text loss](text-loss.svg)

![Vision loss](vision-loss.svg)

Text first/last Flash losses 9.1222/5.2916, Pro 9.1228/5.2761. Vision first/last Flash 11.0099/3.2294, Pro 11.0023/3.2481. Different objectives, do not compare directly across modalities. Text endpoints use different batches; no generalization claim. Vision preclip gradient norms were substantially higher, motivating per-modality weighting and larger validation.

## Checkpoint and limitations

The persisted full-depth checkpoint was saved after update 20, then loaded in a fresh process on both GPUs. Model, optimizer, scaler and per-rank RNG states were restored; signature checked. Updates 21–40 completed. The saved file is the step-20 checkpoint, not final step-40 weights. Cross-notebook restoration is not tested. No binary artifacts copied to Git; manifest lists output names. Random student initialization, reference dispatch, reduced vision encoder, tiny repeated authored data, no full architecture quality evaluation, no full teacher transfer, no production training. No claim of final Flash/Pro advantage or Android latency.

## Decision

Proceed to a controlled full-depth throughput sweep and functional recovery/weight transfer experiment with held-out data before any long training. Test 2 sorted dispatch was not integrated into this source.
