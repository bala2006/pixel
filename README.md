# Pixel 2.0

Research toward a compact nested multimodal language model for Android and local intelligence. Current implementation: 162.18M-parameter full-depth feasibility prototype, not a trained production release.

- 12 convolution/GQA blocks, factorized tied embeddings, shared and routed SwiGLU experts.
- Flash uses top-1 among 10 experts per block; Pro uses top-2 among 15.
- Sorted expert dispatch with canonical aggregation validated on Test 5 inputs.
- Miniature vision encoder only; final vision, long context, mobile runtime and full teacher transfer remain research.

## Integration branch

**`master` is the canonical integration branch for Pixel 1 and all Pixel 2 models.** Create short-lived feature branches from it only when necessary, merge reviewed changes into `master`, and remove redundant merged branches. Historical experiment revisions remain pinned by commit SHA. See [contribution policy](docs/pixel2/CONTRIBUTING.md) and [research handoff](docs/pixel2/HANDOFF.md).

## Repository

```
src/pixel2/          model, distillation, data, checkpoint and training modules
configs/pixel2/      model/training configuration
experiments/pixel2/  standalone Kaggle experiment snapshots
docs/pixel2/         research plans and chronological terminal results
src/pixel/           legacy Pixel 1 implementation
```

Install with `pip install -e ".[dev]"`. See [research results](docs/pixel2/runs/README.md) and [training plan](docs/pixel2/training.md). Test 7 reached 6236.69 training token occurrences/s on dual T4 with a repeated text cache, not mobile decoding or sustained production throughput. Test 6 supports weighted SVD plus recovery as a candidate, not validated student initialization. Production training is gated on real data, exact code, throughput and checkpoint recovery. [Pixel 1 archive](docs/legacy/pixel1-README.md).
