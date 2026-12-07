# Pixel 2.0 experiment archive

Start here for the reproducible research history. Each Kaggle version is a distinct run; failures and cancelled sessions stay in the registry. Source snapshots live in [experiments](../experiments). Never replace a failed run with a retry.

| Run | Experiment | Outcome | Evidence |
|---|---|---|---|
| [smoke-v1](smoke-v1/README.md) | Smoke test | FAILED | Historical handoff only |
| [smoke-v2](smoke-v2/README.md) | Smoke test | FAILED | Historical handoff + exact source |
| [smoke-v3](smoke-v3/README.md) | Smoke test | CANCELLED | Observed cancellation + exact source |
| [smoke-v4](smoke-v4/README.md) | Smoke test | PASSED | Full log + structured results + CSV |
| [test2-v1](test2-v1/README.md) | Throughput | PASSED | Full log + structured results + CSV |
| [test3-v1](test3-v1/README.md) | Weight compression | CANCELLED | Observed cancellation + exact source |
| [test4-v1](test4-v1/README.md) | Full depth | CANCELLED | Observed cancellation + exact source |
| [test3-v2](test3-v2/README.md) | Weight compression | CANCELLED | Observed cancellation |
| [test3-v3](test3-v3/README.md) | Weight compression | COMPLETE / FIDELITY POOR | All 12 cases + logs + plots |
| [test4-v2](test4-v2/README.md) | Full depth | FAILED | Full log + error trace |
| [test4-v3](test4-v3/README.md) | Full depth | PASSED | All 40 updates + logs + plots |
| [test5-v1](test5-v1/README.md) | Full-depth throughput | CANCELLED | Cancellation acknowledged |
| [test6-v1](test6-v1/README.md) | Functional compression recovery | CANCELLED | Cancellation acknowledged |
| [test6-standalone-v1](test6-standalone-v1/README.md) | Functional compression recovery | CANCELLED | Cancellation acknowledged |
| [test5-standalone-v1](test5-standalone-v1/README.md) | Full-depth throughput | FAILED | Equivalence check; raw logs |
| [test5-standalone-v2](test5-standalone-v2/README.md) | Full-depth throughput | CANCELLED | Empty logs; cancellation acknowledged |
| [test5-standalone-v3](test5-standalone-v3/README.md) | Full-depth throughput | CANCELLED | Cancellation acknowledged |
| [test5-standalone-v4](test5-standalone-v4/README.md) | Full-depth throughput | FAILED | FP16 equivalence diagnostics |
| [test5-standalone-v5](test5-standalone-v5/README.md) | Full-depth throughput | SUBMITTED | Canonical slot reduction retry |
| [test6-standalone-v2](test6-standalone-v2/README.md) | Functional compression recovery | SUBMITTED | Fresh standalone submission |

## Verified results

![Smoke V4 loss](smoke-v4/loss.svg)

![Test 2 throughput](test2-v1/throughput.svg)

![Test 3 prediction agreement](test3-v3/agreement.svg)

![Test 3 KL divergence](test3-v3/kl.svg)

![Test 4 text loss](test4-v3/text-loss.svg)

![Test 4 vision loss](test4-v3/vision-loss.svg)

## How to read these results

Throughput counts input token occurrences, not unique corpus tokens or Android decoding speed. Peak VRAM is PyTorch allocated memory, not whole-system usage. Four-layer text tests do not establish accuracy, knowledge retention, multimodal ability, or production speed. Only explicit completed results are passes.

See the [machine-readable registry](registry.json), [recording protocol](PROTOCOL.md), and [prior research handoff](../kaggle-status.md).
