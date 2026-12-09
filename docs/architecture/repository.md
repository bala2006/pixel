# Repository architecture and migration

## Boundaries

- Preserve `src/pixel` and all historical paths; original snapshot scripts can be invalid by design. `src/pixel2/model.py` keeps exact parameter names and nested Flash/Pro state-dict contract. Existing checkpoint files and identity hashes must not be rewritten.
- New reusable code belongs under `src/pixel2/datasets`, `src/pixel2/training`, `src/pixel2/research` (recording). Existing checkpointing, distributed and model modules remain the compatibility implementation until their replacement has parity tests. Do not introduce empty future packages merely for appearance.
- A bounded prepared-data balanced engine now exists for smoke/benchmark candidates; production unification remains gated on GPU parity and streaming. Production streaming, asynchronous checkpoint publication and fused kernels are NOT validated by the structure migration.
- Historical experiment scripts and evidence retain their original locations because their pinned paths, links and file hashes are reproducibility evidence. Categorized indexes expose architecture, distillation, recovery, throughput, smoke, production and support. New runs use `research/pixel2/runs/<experiment>/<attempt>/`.
- Legacy configuration and `start.bat` paths remain supported. New configurations live by purpose under `configs/pixel2/`. Future deployment packages are created only when real code exists.

## Order of work

1. Fix CI and ignored evidence paths; maintain source inventory, current status and research registry.
2. Extract balanced batches, exact weighted loss, synchronized optimizer step, bounded event recorder and tests. Keep old behavior available.
3. Validate candidate CPU correctness and dual-T4 parity; compare same parent and supervised-token objective. Integrate the best measured kernels only after gradient, optimizer-state and quality gates.
4. Implement production-size deterministic streaming with durable issued/committed cursors, independent restore and bounded checkpoint publication. No eight-hour launch until authorized and gates pass.
5. Complete paper controls, evaluation, quantization and Android deployment separately. License selection requires owner decision and dependency/data review.

Migration baseline commit: `342dfdffb0903d37f8c041bc95c041bfdb3cbbb4`. No history rewrite or production launch.
