# Prepared cursor replay — CPU validation v1

Objective: prevent corrupted checkpoint cursor state or caller mutation of prepared rows from silently skipping/replaying training data. Exploratory software correctness validation, not a training-quality or throughput experiment.

Base: `928c62703fddeb54d9abb6af05818f99bfc98bb6` (master). Control: prior cursor only checked the sum of restored positions, and issued rows shared mutable references with source pools. Candidate: derive exact per-domain positions from rank-batch count, preserve existing scheduling and identity, isolate caller-owned and issued row copies.

Acceptance: same deterministic plans, rank disjointness and weighted-loss behavior; reject same-sum but wrong-domain cursor state and tampered issued rows; exercise all supported batch sizes 7–48, world sizes 1–3, five committed steps and restore/next-plan comparison; existing CPU suite and registry validation pass. No GPU runtime requested or authorized. No model weights, loss, schedule, training data, or historical evidence changed.

Reproduce: checkout candidate commit; install CPU development dependencies; run `python -m pytest tests/pixel2/test_balanced_components.py -q` and repository CPU workflow. Results pending at plan commit; archive observed workflow evidence separately.

Unavailable/not applicable: Kaggle notebook/version, model checkpoint, GPU telemetry, quality metrics, real dataset manifest, remote publication and generation evaluation; this is a synthetic CPU software test. No claim of production streaming readiness or measured T4 speedup.
