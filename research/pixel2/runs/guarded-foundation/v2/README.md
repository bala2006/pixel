# Guarded foundation V2

Owner authorized launch with expanded QA quality gate. Source c17f5739150c3169363b832690066179575bc155, notebook experiments/pixel2/guarded-foundation-v2.ipynb. [Protocol](../../../guarded-foundation-v2-plan.md).

V6 step11914 quality-passing parent, no promotion of V15 rejected candidate. 256 unique validation-context SQuAD items, baseline measured before training; paired exact match, token F1 and perplexity. Original four-question score logged diagnostic only; original domain PPL, coverage and repetition, exact streaming replay, worker OS exit, memory, overflow and <=900s independently verified remote release gates retained. Seven equal loss means, B24 per rank, LR5e-5, fresh streams plus explicit QA rehearsal. 28800s requested wall-clock cap, 28560s internal budget includes overhead. New QA evaluator and GPU-side timing remain unverified; fail closed if any required gate fails. CPU CI required.

## Submission

Kaggle accepted kernel150752625 version16; status not yet reported. Canonical source match confirmed. CPU CI 48384676208 passed, PR24 merged. Eight-hour timeout requested; actual GPU allocation and expanded QA baseline/timing unverified. No unconditional promotion.

## V16 cancellation

Provider CANCEL_ACKNOWLEDGED; user reports stopped while queued. GPU quota unchanged at60556.545370500s used. No measured training results; evidence dataset absence not independently checked. Exact same notebook retried as V17.
