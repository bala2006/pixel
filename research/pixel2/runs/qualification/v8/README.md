# V8 — Live durability and QA retention

Owner authorized next run. Source pin 5418d39218cfe03b65c119688b5e13a8699bfa82; notebook experiments/pixel2/qualification-v8.ipynb. [Protocol](../../../live-durability-plan.md). V7 historical replay accepted, no rerun. Save first, then evaluate and generate reference next-update record. Explicit stage diagnostics and fixed fresh-chain parent semantics. B24 QA-enriched mixture with original LR; stricter QA exact and all-domain retention gate; full-byte verified release and exact independent live resume. First 45s segment then up to four 180s segments within 3300-second cap; not uninterrupted 15–30 minute stress test. CPU CI required before submission. No measured V8 GPU results and no production promotion.

## Submission

Kaggle accepted version 8 of kernel 150752625. Provider status: not yet reported. Code cell matches archived notebook. CI 48338880968 passed, PR #20 merged. Actual GPU allocation and checkpoint, quality and live replay results remain unverified. No promotion.

## Terminal status

Provider CANCEL_ACKNOWLEDGED. Owner stopped queued version 8; GPU quota remained at 57528.158370500s used. No measured results. Version 9 is a separate retry.
