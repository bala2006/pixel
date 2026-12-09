# Guarded foundation V1

Owner explicitly authorized long-session launch. Source pin a19480d402be5adbc2044ead6240aad4074abe45. Notebook: experiments/pixel2/guarded-foundation-v1.ipynb. [Protocol](../../../guarded-foundation-plan.md).

Eight-hour wall-clock cap, including bounded training segments, recovery, evaluation and independent remote full-byte verification. Starts from V6 step11914 only. Equal seven-domain CE; B24/rank, deterministic chunked loss, FP16, LR 5e-5. Three of five QA rows per rank are explicit rehearsal from prepared training rows; other QA rows and all other domains are fresh pinned streams. Raw-offset cursor, pending rows, dedup metadata and rehearsal progress are checkpointed. First 8 updates must pass original QA/perplexity gates, next segment must reproduce three exact updates, later segments one each. All segments independently evaluated; no unconditional promotion. Strict nonzero failure on errors or gate failures. Remote verified release intervals <=900s, latest two copies locally when space permits, immutable remote versions retained. GPU quota checked before submission. No claim of uninterrupted 8h training or guaranteed completion. CPU CI required.

## CPU validation attempt 1

Workflow 48377104862 failed the new equal-weight assertion because the test selected flattened supervised-token weights by row index. The production pack_rows implementation returns flattened weights and token indices. Corrected test maps indices to row IDs before summing each domain. Training source unchanged; no GPU launch occurred. Repeat CPU validation required.

## Submission

Kaggle accepted version14 of kernel150752625; status not yet reported. Source cells match canonical notebook. Corrected CPU validation workflow 48377336316 passed; PR23 merged. Eight-hour timeout requested (provider metadata does not independently echo it). Actual GPU allocation and initial gate results pending. No unconditional promotion.

## V14 cancellation

Provider CANCEL_ACKNOWLEDGED, owner stopped while queued. GPU quota unchanged at 59922.403370500s used; no measured execution results. Dataset lookup denied, so absence was not independently verified. Same notebook retried as V15.
