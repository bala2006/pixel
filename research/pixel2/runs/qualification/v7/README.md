# V7 recovery and bounded streaming pilot

Owner authorized next run. Source pin 258e79c141028d5ae3242d348a1d4b6067e4b000; notebook experiments/pixel2/qualification-v7.ipynb. [Protocol](../../../recovery-stream-plan.md). CPU regression demonstrates scheduler constructor can overwrite saved optimizer LR; exact historical replay is still unverified. Reuse V6 checkpoint from private dataset version 3; no convergence rerun. Live seven-domain pilot conditional on recovery pass, up to two bounded segments, independently verified releases at <=900s intervals. 3300-second session cap, no production promotion. CPU CI required before submission.

## Submission

Kaggle accepted version 7 of kernel 150752625 and returned RUNNING. Code cell matches archived notebook. CI 48334528159 passed, PR #19 merged. Actual GPU allocation, exact replay and streaming measurements remain unverified. No promotion.
