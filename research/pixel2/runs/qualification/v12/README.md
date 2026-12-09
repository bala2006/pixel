# Qualification V12

Owner authorized next run. Source pin 8f1016f8a4c15cd140150b4d26220532bcf10ed7, notebook experiments/pixel2/qualification-v12.ipynb. [Protocol](../../../live-replay-plan.md). Use V11 checkpoint solely for exact live-replay diagnostic; save one update then compare uninterrupted next update with fresh DDP from fully verified remote checkpoint. Separate quality arm begins from V6, 28 updates at LR 5e-5 with QA-enriched B24. Preserve all quality gates, 15-minute evidence release deadlines, and clean-exit requirement. CPU CI required before submission. 3300-second cap. Sustained uninterrupted training is not tested; no production promotion.

## Submission

Kaggle accepted version 12 of kernel 150752625 and confirmed RUNNING. Source code matches canonical archived notebook. CPU CI 48363453883 passed; PR #21 merged. Actual GPU allocation and measured replay/QA results remain pending. No production promotion.
