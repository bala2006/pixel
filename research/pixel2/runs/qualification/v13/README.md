# Qualification V13

Owner authorized next run. Source pin a5fc7ea05288b7c0e25b72bc225a5b087f8ea49a, notebook experiments/pixel2/qualification-v13.ipynb. [Protocol](../../../live-verify-plan.md). Independently verify remote V12 checkpoint and archived expected update; no redundant reference training. Direct rank launcher requires actual exit codes [0,0] after worker main returns normally. Separate quality arm from V6 at 5e-5 for 28 updates, existing QA/PPL gates unchanged. 3300s cap, <=900s verified release intervals. CPU CI required. No production promotion or sustained uninterrupted qualification.

## Submission

Kaggle accepted version 13 of kernel 150752625 and confirmed RUNNING. Source code matches canonical archived notebook. CPU CI 48370682280 passed; PR #22 merged. Actual GPU allocation and measured replay/QA results remain pending. No production promotion.
