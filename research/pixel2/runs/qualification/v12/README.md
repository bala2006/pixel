# Qualification V12

Owner authorized next run. Source pin 8f1016f8a4c15cd140150b4d26220532bcf10ed7, notebook experiments/pixel2/qualification-v12.ipynb. [Protocol](../../../live-replay-plan.md). Use V11 checkpoint solely for exact live-replay diagnostic; save one update then compare uninterrupted next update with fresh DDP from fully verified remote checkpoint. Separate quality arm begins from V6, 28 updates at LR 5e-5 with QA-enriched B24. Preserve all quality gates, 15-minute evidence release deadlines, and clean-exit requirement. CPU CI required before submission. 3300-second cap. Sustained uninterrupted training is not tested; no production promotion.

## Submission

Kaggle accepted version 12 of kernel 150752625 and confirmed RUNNING. Source code matches canonical archived notebook. CPU CI 48363453883 passed; PR #21 merged. Actual GPU allocation and measured replay/QA results remain pending. No production promotion.

## Terminal outcome

Kaggle COMPLETE, quota delta 695.155s. V11 live checkpoint step11925 restored, one successful update with 3539 supervised tokens, 16.018s incl startup/10.290s source wait, peak reserved 5.229 GiB, zero retries. New checkpoint step11926 bytes1943088331 SHA12bc13ee95095bf0edc86d89e1aa08466ecc0699c6afae008206cd6f5587ad6e. Uninterrupted step11927 reference captured, loss2.970452308654785, norm2.3942770957946777; model, optimizer, RNG, scheduler, scaler, cursor and 48 row identities saved. Both ranks emitted process-group destroy completion and rank_clean_exit around185.58s, but launcher did not exit before watchdog at295.82s. Markers do not prove OS process exit; exact interpreter/launcher hang cause unconfirmed. Two releases at81.777 and678.958s FULL_BYTES_VERIFIED, private dataset14210233 version2 Ready, contains new checkpoint and expected-live-replay.json. Verify worker and separate lower-LR quality arm never launched; no numerical mismatch observed. Next reuse this remote reference/checkpoint instead of retraining; address bounded process termination and separate QA quality from diagnostic recovery. No production promotion or further launch.
