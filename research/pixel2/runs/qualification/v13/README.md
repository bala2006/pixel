# Qualification V13

Owner authorized next run. Source pin a5fc7ea05288b7c0e25b72bc225a5b087f8ea49a, notebook experiments/pixel2/qualification-v13.ipynb. [Protocol](../../../live-verify-plan.md). Independently verify remote V12 checkpoint and archived expected update; no redundant reference training. Direct rank launcher requires actual exit codes [0,0] after worker main returns normally. Separate quality arm from V6 at 5e-5 for 28 updates, existing QA/PPL gates unchanged. 3300s cap, <=900s verified release intervals. CPU CI required. No production promotion or sustained uninterrupted qualification.

## Submission

Kaggle accepted version 13 of kernel 150752625 and confirmed RUNNING. Source code matches canonical archived notebook. CPU CI 48370682280 passed; PR #22 merged. Actual GPU allocation and measured replay/QA results remain pending. No production promotion.

## Terminal outcome

Kaggle COMPLETE, quota delta 953.787s. V12 step11926 restored, step11927 replay differs only cursor_sha256; all other recorded fields including model, optimizer, scheduler, scaler, row hashes, loss, gradient norm, RNG and LR exact. Verify arm failed nonzero by design. Quality arm from V6 step11914, LR5e-5, 28 updates, step11942, 102427 supervised tokens, 55.815s incl29.566s source wait,1835.129t/s, peak reserved5.246GiB, zero retries. Actual rank process exit codes [0,0], no heartbeat failure. QA PPL Flash13.653→17.143, Pro14.169→17.279; both fail 1.2 ratio, Flash exact2/4→1/4, Pro1/4 unchanged. All other PPL retention gates pass. Four full-byte verified releases, max gap673.671s. Private dataset14211160 version4 Ready includes step11942 checkpoint1943210315 bytes SHA57a1fdae8e717cdef5ac86420537701b7bc996e4955a8221225a78ca741ce4ae and replay comparison JSON. No promotion. Cursor mismatch reason unconfirmed; inspect full component differences incl HF source state, prove future batch equivalence, not just drop fingerprint. QA next should isolate source selection/answer distribution and use matched-data controls, stronger disjoint evaluation; equal domain means already in objective. Lower LR alone insufficient. Sustained uninterrupted test not run. No new launch.
