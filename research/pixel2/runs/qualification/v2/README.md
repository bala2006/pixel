# Qualification V1 — Kaggle version 2

Owner requested retry after cancelling queued version 1. Identical archived notebook `experiments/pixel2/qualification-v1.ipynb`, validated source `cd0a0c0aa6ec07b1b997985dda674d5a2818763c`, CI 48294770023. Kaggle accepted version 2 of kernel 150752625 and reported RUNNING. Actual hardware, progress, performance and remote release not yet verified. No production promotion.

## Terminal outcome

Provider ERROR after ~905 seconds of quota increase. Eight timed cases complete, 817919 supervised tokens across independent arms. Chunked B32 leads safe candidates at 7547.658 t/s and 5.898 GiB peak reserved, 5.540 GiB allocated, zero retries. All masked B24/B32 variants except periodic cache clearing exceeded 13.5 GiB reserved gate. No actual-batch parity, repeat, quality, candidate save, replay or profiling performed. Parent remains step 11886.

Remote private dataset `sekhar826/pixel-2-qualification-v1-evidence` version 1 now READY, ID 14200982; 38 files listed. Kaggle expanded `release.tar` into `release/evidence/...` and `release/release-manifest.json`. Verifier attempted to download literal `release.tar` and repeatedly received CalledProcessError. Inventory strongly explains failure, but CLI stderr suppressed and remote full-byte hashes unverified. Evidence appears uploaded, not verified. Fail-closed behavior stopped further work. Fix archive representation or verify expanded manifest members, use explicit version and resume from archived screening instead of rerunning all eight. No further session launched.
