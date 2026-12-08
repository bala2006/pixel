# Readiness V15 — partial success, post-training stall

Source: full user-supplied Kaggle UI log, captured at 1219.8 seconds (20m 19.8s), plus independently queried dataset metadata. Latest status at archival: CANCEL_REQUESTED. This is an exception to excluding ordinary cancelled retries because V15 performed real training and produced remote artifacts. No recovery pass or production authorization.

- Worker import and CLI preflight passed (79.8s); pinned inherited initialization matches earlier SHA at 138.2s.
- Three optimizer updates, 12,288 tokens, no reported AMP skips or nonfinite failures. Peak allocation 8.1904 GiB, reserved 8.4590 GiB per GPU (rank maximum).
- Teacher/data 2.7017s; student 3.8835s; combined timed throughput 1865.85 tok/s (excludes setup, evaluation and checkpoints). Final logged loop throughput 236.95 tok/s includes per-step checkpoint overhead. Not representative of sustained production.
- Local step 1/2/3 checkpoint serialization 23.63/21.56/21.70s. Private dataset v2 contains step 2 and 3, sidecars and manifest; 3,886,012,603 bytes. Upload CLI reported success at 363.7s, 60.25s CLI duration.
- Final event at 364.0s; no later retrieval or restore event in supplied capture. Exact stall location unknown: launcher waits without timeout on stdout EOF/process exit, and retrieval captures output until completion. Worker emits complete before NCCL teardown.
- Pro validation full KL 2.164142 -> 2.157943; CE 11.197199 -> 11.169808. Flash KL 2.164133 -> 2.157983; CE 11.197104 -> 11.169918. Both accuracy and teacher agreement zero. Three steps insufficient for meaningful quality conclusion.
- Final evaluation appears in completion log but the existing same-step checkpoint is not rewritten, so final heldout metrics are not guaranteed to be in its payload.

## Next: pre-production (not eight-hour training)
Bounded launcher watchdog and explicit shutdown/retrieval phase logs; fresh-process remote recovery including corrupt-latest fallback; sustained 10–15 minute training target with real data and matched control evidence; publish separate metrics/history/evaluation and route utilization, link each metric to checkpoint SHA/step; preserve source identity and safe checkpoint retention. Use the same intended production worker, with checkpoint frequency configurable for test and production. Eight-hour launch only after all gates pass. No additional exploratory tests unless a gate fails.
