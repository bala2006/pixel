# V7 recovery and bounded streaming pilot

Owner authorized next run. Source pin 258e79c141028d5ae3242d348a1d4b6067e4b000; notebook experiments/pixel2/qualification-v7.ipynb. [Protocol](../../../recovery-stream-plan.md). CPU regression demonstrates scheduler constructor can overwrite saved optimizer LR; exact historical replay is still unverified. Reuse V6 checkpoint from private dataset version 3; no convergence rerun. Live seven-domain pilot conditional on recovery pass, up to two bounded segments, independently verified releases at <=900s intervals. 3300-second session cap, no production promotion. CPU CI required before submission.

## Submission

Kaggle accepted version 7 of kernel 150752625 and returned RUNNING. Code cell matches archived notebook. CI 48334528159 passed, PR #19 merged. Actual GPU allocation, exact replay and streaming measurements remain unverified. No promotion.

## Terminal outcome

Kaggle COMPLETE; 526.485s quota increase. Historical deterministic B24 checkpoint exact step11915 replay passes, all fields equal; restoring optimizer after scheduler construction fixes prior discrepancy. Seven live sources opened, 158 updates through step12072, 653451 supervised tokens in 180.547s (3619.280 t/s including 37.517s source wait), max reserved 5.344 GiB, allocated 5.068 GiB, no retries. After final evaluation, no worker output for 110s, heartbeat watchdog terminated process; exact blocking operation unknown. No new checkpoint, no second segment; QA exact 0/4 both modes on tiny reused dev set despite code/math/science PPL improvements. Three evidence releases FULL_BYTES_VERIFIED, private dataset ID14206524 version3, all reference V6 step11914. The trained live weights are not durably saved. Need instrument post-eval cursor serialization, fingerprint gathering, write/verify stages and bounded heartbeat; examine large stream state and rank synchronization. Improve QA/reasoning supervision balance and independent eval; do not relax quality or recovery gates. No promotion or further run launched.
