# Kaggle operational status

See [current verified status](../../STATUS.md). The throughput V2 notebook is cancelled and must stay stopped until explicitly authorized. Older snapshots below are historical.

# Kaggle operational status

Snapshot 2026-12-09 IST: [Production V3 version 2](https://www.kaggle.com/code/sekhar826/pixel-2-session-1-ce-production-v3) reported RUNNING; V2 CANCEL_ACKNOWLEDGED; CPU inspection v2 COMPLETE. Latest private dataset version 2, checkpoint 10532. Duplicate V3 version 1 cancellation must be confirmed in UI; API cannot isolate its status. User startup logs show exact checkpoint download; no first update confirmed. Do not launch another session blindly. [Current full handoff](runs/session1-ce-production-2026-12-09/README.md).

## Historical snapshot
Snapshot 2026-12-07: Test8 V6 was confirmed running on Kaggle (ID150318570), corrected standalone operational smoke, five-minute cap. See [notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test8-readiness) and [handoff](HANDOFF.md). This is a live-status snapshot, not a terminal run record. Recheck before launching another attempt. Tests 1–8 terminal evidence is indexed in [reports](runs/README.md) and [registry](runs/registry.json). No eight-hour run authorized.
