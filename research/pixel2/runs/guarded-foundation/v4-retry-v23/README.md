# Guarded foundation V4 — Kaggle V23 retry

Owner authorized retry after queued V22 cancellation. Same pinned notebook and source 88092eb040ffec9488376f4533c310752b782b7e, CPU CI48511186887 passed. Kaggle accepted kernel150752625 version23; status RUNNING at check. Requested dual T4, 28800s cap, 28560s internal budget and <=900s verified checkpoint releases. Preferred V18 step12125 only after independent full-byte verification, otherwise verified fallback step12062. No training configuration change. Actual GPU allocation and recovery unverified. V22 quota unchanged; evidence dataset lookup denied, absence not independently checked.

## Terminal result

V23 ERROR after138.549s GPU quota, zero training updates. Both V18 version6 and version5 rejected ValueError. Static inspection: V4 compares `quality-summary.json` (plain summary) to archived log event `live_segment_complete` (same summary plus `stage` key). This is guaranteed to reject otherwise equal summaries if reached. Logs suppress exception details, so exact failing line is unconfirmed. Both private source dataset versions remain Ready. No evidence of weight corruption. Flat publication never exercised. Fix the event-envelope comparison and preserve all real payload/byte checks, add precise rejection-stage diagnostics. No new run launched.
