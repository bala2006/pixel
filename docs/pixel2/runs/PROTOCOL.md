# Experiment recording protocol

For every new notebook version, create a unique run directory and append the registry. Record the hypothesis, exact source snapshot/commit, notebook ID/version, requested and observed hardware, software versions, seed, data and tokenizer identity, model revisions, configuration, time budget and start/end evidence. Record missing fields as unknown rather than inferring. On completion preserve original stdout/stderr with timestamps, all structured events, per-step/per-case CSV, artifacts manifest, observed error traces, and summary plots. Store status changes, retries, cancellations and blocked submissions. No secrets or signed download URLs in Git. Large binary artifacts should remain in access-controlled storage; record their names, size/checksum when available, and durable references. Explicitly note when historical logs, artifacts or revisions cannot be retrieved. Use comparable timing denominators, distinguish allocated vs reserved VRAM, and separate training loss from held-out quality. Update summary and registry after every observed run outcome. No eight-hour launch without validation and authorization. Do not relaunch Test 4 until the user directs it.

## Suggested per-run files

- README.md — question, method, outcome, limitations, next decision
- metadata.json — provenance, environment, configuration, artifact names
- logs.json — timestamped stdout/stderr as returned by Kaggle
- results.json — parsed complete numeric events
- metrics.csv — every available recorded step/case
- figures — SVG plots derived from recorded data

Pending or cancelled runs may have only README.md until data exists. Never fabricate missing results. This protocol is maintained manually in the current workflow; it is not an autonomous sync service.
