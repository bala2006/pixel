# Pre-V11 research archive audit

Audited commit `3a87cb942a6656c0fc1eb4cffacfa4da4ebe13d0`. Scope: all 49 registered attempts preceding active Qualification V11, including failed and queued attempts. V11 untouched. All 49 primary evidence pointers now resolve; 30 repaired, preserving legacy descriptions. Earlier Session 1 CE V3 registry startup status corrected to terminal ERROR using existing terminal log. Original evidence files retained without rewrite.

[Machine-readable audit](audit.json) includes every preexisting evidence blob path, byte count and Git object SHA, every attempt's evidence files and known gaps. Six queued qualification cancellation records added; these are retrospective confirmation records, not synthetic execution logs.

## Durable evidence boundaries

- GPU terminal logs and structured results for executed qualification V2, V3, V6 and V7 already on master. Optimization-lab and legacy runs preserved.
- Checkpoint/evidence datasets remain private. No private weights, raw data, signed URLs or credentials mirrored to GitHub.
- Early Smoke V1/V2 and Test5 V4 full original logs remain unavailable. Archived summaries/diagnostics retained. Numeric version-label requests did not resolve earlier Kaggle sessions. Separate output file bytes (e.g. detailed metrics, traces, GPU telemetry, sample ledgers) cannot be fetched through the current connector's signed-URL-only response and container DNS failure. These are indexed in existing observed-results records, not represented as mirrored files.
- The active V11 run is excluded. Archive terminal results when it ends, including failed gates and all accessible logs; never promote without explicit gate evidence.

This is a best-effort evidence audit, not a claim of full byte-level historical completeness.

## Supplemental archival records

- [CPU CI log index](ci/index.json): six successful validation workflow logs, redacted for temporary URLs and credentials.
- Private evidence dataset metadata and latest version inventories: [V2](remote/qualification-v2.json), [V3](remote/qualification-v3.json), [V6](remote/qualification-v6.json), [V7](remote/qualification-v7.json). These are pointers and file listings, not a byte-level mirror of private artifacts.
