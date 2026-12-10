# V24 parent validation correction

Source 150d15c89d711e5bf42d3fdd6bafedafd23f85dc. [Plan](../../../v23-parent-envelope-fix.md). Owner authorized immediate eight-hour retry. V23 archived quality event included stage metadata not present in persisted summary. Strip only known stage envelope, compare all actual fields and validate checkpoint identity, replay and quality. Preserve exact buffered iterator, flat checkpoint publication <=900s, all safeguards. Tests on real archived V18 payloads. Preferred step12125, fallback step12062 only if verification fails. Actual failed V23 line unconfirmed; GPU recovery and publisher runtime pending. No guarantee of eight-hour completion.

## Submission

Kaggle accepted kernel150752625 version24. Status not yet reported. Canonical notebook cells match. CPU CI48525527870 passed, PR27 merged. Actual GPU allocation, checkpoint verification and sustained training pending.

## Cancellation

Provider CANCEL_ACKNOWLEDGED, no logs, GPU quota unchanged. No new runtime error evidenced. Evidence dataset lookup denied, absence not independently verified. Same corrected notebook retried as V25.
