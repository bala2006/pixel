# CPU cursor validation — observed result

- Candidate commit: `e6a1ea22b8f124187db8a1292f63c67cf9e582a1`.
- [GitHub Actions run 48266628762](https://github.com/bala2006/pixel/actions/runs/48266628762), job 148173591029; conclusion `success` (observed via GitHub API).
- Compileall, Pixel 2 suite, legacy suite and registry/claim reference validator all completed with success.
- Raw pytest progress lines contain 27 and 59 dots respectively, each at 100%; no failure marker in those lines. The log does not contain a separate pytest numerical summary.
- Python 3.11.18, torch 2.15.0+cpu, numpy 2.4.6, pytest 9.2.0; exact dependency lock and full runner image digest unavailable.
- Decision: keep cursor correctness change for the unified prepared trainer; no GPU throughput or model-quality claim. Deep copying rows may add host overhead; measure before optimizing further. No checkpoint identity, model architecture, optimizer or training mixture changed. Fresh GPU process, remote restore and streaming validation remain blocked pending authorization and implementation.
- Kaggle V2 status was independently queried and returned CANCEL_ACKNOWLEDGED; no launch, restart or publication performed. Baseline step 11886 unchanged.

The selected original log lines are preserved in execution.log.txt; this is an excerpt, not a complete execution log. The original workflow link above provides the full available log while retained.
