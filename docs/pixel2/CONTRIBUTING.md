# Pixel 2 branch policy

- Canonical integration/base branch for **all Pixel generations**: `master`.
- The owner explicitly authorized consolidation into `master` on 2026-12-09. This supersedes the former separate Pixel 2 branch policy. Preserve all historical commits, pinned experiment revisions and legacy Pixel 1 code; do not force-push or rewrite history.
- Start feature/research/fix branches from the Pixel 2 integration branch, e.g. `pixel2/<topic>`. Merge reviewed changes via PR **into `master`**; remove short-lived merged branches after verifying ancestry and open PRs. Never PR a branch into itself; if changes are already on integration, they are already incorporated.
- Follow [mandatory recording and reproducibility rules](rules.md). Preserve original experiment source snapshots, available terminal evidence and every attempt identity, including cancelled, queued, active and duplicate attempts. Keep active snapshots labeled as nonterminal; finalize the record when terminal.
- Do not claim production readiness until exact shared code, config, real-data manifest, inherited initialization, runtime and persistent recovery have passed the readiness gate.
- Update HANDOFF.md when pausing work. Include verified results, decisions, open issues and exact next action. Keep credentials and signed URLs out of commits.
