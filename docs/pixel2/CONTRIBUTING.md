# Pixel 2 branch policy

- Canonical integration/base branch for **all generation-2 Pixel models**: `pixel-2-research-plan`.
- `master` is separate; do not open Pixel 2 pull requests targeting it, merge Pixel 2 into it, force-push, or reset it. Historical PRs already merged there are not reverted.
- Start feature/research/fix branches from the Pixel 2 integration branch, e.g. `pixel2/<topic>`. Merge reviewed changes via PR **into `pixel-2-research-plan`**. Never PR a branch into itself; if changes are already on integration, they are already incorporated.
- Follow [mandatory recording and reproducibility rules](rules.md). Preserve original experiment source snapshots, available terminal evidence and every attempt identity, including cancelled, queued, active and duplicate attempts. Keep active snapshots labeled as nonterminal; finalize the record when terminal.
- Do not claim production readiness until exact shared code, config, real-data manifest, inherited initialization, runtime and persistent recovery have passed the readiness gate.
- Update HANDOFF.md when pausing work. Include verified results, decisions, open issues and exact next action. Keep credentials and signed URLs out of commits.
