# Pixel 2 — mandatory research, recording and reproducibility rules

Effective 2026-12-09. Applies to every human or AI contributor, every experiment and production attempt, and both Pixel 2 Flash and Pro. Read this file, [research scope](research-paper-readiness.md), [training plan](training.md), [handoff](HANDOFF.md) and [branch policy](CONTRIBUTING.md) before work. These rules supersede older archive rules that excluded cancelled runs. Scientific evidence must survive conversation loss, notebook termination and contributor changes.

## 1. Non-negotiable principles

- Record evidence as work happens, not only when results look favorable. Preserve negative, null, failed, cancelled, queued, duplicate and interrupted attempts; distinguish run state from scientific outcome. No fabricated metrics, reconstructed logs masquerading as originals, or silent deletions.
- Pin code/config/data/model identities. A claim without a source artifact, reproducible calculation or explicit mathematical derivation is unverified. Distinguish measured, calculated, estimated, proposed and missing evidence. Record uncertainty.
- Flash and Pro share a backbone and checkpoint in the current implementation. Identify route configuration, expert budget, actual active/total parameters, checkpoint and export for each; never double-count shared weights, tokens or correlated samples as independent experiments.
- Respect the authorized GPU budget and session limits. Never launch duplicate writers to a private dataset. Do not interrupt a healthy run merely for documentation. Never claim that a running status proves progress or a remote listing proves model-byte integrity.
- All durable research records, reproducibility scripts and permissible results must be committed to GitHub. Never commit credentials, signed URLs, private personal data, unauthorized dataset contents or large private model binaries. Preserve these externally when permitted, with exact version, immutable hash, size, access and recovery instructions in GitHub. Reproducibility cannot be called complete if essential artifacts are inaccessible.

## 2. Required repository layout and file contracts

Use existing historical paths for legacy evidence. New runs use the following canonical layout under repository-root `research/pixel2/`; original `docs/pixel2/` evidence is not relocated. Use lowercase kebab-case identifiers, UTC ISO-8601 timestamps, explicit schema versions and units. One immutable attempt directory per notebook version/run, never overwrite an earlier attempt. Registry keys include experiment ID, attempt ID and actual provider run/version. Historical scientific definitions and this rules file remain under `docs/pixel2/`. New `runs/`, `paper/` and registry records are under `research/pixel2/`; use links back to the exact legacy evidence. The canonical top-level entry points are `RULES.md` and `STATUS.md`.

| File/path | Required contents |
|---|---|
| `rules.md` | This governing protocol and its revision history |
| `research-paper-readiness.md` | Research questions, hypotheses, controls, deliverables and evidence gates |
| `architecture.md`, `distillation.md`, `training.md` | Versioned mathematical definitions, algorithm decisions, data/training plans, assumptions and changes |
| `HANDOFF.md`, `kaggle-status.md` | Most recent verified state, links, active jobs, latest durable checkpoint, missing evidence, authorized next action; historical snapshots labeled |
| `runs/registry.json`, `runs/README.md` | Index every attempt and status, source/config/checkpoint/evidence links; chronological navigation |
| `runs/<experiment-id>/<attempt-id>/README.md` | Objective, prior hypothesis, methods, exact identity, result, comparison, failure analysis, decision, limitations |
| `.../run.json` | Schema version, IDs, state, UTC start/end, parent run/checkpoint, commit SHA, exact notebook version/URL, seeds, hardware, authorized and actual budget, reason for cancellation/failure |
| `.../config.json` | Effective hyperparameters, precision, batch/rank/world size, sequence length, optimizer/scheduler/scaler, objective weights, routing and both variants' settings; no secrets |
| `.../environment.json` | OS/image digest, Python, CUDA/driver/NCCL, GPU IDs/types/capacity, package versions, dependency lockfile path and hash, platform runtime; redact sensitive identifiers |
| `.../data-manifest.json` | Source/config/split/revision/license, filtering, dedup, tokenization and packing, tokenizer hash, ordered sampling algorithm/seeds, row/document/token counts, planned and actual mixture, train/dev/test isolation, private ledger references |
| `.../model-manifest.json` | Teacher revisions/hashes, inherited initialization, architecture/source hash, parameter counts and active-count definitions by variant, route/expert settings, quantization/export identity |
| `.../checkpoints.json` | All scheduled/actual saves, step, tokens, parent SHA, local/remote path and dataset version, bytes, SHA-256, sidecar, verification level/result, failure/retry and recovery details |
| `.../events.jsonl` | Chronological structured events (schema below); deduplicate repeated stdout lines by event identity without destroying raw original evidence |
| `.../execution.log.txt` | Original available logs, sanitized for secrets/private content; mark gaps, truncation and redaction, not synthetic reconstruction |
| `.../metrics.jsonl` and/or `metrics.csv` | Per-update metrics where recorded and time-sampled system metrics; clearly label sample frequency and missing values |
| `.../evaluation/flash.jsonl`, `.../evaluation/pro.jsonl` | Per-example prompts/IDs, references, generations, scores, decoder parameters, split and exact checkpoint; omit or securely reference restricted raw content |
| `.../evaluation/summary.json` | Aggregate scores by model, task/domain, sample count, scorer version, uncertainty and failures; include comparable teacher/control outputs separately |
| `.../artifacts.json` | File/URI, version, bytes, SHA-256, format, license/access, verification method and retrieval command for all referenced artifacts |
| `.../REPRODUCE.md` | Exact checkout, environment setup, data preparation, train/eval/restore/analysis commands, budget, expected tolerances, prerequisites and known blockers |
| `.../decision.md` | Keep/reject/defer outcome, comparisons and trade-offs, claim IDs, deviations from plan and next action |
| `paper/claims.json`, `paper/README.md` | Versioned claim-to-evidence register and final manuscript/evidence index; status and limitations for every proposed result |
| `paper/related-work.md`, `paper/bibliography.bib` | Verified primary citations, methods, novelty comparison, license/metadata checks |
| `paper/tables/`, `paper/figures/` | Versioned table/figure outputs plus source metric IDs, units, uncertainty and script/config provenance |
| Repository `experiments/pixel2/`, `configs/pixel2/`, `scripts/` | Exact executable source, pinned configs, evaluator/analysis/validation scripts and reproduction commands; preserve original executed snapshots |

A required file can be explicitly marked unavailable/not applicable with reason in the attempt README and artifact inventory, rather than inventing content. Never imply an absent file exists. Legacy attempts need not be rewritten: audit gaps, add provenance links and use the canonical layout prospectively.

## 3. Before launching any experiment

1. Define a unique attempt ID, research question/hypothesis ID, exploratory vs confirmatory status, control/variant, expected mechanism, primary and secondary metrics, pre-specified analysis, acceptance/stop criteria, seed and authorized budget. Commit the plan before a confirmatory run. Record deviations afterward.
2. Freeze source commit and exact executable notebook, effective config, model and parent checkpoint hashes, tokenizer and dataset revisions/splits/licenses, ordered data sampling and evaluation harness. Separate train/dev/test. Use fresh held-out examples for final claims.
3. Record environment and dependency versions, hardware, compute budget, exact setup and launch commands. Verify parent state and dataset compatibility; do not silently reset optimizer or scheduler.
4. Run appropriate readiness checks (finite loss/gradients, real data, memory, causal behavior, resume/replay, save/failure handling) or document an explicitly authorized waiver and residual risk. A waiver is not a test pass.
5. Check all active runs and GPU quota; single writer per checkpoint lineage; exact notebook version/source match after submission. Record submission even if queued or cancelled before the first update.

## 4. During training and evaluation

Use event records with at least `schema_version, run_id, attempt_id, utc, elapsed_s, event_id, stage, rank, step, checkpoint_sha256` (null when not yet known), and event-specific data. Preserve originals; never infer a missing event from expected code behavior.

Training ledger for every successful optimizer update: global update index, rank, exact ordered row source/revision/ID or content hash and token IDs or private ledger pointer, label mask/start, sampling index, sequence length, raw/padded/supervised token counts, per-source counts, actual loss weights, Flash/Pro loss components where instrumented, LR, pre/post-clip gradient norms where measured, scaler, retries/skips, elapsed time. Record failed attempts separately and avoid double counting. Save RNG/cursor/pending tokens for exact replay. If any component was not instrumented, explicitly mark unavailable; do not extrapolate from a combined loss.

System telemetry on a documented interval: both GPUs utilization, memory allocated/reserved/peak, temperature/power if available; CPU/host RAM, free disk, data loader timing, tokens/sec (denominator and inclusive/exclusive overhead), communication/evaluation/save/upload time. Track actual GPU-device-hours and quota usage separately, including failed attempts and duplicate submissions. Record training vs inference separately.

Evaluation: at each scheduled probe or milestone, record exact checkpoint and step of evaluation (not just associated save step), frozen prompt set and decoding/seed/scorer settings, actual generated text and per-example result for each variant, task/domain CE/PPL and accuracy, strict vs lenient scores, repetition/termination and resource measurements. Never call next-token improvement equivalent to intelligence improvement. Distinguish development probes from final independent test. Retain controls and teacher outputs using matched settings; document incomparable tokenizers, budgets or prompts.

Checkpoint cadence: schedule 15-minute local atomic full-state saves for active production plan and final save with time headroom. Record actual timestamps and missed intervals. SHA-256 model, sidecar, manifest and telemetry; upload to private versioned dataset, lightweight remote confirmation (inventory/metadata/hash where measured), retain at least two local generations where safe; retain unpublished ledgers and retry on failures. Mark states LOCAL_ONLY / UPLOADED_UNCONFIRMED / REMOTE_METADATA_CONFIRMED / FULL_BYTES_VERIFIED / RESTORE_VERIFIED explicitly. Full checkpoint bytes and payload identity must verify on recovery. Local-only data is ephemeral and not guaranteed durable. Record disk pruning and every failure. Preserve prior remote versions.

## 5. After every attempt or meaningful milestone

- Fetch actual provider status and available logs, checkpoint inventory and saved metrics. Inspect relevant artifacts, not just generated filenames. Record missing live logs and possible lag; never invent current step.
- Archive new evidence promptly on a feature branch; update registry and handoff. During active runs, record snapshots as new evidence becomes accessible; do not duplicate raw histories or interfere with GPU training. Once terminal, finalize attempt status and preserve actual logs, including errors/cancellation and duplicate versions.
- Compare against preregistered metrics/controls; record per-variant results, sample size, confidence intervals or their absence, compute spent, trade-offs, surprising failures and next action. No cherry-picking. Use immutable result files; corrections append a dated erratum referencing superseded record.
- Validate JSON/CSV schema, file links, checkpoint/manifest IDs, counts, units and checksums where accessible; check no secrets or prohibited content before commit. Run tests when executable changes are made. State unrun checks; never say CI passed without result.
- For reproducibility: independent fresh-process or notebook restore and replay of next batch/update, verify tolerance and exact artifacts; regenerate summary tables/plots from raw records. Track deviations in `REPRODUCE.md`. A single matching scalar or embedding is not full-state bitwise proof.
- Commit source and evidence with meaningful messages referencing attempt/claim ID. Open PR targeting `master`, review changes, verify merge SHA and update handoff. If already integrated, link existing commit. Remove redundant merged branches only after verifying ancestry. Preserve immutable experiment pins; no history rewrites.

## 6. Claim evidence and paper gate

Each claim record needs `claim_id, text, variant, hypothesis_id, status, evidence_paths, checkpoint_ids, code_refs, comparator, metric_definition, sample_count, uncertainty, limitations, reproduction_status`. Allowed status: PROPOSED / EXPLORATORY / SUPPORTED / NEGATIVE_RESULT / INCONCLUSIVE / NOT_RUN / SUPERSEDED. Unsupported claims stay out of abstract/conclusion. Formal mathematical results require assumptions, derivation and independently checked implementation equivalence; empirical findings require measured controls and uncertainty, not a claim of universal proof. Related-work references must be primary and verified; record actual novelty differences, not invented citations.

At final gate check each core research question R1–R5; optional deployment/long-context/vision/tool claims R6–R7 only if measured. Confirm matched baselines, independent evaluation, actual seeds, statistics, reproducible plots/tables, model/data cards, failure and compute records, source/dependency/data manifests, recovery instructions, ethics/license review, known limitations, manuscript outline and complete claim matrix. If resources limit experiments, explicitly narrow the paper and mark incomplete evidence; never mark missing work as complete. No guarantee of publication acceptance.

## 7. Current transition and precedence

These rules govern new work immediately. Existing Session 1 V3 is not modified or restarted by this document. Existing archived records remain historical evidence; gaps are flagged, not fabricated. At next accessible checkpoint and session end, record actual evidence using this protocol; integrate new required instrumentation only at a safe authorized transition. Public repository receives permissible sanitized evidence and exact provenance; private binaries and restricted ledgers remain in versioned private storage.

Revision history: 2026-12-09 initial mandatory research-recording protocol, applies to Flash and Pro.
