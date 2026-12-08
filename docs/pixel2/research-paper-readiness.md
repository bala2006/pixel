# Research-paper readiness — mandatory Pixel 2 completion scope

Approved 2026-12-09. This is a prospective research and evidence plan, not a claim that the hypotheses are proven. It applies to both Flash and Pro and to the entire generation-2 lineage. The goal is a reproducible evidence package sufficient to write a defensible research paper by the end of Pixel 2 training and evaluation. A failed or null hypothesis is a valid finding; do not redefine success to conceal it.

The [mandatory recording and reproducibility rules](rules.md) define exact file contracts and archival workflow for all evidence.

## Working paper and contribution

Working title: **Pixel 2: Compute-Constrained Knowledge Transfer and Nested Mixture-of-Experts Training for Compact Language Models**.

Core question: under a fixed modest compute budget, how much does inherited initialization, knowledge transfer and staged data training improve compact nested students relative to suitable controls, and what quality/efficiency trade-off do the Flash and Pro inference modes offer?

Candidate contributions, not yet established novelty:
- A reproducibly specified shared-backbone nested MoE with selectable expert budgets.
- Empirically evaluated teacher-weight inheritance, compression and recovery methods under resource constraints.
- Staged foundation/knowledge recovery and transparent failure analysis, including generation collapse and recovery.
- Measured quality, training efficiency and on-device deployment trade-offs where implemented.

Do not claim novel architecture merely because it uses nested experts. Compare against primary literature on MatFormer, nested/elastic MoE, MobileLLM, small-language-model data recipes (e.g. SmolLM2), weight transfer and distillation; verify bibliographic metadata, dates, methods, licenses and actual differences before writing claims. Maintain a related-work matrix with direct primary-source references and novelty assessment. No guaranteed acceptance or teacher equivalence.

## Evidence questions and minimum controls

Pre-register hypotheses, primary metrics, data split, seed(s), budget, stop criteria and analysis before running confirmatory experiments. Earlier exploratory runs remain exploratory. Save all variants, including failures. Compare changes from the same checkpoint unless initialization itself is the experimental variable. Match tokens and hardware/wall-clock or compute as appropriate; if constraints conflict, report both and separate comparisons. Count teacher generation, failed runs, initialization, recovery, preprocessing and evaluation separately; distinguish a planned 24h GPU-session budget from actual GPU-hours (two devices), quota accounting and total project compute.

| ID | Hypothesis/question | Required comparison and evidence | Priority |
|---|---|---|---|
| R1 | Inherited weights improve sample/compute efficiency | Same architecture/tokenizer/data order/objective, random initialization vs inherited; learning curves at equal token and compute checkpoints, held-out CE and task scores | Core |
| R2 | Nested MoE offers a useful quality/efficiency frontier | Pixel 2 vs dense control matched on total parameter budget and separately active compute/latency when feasible; Flash vs Pro and fixed-route ablation; report actual parameters, expert use and quality | Core |
| R3 | Transfer and KD add value beyond ground-truth CE | CE-only vs conventional KD vs proposed inheritance/transfer method; factorial or carefully isolated comparisons, matched starting state and data; teacher cache and compute cost accounted | Core |
| R4 | Staged curriculum improves outcomes vs ordinary mixture | Same starting state, same aggregate token budget and source mixture, staged ordering vs mixed ordering; track retention, per-domain gains and forgetting | Core |
| R5 | Operational recovery is reliable and efficient | Restore independent remote checkpoint, verify bytes and state, same next batch and controlled update parity; inject publication failure and confirm subsequent local saves and recovery; report end-to-end throughput and overhead | Core reproducibility |
| R6 | Quantized compact models provide practical on-device trade-offs | FP16 vs INT4 on same weights and evaluation settings; actual native Android device, batch-1 prefill/decode, latency p50/p95, RAM/storage, energy/thermal conditions, accuracy degradation | Required for mobile claims |
| R7 | Long-context, vision and agent abilities transfer effectively | Context length sweep with position-sensitive retrieval; held-out vision/OCR/grounding and tool/agent tasks, verified outcomes and failure modes; compare applicable teachers and ablations | Required only for corresponding claims |

Prioritize a small number of rigorous matched controls over many incomplete experiments. Use archived Tests 1–14 and recovery V1–V7 for pilot design, not as a substitute for confirmatory matched comparisons. Prefer at least 3 independent seeds for key conclusions, or report actual seed count, paired uncertainty and explicitly limited generalization if compute prohibits repeats. Never treat correlated Flash/Pro outputs as independent runs. No post hoc tuning on final test sets. Do not extend or launch GPU sessions without explicit user authorization; if resources are insufficient, mark the corresponding claims unsupported and narrow the paper.

## Evaluation protocol and metrics

Freeze independent, contamination-audited train/dev/test splits and evaluation prompts before final evaluation. Pin dataset/teacher/tokenizer revisions and scoring code. Keep raw results with prompt IDs, expected outputs, actual generations, exact evaluator settings and per-example correctness. Use one consistent evaluation harness and decoding configuration across compatible models; where tokenizers differ, report comparable task accuracy and appropriately normalized likelihood, not naive perplexity ratios.

- Foundation: held-out next-token CE/PPL by domain, coherent generation, repetition, length/termination, contextual factual QA exact match and F1 with appropriate strict and lenient scoring clearly distinguished.
- Knowledge: curated independent math (e.g. GSM8K), science (e.g. ARC-Challenge), general knowledge (e.g. MMLU/MMLU-Pro where feasible), programming (e.g. HumanEval/MBPP with sandboxed functional evaluation), reasoning and instruction following (e.g. IFEval). Benchmark selections subject to verified licenses, contamination assessment and compute.
- Report Flash, Pro, applicable pinned LFM 350M/230M teachers, relevant dense/random controls, and vision teacher only if used. Published scores alone are not matched baseline results. Include raw scores, confidence intervals (paired bootstrap over independent examples where appropriate), effect sizes, sample counts, failures and per-domain results. No PPL-to-intelligence conversion or selective reporting.
- Architecture: count actual total/active parameters from implementation, memory residency, routing distributions, expert collapse, measured FLOPs or clearly labeled estimate. Report Flash export pruning separately from runtime active experts. For long context report lengths actually tested, no 64K claim until validated.
- Systems: supervised tokens and unique input tokens separately, cumulative accounted tokens vs newly processed, actual wall-clock throughput inclusive/exclusive of evaluation/checkpoint overhead, allocated/reserved GPU memory, host RAM/disk, utilization/temperature, retries, failed work and real GPU hours. Separate training throughput from device inference throughput.
- Safety and ethics: evaluate unsupported factual answers, unsafe/invalid tools, permission boundaries and failure recovery for agent claims. Document dataset provenance, redistribution permissions, privacy, environmental/compute limitations and known model failure modes.

## Research evidence package (deliverables)

Maintain versioned artifacts under docs/pixel2 and experiments/pixel2; large binary weights and exact source/sample ledgers stay private on Kaggle until legal and release review. For each completed/cancelled experiment record hypothesis ID, run/version, timestamp/timezone, code commit, config, dataset hashes/revisions/mixture and actual token proportions, sample order/seed/cursor provenance, teacher identifiers, environment/dependency versions, hardware, checkpoint lineage/SHA and full optimizer/scheduler/scaler state, metrics, errors and decision. Provide sanitized reproducibility instructions, data manifests (not unauthorized copies), immutable results JSON/CSV, scripts to regenerate tables/figures, and access/availability statement. Document any private/non-releasable artifact and how qualified independent verification can be arranged.

Paper package:
- Abstract, introduction/research questions, verified related work, architecture diagram, mathematical objective/transfer derivations, algorithm pseudocode, training/evaluation methodology.
- Tables: model sizes/compute, teacher/student/control scores, matched ablations, dataset allocation, resource usage, failure and recovery.
- Figures: learning curves vs supervised tokens and wall time, quality vs active/total parameters/latency, expert utilization, per-domain retention, checkpoint reliability and optional device profiling.
- Discussion, limitations, negative results, threats to validity, ethics/data licenses, reproducibility checklist and references.
- Model/data cards, configuration snapshots, test harness and reproducible analysis scripts. Versioned claim-to-evidence matrix for every quantitative and qualitative claim.
- Final manuscript outline and evidence bundle ready for paper drafting; assess suitable venue after results, with authorship/contribution, institutional policies and disclosure requirements checked. Publication and peer review are separate from training completion.

## Session integration and exit criteria

1. Session 1: continue active V3 unchanged while healthy; archive final checkpoint and independently verify recovery; characterize foundation quality, failures and compute usage. Existing probes are exploratory. Freeze final evaluation protocol before using new test results. No separate experiment interrupts active job.
2. Session 2: user-approved broader knowledge mixture (proposed allocation 25% math, 20% science, 20% general education, 15% programming, 10% reasoning, 5% contextual QA, 5% coherence; exact sources, token/loss proportions, licenses and versions to validate). Reserve budget for matched small controls and replay/retention evaluations; do not silently change objective or use test labels.
3. Session 3: targeted recovery and evidence-driven instruction/tool/vision work, quantization and deployment evaluation where feasible. Allocate compute to core R1–R4 baselines rather than unsupported scope expansion. Separate evaluation from training and account all additional compute. Historical training schedule is superseded where inconsistent by current approved handoff.
4. Final research gate: no paper-ready label until evidence inventory is complete for the selected scope, independent evaluation and claim-specific controls exist, discrepancies and negative results disclosed, hashes/reproduction commands checked and plots/tables generated from saved data. Record core items as PASS / NEGATIVE RESULT / INCONCLUSIVE / NOT RUN with reasons. A technically complete model is not necessarily a research-ready paper. If time/quota prevents a gate, document the missing evidence and restrict manuscript claims; do not fabricate or assert proofs of empirical hypotheses.

## Initial evidence register

| Item | State |
|---|---|
| Architecture and inherited transfer pilots | Exploratory; see architecture, distillation and Tests 1–14 |
| Recovery V1–V7 and smoke | Archived; quality failures and partial improvements documented |
| Production checkpoint 10532 | Archived metrics checksum verified; 41,145,059 accounted tokens, small repeated probes, not independent final evaluation |
| Production V3 | Running at last recorded snapshot; restoration and new checkpoint fallback not yet independently confirmed |
| Matched confirmatory baselines R1–R4 | Pending; audit historical experiments for reusable evidence |
| Final benchmark suite, uncertainty and claim matrix | Pending |
| Mobile/vision/long-context/agent claims | Pending implementation and evaluation |
| Manuscript-ready evidence bundle | Pending |

See [current production handoff](runs/session1-ce-production-2026-12-09/README.md), [training plan](training.md), [experiment index](runs/README.md) and [research handoff](HANDOFF.md).
