# Pixel — Project Memory

## What this project is
Pixel 1.0: a ~10M-parameter reasoning-oriented language model, research prototype first.
Docs: `pixel_prd.md` (requirements), `plan.md` (phases), `ARCHITECTURE.md` (repo design).

## Working preferences (important)
- **Keep the codebase small.** The user rejected an early architecture as "too big".
  Do NOT propose registries, callback frameworks, nested config groups, telemetry
  packages, dashboards, or generic experiment runners unless a real need exists.
- **Design must be research-grounded.** Cite primary sources (arXiv papers, reference
  implementations) and state what the evidence does and does not support at 10M params.
  Do not present techniques that work at billion-parameter scale as proven here.
- **Be explicit about what is proposed vs verified.** Mark arithmetic as arithmetic,
  and never imply a model was trained or benchmarked when it was not.
- **Flag requirement conflicts instead of silently resolving them.** The PRD and plan
  disagree in places (see below); surface the conflict and propose a resolution.

## Known conflicts between PRD and plan
- Hardware: PRD says RTX 4050 6GB primary; plan says Kaggle 2xT4 16GB.
  DDP replicates the model — it does not pool VRAM.
- GQA: plan's dense baseline already includes GQA, but EXP-01 is described as
  "adding GQA". Name the control `dense-gqa`; label an MHA control separately.
- The PRD leaves the working-memory read/write equations and the recurrent core's
  size/composition unspecified. These must be defined before freezing their budget.

## Fixed model constants (PRD)
vocab 8192, hidden 256, 6 layers, ctx 512, 8 Q heads / 2 KV heads / head_dim 32,
RoPE, RMSNorm, tied embeddings + LM head, MoE 8 experts top-2 + 1 shared expert,
4 reasoning passes, 8 memory slots. Budget: 10,000,000 parameters.

## Conventions
- Experiment IDs: `PX-NNN`; run dirs `runs/PX-NNN-seedN-rNN/`.
- Checkpoints at optimizer-step boundaries; save optimizer/scheduler/scaler/RNG/sampler.
- Select on validation, never on test.
- Compare at equal tokens AND at equal GPU-hours (recurrence separates these).
