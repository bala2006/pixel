# Pixel 2.0 research handoff

**Research experiment archive:** [Run registry, raw metrics, logs and charts](runs/README.md). Follow the [recording protocol](runs/PROTOCOL.md) for every Kaggle version.

Snapshot: 2026-12-07. This is a proposal and experiment record, not a completed model or a verified performance claim. Existing Pixel 1.x code remains untouched.

## Goal
Build an independent local Android intelligence platform, not a Nyro-specific model. Nyro is an optional SDK consumer. Target two nested multimodal models: Flash ~150M and Pro <=200M **including vision**, sparse active text weights, mixed INT4 deployment, autonomous Android actions and general conversation/reasoning. Target exceptionally high single-stream decode throughput on phones (Flash 2,000 output tokens/s, Pro 1,000 as stretch goals, not expected or measured results). Prefer low time-to-first-action, task completion, energy and RAM over token-rate marketing.

## Decisions
- Teachers: LiquidAI/LFM2.5-350M (text), LiquidAI/LFM2.5-VL-450M (vision), LiquidAI/LFM2.5-230M (compact text). Transfer knowledge into a genuinely smaller student; do not ship all teachers or retain a 350M dense backbone. No guaranteed lossless knowledge transfer.
- Joint nested family, DeepSeek-inspired fine-grained routed and shared experts; compare dense and sparse controls on real hardware. Train and deploy only the chosen student architecture.
- Context: Flash 8K normal / 32K extension target; Pro 16K normal / 64K extension target. Earlier 128K/272K ideas are deferred research, not required for initial deployment. Persistent task state supports long tasks without retaining all observations.
- Three separate eight-hour Kaggle sessions (24h total). Run bounded 5–10 minute preflight on exact production code and data before each session. Do not launch a long run while smoke tests fail.
- Independently implement Android runtime/SDK; neural model makes decisions, OS-authorized runtime executes, verifies observations, enforces user consent/permissions. Never rely on Nyro code.
- Actual teachers use the LFM Open License; verify exact repository license terms and redistribution/attribution obligations before publishing derivatives. Preserve provenance. Do not imply independent foundation pretraining.

## Read next
1. [Architecture and mobile objectives](architecture.md)
2. [Mathematical compression and training objective](distillation.md)
3. [Training and evaluation plan](training.md)
4. [Kaggle experiment log and next actions](kaggle-status.md)
5. [Exact archived V2 Kaggle script](experiments/smoke-v2.py) — known failing snapshot, not production code.

## Immediate next action
Fix the V2 unsupported Tensor.maximum_ call, rerun bounded regression, verify checkpoint resume and finite updates. Then integrate real vision teacher and full-size model tests, measure teacher retention, and only then launch the first eight-hour session. No overnight training has been started.
