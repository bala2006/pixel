# Pixel 1.0 — Development & Research Plan

**Project:** Pixel 1.0
**Target:** ~10M-parameter reasoning-oriented language model
**Primary training environment:** Kaggle, 2× NVIDIA T4 16GB
**Initial context:** 512 tokens
**Primary objective:** Maximize useful intelligence per parameter and per GPU-hour

---

# 1. Mission

Build a small language model that is substantially more capable than a conventional dense 10M GPT by combining:

* parameter-efficient architecture
* sparse expert routing
* parameter sharing
* recurrent reasoning
* compact working memory
* high-quality training data
* teacher distillation
* efficient optimization
* rigorous ablation testing

The project is a research experiment first and a model release second.

The most important question is:

> How much reasoning and language capability can be obtained from approximately 10M parameters when architecture and training are optimized specifically for parameter efficiency?

---

# 2. Hard Constraints

## 2.1 Model

Target:

```text
~10M trainable parameters
```

The implementation MUST automatically count parameters.

The model SHOULD remain below:

```text
10M + small implementation tolerance
```

unless an experiment explicitly overrides the budget.

---

## 2.2 Hardware

Primary:

```text
2 × NVIDIA T4
16GB VRAM each
```

The architecture MUST also remain runnable on a single 6GB RTX 4050 in reduced configurations where practical.

---

## 2.3 Training

Initial:

```text
FP16
DDP / multi-GPU
sequence length = 512
```

The training system MUST support:

* gradient accumulation
* checkpointing
* resumable training
* validation
* throughput measurement
* experiment logging

---

# 3. Development Philosophy

The project MUST NOT begin with one huge training run.

Instead:

```text
tiny experiment
      ↓
validate
      ↓
benchmark
      ↓
ablation
      ↓
select architecture
      ↓
long training
```

Never spend 10+ hours training an architecture that has not survived a small-scale test.

---

# 4. Project Phases

```text
Phase 0   Infrastructure
    ↓
Phase 1   Dense Baseline
    ↓
Phase 2   MoE
    ↓
Phase 3   Recurrent Reasoning
    ↓
Phase 4   Working Memory
    ↓
Phase 5   Data + Distillation
    ↓
Phase 6   Optimizer Experiments
    ↓
Phase 7   Combined Pixel
    ↓
Phase 8   Long Training
    ↓
Phase 9   Final Evaluation
```

---

# 5. Phase 0 — Infrastructure

## Goal

Create a reliable training and evaluation system before optimizing the model.

## Deliverables

```text
Tokenizer
Dataset pipeline
Model framework
Parameter counter
Trainer
Checkpoint system
Evaluation framework
Experiment configuration
Logging
Profiling tools
```

## Required commands

```bash
python scripts/train.py --config configs/pixel_10m.yaml
python scripts/evaluate.py --checkpoint checkpoints/latest.pt
python scripts/benchmark.py --checkpoint checkpoints/latest.pt
python scripts/profile.py --config configs/pixel_10m.yaml
```

## Acceptance criteria

A tiny test model MUST:

* initialize
* tokenize data
* perform forward pass
* perform backward pass
* save checkpoint
* reload checkpoint
* generate text
* calculate validation loss

---

# 6. Phase 1 — Dense Baseline

Before using MoE, build a conventional approximately 10M model.

Purpose:

Establish the performance floor.

## Configuration

```text
~10M parameters
Dense FFN
GQA
RoPE
RMSNorm
tied embeddings
512 context
```

## Training

First run:

```text
10M–20M tokens
```

Second run:

```text
50M–100M tokens
```

## Metrics

Record:

```text
validation loss
perplexity
tokens/sec
GPU utilization
VRAM
GPU-hours
reasoning accuracy
```

This becomes:

```text
BASELINE-A
```

---

# 7. Phase 2 — MoE

Add sparse expert routing.

Initial:

```text
8 experts
Top-2 routing
1 shared expert
expert hidden size = 128
```

## Test

Compare:

```text
Dense
vs
MoE
```

using identical training tokens.

## Critical metrics

```text
loss
reasoning accuracy
tokens/sec
active parameters
VRAM
routing overhead
expert utilization
```

## Acceptance

MoE stays only if it provides a measurable advantage in at least one important metric without an unacceptable regression elsewhere.

Possible outcomes:

```text
MoE better → keep
MoE equal → investigate efficiency
MoE worse → simplify/remove
```

---

# 8. Phase 3 — Recurrent Reasoning

Introduce shared-weight reasoning passes.

Initial:

```text
4 reasoning passes
```

The same reasoning block weights are reused.

Test:

```text
1 pass
2 passes
4 passes
8 passes
```

using the same trained checkpoint where possible.

## Main question

Does additional computation improve reasoning?

Measure:

$$
\Delta Accuracy / \Delta Compute
$$

## Acceptance

Keep recurrent reasoning only if additional passes produce meaningful improvement.

---

# 9. Phase 4 — Working Memory

Introduce:

```text
8 memory slots
256 dimensions
```

Memory is updated during reasoning.

Test:

```text
No memory
vs
Memory
```

on:

* arithmetic
* logic
* multi-step transformation
* planning
* synthetic reasoning

## Required instrumentation

Track:

```text
memory norm
memory variance
state change per iteration
memory collapse
memory instability
```

---

# 10. Phase 5 — Training Data

This phase is likely to have a larger impact than small architecture adjustments.

Build a high-quality dataset pipeline.

## Initial mixture

Start approximately with:

```text
40% general language
35% reasoning
25% coding / knowledge / structured tasks
```

All percentages MUST remain configurable.

---

# 11. Data Processing Pipeline

```text
Raw data
   ↓
format validation
   ↓
language filtering
   ↓
quality filtering
   ↓
deduplication
   ↓
spam/corruption filtering
   ↓
category classification
   ↓
sampling weights
   ↓
tokenization
   ↓
packed training sequences
```

## Required dataset versions

```text
dataset-v0
dataset-v1
dataset-v2
```

Never overwrite training datasets.

---

# 12. Phase 6 — Reasoning Dataset

Create dedicated reasoning data.

Categories:

```text
Arithmetic
Algebra-like transformations
Logic
Deduction
Pattern completion
Symbolic manipulation
Planning
Code reasoning
Error correction
Self-verification
```

Prefer procedurally generated tasks where exact correctness is known.

Example:

```text
A > B
B > C

Question:
Is A > C?
```

Generate many structurally different instances.

The goal is to test generalization rather than memorization.

---

# 13. Phase 7 — Distillation

Use a stronger teacher model to produce high-quality training examples.

Pipeline:

```text
Problem
   ↓
Teacher
   ↓
Reasoning
   ↓
Verification
   ↓
Final answer
   ↓
Quality filter
   ↓
Pixel dataset
```

Distilled examples MUST be filtered.

Teacher-generated data SHOULD NOT automatically be assumed correct.

---

# 14. Distillation Experiments

Compare:

```text
A
Original data only

B
Original + distilled data

C
Original + verified distilled reasoning
```

Use equal token budgets where possible.

Measure:

```text
validation loss
reasoning accuracy
GPU-hours
```

---

# 15. Phase 8 — Multi-Token Prediction

Add auxiliary future-token prediction.

Main prediction:

$$
x_{t+1}
$$

Auxiliary:

$$
x_{t+2},x_{t+3},...
$$

Start conservatively.

Compare:

```text
Baseline LM
vs
LM + MTP
```

Keep only if it improves training efficiency or final capability.

---

# 16. Phase 9 — Optimizer Experiments

Baseline:

```text
AdamW
```

Experimental:

```text
Muon
```

Both MUST be trained using the same:

```text
architecture
dataset
token count
validation set
hardware
```

## Main comparison

Plot:

```text
Validation loss
vs
Training tokens
```

and:

```text
Validation loss
vs
GPU-hours
```

The second plot is particularly important for Pixel.

---

# 17. Phase 10 — Architecture Ablation Matrix

Run:

```text
EXP-00
Dense baseline

EXP-01
Dense + GQA

EXP-02
Dense + recurrent reasoning

EXP-03
MoE

EXP-04
MoE + shared expert

EXP-05
MoE + recurrent reasoning

EXP-06
MoE + memory

EXP-07
MoE + recurrent + memory

EXP-08
EXP-07 + MTP

EXP-09
EXP-08 + distilled data

EXP-10
Best architecture + Muon

EXP-11
Best architecture + optimized data
```

Every experiment gets a unique ID.

---

# 18. Small-Run Strategy

Do NOT start with hundreds of millions of tokens.

Use:

```text
10M token smoke test
        ↓
50M token comparison
        ↓
100M token architecture selection
        ↓
300M token serious run
        ↓
500M–1B token final run
```

This prevents wasting Kaggle compute.

---

# 19. Recommended Kaggle Training Schedule

## Run A — Smoke

```text
10M tokens
~minutes to under an hour
```

Purpose:

Verify:

* architecture
* routing
* gradients
* memory
* checkpointing

---

## Run B — Architecture

```text
50M–100M tokens
```

Run all important variants.

Expected purpose:

Select architecture.

---

## Run C — Refinement

```text
~300M tokens
```

Train the top 1–2 candidates.

---

## Run D — Final

```text
500M–1B tokens
```

Train the strongest candidate.

Actual wall-clock time MUST be estimated from measured tokens/sec from Run B/C rather than generic assumptions.

---

# 20. Throughput Benchmark

Before long training, run a dedicated benchmark.

Measure:

```text
tokens/sec
steps/sec
GPU utilization
GPU memory
CPU usage
data loading time
```

Run:

```text
1 GPU
2 GPU
```

Calculate scaling:

$$
S=\frac{T_{1GPU}}{T_{2GPU}}
$$

Ideal:

$$
S=2
$$

Actual will likely be below 2 due to:

* communication
* small model size
* routing overhead
* kernel launch overhead

The measured value MUST drive all subsequent time estimates.

---

# 21. Batch-size Search

Automatically test several configurations.

Example:

```text
microbatch:
1
2
4
8
16
```

per GPU, as supported by VRAM.

For each:

```text
tokens/sec
VRAM
GPU utilization
training stability
```

Select the highest stable throughput.

---

# 22. Gradient Accumulation Search

If memory prevents a large effective batch:

```text
microbatch × gradient accumulation
```

should be tuned.

Example:

```text
microbatch = 4
accumulation = 8

effective multiplier = 32
```

Exact values MUST be benchmarked.

---

# 23. Sequence Packing

Training data SHOULD use sequence packing to avoid wasted padding.

Bad:

```text
short example
[padding][padding][padding]
```

Preferred:

```text
example A | example B | example C
```

within the context window where training semantics permit.

---

# 24. Training Efficiency

Optimize:

```text
Tokenizer throughput
Data loading
Pinned memory
Prefetching
GPU utilization
Mixed precision
Fused kernels
Efficient attention
MoE dispatch
Checkpoint frequency
```

The goal is:

$$
\max \text{tokens/sec}
$$

subject to stable training.

---

# 25. Memory Optimization

Enable where needed:

```text
Activation checkpointing
Gradient accumulation
Mixed precision
Efficient attention
```

Do not enable every optimization automatically.

Benchmark:

```text
throughput
vs
VRAM
```

and select the best tradeoff.

---

# 26. Learning Rate Search

Do not immediately perform expensive hyperparameter sweeps.

First run a small grid:

```text
LR-A
LR-B
LR-C
```

on 10M–20M tokens.

Select the best candidates.

Then perform longer training.

---

# 27. Scheduler

Support at minimum:

```text
Warmup
Cosine decay
```

Potential future:

```text
constant
linear decay
```

Scheduler configuration MUST be externalized.

---

# 28. Gradient Stability

Monitor:

```text
gradient norm
loss spikes
NaN
Inf
expert routing instability
memory explosion
```

Training MUST stop or recover automatically when configured safety conditions trigger.

---

# 29. Initialization

Initialization MUST be deterministic given a seed.

Recurrent modules require particular attention to stability.

The implementation MUST test:

```text
activation magnitude
gradient magnitude
state magnitude
```

during the first training steps.

---

# 30. Reasoning Training Strategy

Use progressively harder reasoning.

```text
Level 1
single-step

Level 2
two-step

Level 3
three-step

Level 4
multi-step

Level 5
verification/self-correction
```

Do not flood the model with difficult reasoning examples at the beginning.

---

# 31. Curriculum Experiments

Compare:

```text
Random mixed data
vs
Curriculum
```

Use identical total training tokens.

Measure:

```text
learning speed
final reasoning accuracy
validation loss
```

---

# 32. Evaluation Pipeline

Every checkpoint SHOULD automatically run:

```text
Language
Arithmetic
Logic
Coding
Planning
Robustness
```

Evaluation reports:

```text
checkpoint
tokens trained
validation loss
task accuracy
tokens/sec
GPU-hours
```

---

# 33. Reasoning Benchmark

Create a fixed held-out benchmark.

It MUST NOT be used for training.

Keep at least:

```text
100–500 examples
```

per task category initially.

For synthetic tasks, generate separate:

```text
train seeds
validation seeds
test seeds
```

---

# 34. Generalization Tests

Do not only change the numbers.

Change:

```text
wording
ordering
surface structure
distractors
variable names
input lengths
```

The model should solve underlying patterns.

---

# 35. Conversation Evaluation

Use fixed conversations.

Measure:

```text
coherence
context retention
instruction following
consistency
response relevance
```

Focus on short conversations initially because the context window is limited.

---

# 36. Inference Benchmark

Measure:

```text
tokens/sec
first-token latency
VRAM
reasoning passes
```

for:

```text
1 pass
2 passes
4 passes
8 passes
```

Plot:

$$
\text{Quality vs Compute}
$$

This determines whether recurrent reasoning is useful at inference.

---

# 37. Compute Efficiency Metric

Main research metric:

$$
E_{capability}
=
\frac{C}{P}
$$

where:

* \(C\) = normalized capability score
* \(P\) = parameter count

Second metric:

$$
E_{compute}
=
\frac{C}{GPU\ hours}
$$

Third:

$$
E_{training}
=
\frac{\Delta C}{\text{additional tokens}}
$$

---

# 38. Architecture Selection Rule

Architecture selection MUST NOT rely on validation loss alone.

Candidate selection should consider:

```text
40% reasoning
25% language quality
20% compute efficiency
10% inference efficiency
5% stability
```

Weights can be changed, but the selection rule MUST be explicit before comparing candidates.

---

# 39. Expected Research Outcomes

Three possible outcomes are acceptable.

## Outcome A — MoE wins

Use sparse MoE in Pixel 1.0.

## Outcome B — Recurrent reasoning wins but MoE doesn't

Use dense/recurrent architecture.

## Outcome C — Simple dense architecture wins

Use the simpler model and document that MoE does not provide enough benefit at this scale.

The project MUST follow measured evidence.

---

# 40. Final Pixel 1.0 Candidate

The final model is expected to resemble:

```text
             PIXEL 1.0
                 │
        ┌────────┴────────┐
        ▼                 ▼
   Tied Embedding      Context
        │
        ▼
   6 Transformer Blocks
        │
        ├── GQA
        ├── RoPE
        ├── Top-2 MoE
        ├── Shared Expert
        └── RMSNorm
        │
        ▼
   Working Memory
        │
        ▼
   Shared Reasoning Core
        │
        ├── Pass 1
        ├── Pass 2
        ├── Pass 3
        └── Pass 4
        │
        ▼
    Tied LM Head
        │
        ▼
      OUTPUT
```

Only components proven useful through ablation should remain.

---

# 41. Recommended Initial Configuration

```yaml
model:
  vocab_size: 8192
  hidden_size: 256
  num_layers: 6
  max_seq_len: 512

attention:
  query_heads: 8
  kv_heads: 2
  head_dim: 32
  rope: true

moe:
  enabled: true
  num_experts: 8
  top_k: 2
  expert_hidden_size: 128
  shared_expert: true

memory:
  enabled: true
  num_slots: 8

reasoning:
  enabled: true
  iterations: 4
  weight_sharing: true

embeddings:
  tie_weights: true

training:
  precision: fp16
  optimizer: adamw
  sequence_length: 512
  gradient_checkpointing: false
```

This configuration is the **starting point**, not the final frozen configuration.

---

# 42. Experiment Naming

Use:

```text
PX-000
PX-001
PX-002
...
```

Each run must have:

```text
PX-ID
architecture version
dataset version
training tokens
optimizer
seed
hardware
```

Example:

```text
PX-014
architecture: moe-recurrent-memory
dataset: v2
tokens: 100M
optimizer: adamw
seed: 42
hardware: 2xT4
```

---

# 43. Checkpoint Naming

Example:

```text
pixel_v1_px014_step_100000.pt
```

or:

```text
pixel_v1_px014_100M.pt
```

---

# 44. Reproducibility

Every experiment MUST record:

```text
Git commit
Config
Dataset hash
Tokenizer version
Seed
CUDA version
PyTorch version
GPU model
Driver
Training tokens
Checkpoint
```

---

# 45. Experiment Report

After every significant experiment, save:

```text
experiments/PX-014/
├── config.yaml
├── metrics.json
├── training.log
├── evaluation.json
├── benchmark.json
├── loss_curve.png
├── reasoning_results.json
└── notes.md
```

---

# 46. Final Research Report

At the end of Pixel 1.0, document:

```text
1. Architecture
2. Parameter count
3. Active parameter count
4. Training tokens
5. Dataset composition
6. Optimizer
7. Training duration
8. Hardware
9. Peak VRAM
10. Tokens/sec
11. Validation loss
12. Reasoning results
13. Ablation results
14. MoE results
15. Recurrent reasoning results
16. Memory results
17. Distillation results
18. MTP results
19. Final model
20. Limitations
```

---

# 47. Immediate Execution Order

The actual implementation should proceed in this exact order:

```text
STEP 1
Create repository

STEP 2
Implement tokenizer

STEP 3
Implement dataset loader

STEP 4
Implement dense Transformer

STEP 5
Implement parameter counter

STEP 6
Train tiny smoke-test model

STEP 7
Train 10M dense baseline

STEP 8
Implement GQA + RoPE

STEP 9
Implement MoE router

STEP 10
Implement experts

STEP 11
Implement shared expert

STEP 12
Benchmark MoE vs dense

STEP 13
Implement recurrent reasoning

STEP 14
Benchmark 1/2/4/8 passes

STEP 15
Implement working memory

STEP 16
Benchmark memory

STEP 17
Implement MTP

STEP 18
Implement data filtering

STEP 19
Implement curriculum

STEP 20
Implement teacher distillation

STEP 21
Benchmark AdamW vs Muon

STEP 22
Select final architecture

STEP 23
Run 300M-token training

STEP 24
Run 500M–1B-token training

STEP 25
Evaluate

STEP 26
Freeze Pixel 1.0
```

---

# 48. Definition of Done

Pixel 1.0 is ready when:

```text
[✓] ~10M parameter target verified
[✓] Model trains on 2×T4
[✓] Dense baseline exists
[✓] MoE benchmark complete
[✓] Recurrent benchmark complete
[✓] Memory benchmark complete
[✓] Data-quality experiments complete
[✓] Distillation tested
[✓] MTP tested
[✓] AdamW vs Muon tested
[✓] Final architecture selected using ablations
[✓] Reasoning benchmark completed
[✓] Language benchmark completed
[✓] GPU-hour efficiency measured
[✓] Final checkpoint produced
[✓] Reproducibility metadata stored
```

---

# 49. Final Principle

The project should always optimize:

$$
\boxed{
\text{Useful Capability}
\over
\text{Parameters}\times\text{Training Compute}
}
$$

not:

$$
\text{Model Size}
$$

Pixel 1.0 should therefore be judged by one central question:

> **How much capability can we extract from approximately 10M parameters with the limited compute available to us?**

The architecture is the hypothesis.

The ablation experiments are the proof.
