# Pixel 1.0 — Product Requirements Document

**Document:** `prd.md`
**Project:** Pixel 1.0
**Version:** 1.0
**Status:** Experimental / Research Prototype
**Primary Goal:** Build a highly parameter-efficient language model that maximizes reasoning capability and useful language behavior per parameter, targeting approximately 10M total trainable parameters.

---

# 1. Product Definition

## 1.1 What is Pixel 1.0?

Pixel 1.0 is a small experimental language model designed to investigate how much language understanding, generation, and reasoning capability can be obtained from approximately **10 million parameters** through efficient architecture and training techniques.

Pixel is **not** intended to compete directly with large language models.

The objective is instead:

> **Maximize intelligence, reasoning capability, and useful behavior per parameter and per unit of training compute.**

Pixel 1.0 will investigate the combination of:

* Sparse Mixture-of-Experts
* Fine-grained experts
* Shared expert capacity
* Grouped Query Attention
* Rotary Position Embeddings
* Parameter sharing
* Recurrent reasoning
* Learned working memory
* Multi-token prediction
* High-quality curated training data
* Knowledge/reasoning distillation
* Compute-efficient optimization
* Rigorous ablation testing

---

# 2. Problem Statement

A conventional 10M-parameter Transformer is severely capacity constrained.

A conventional architecture generally increases capability by adding:

* More layers
* Larger hidden dimensions
* Larger FFNs
* More parameters

This approach is undesirable for Pixel because the project specifically targets a very small parameter budget.

Pixel instead treats the following resources separately:

```text
                    PIXEL DESIGN
                         │
          ┌──────────────┼──────────────┐
          │              │              │
          ▼              ▼              ▼
      Parameters      Compute        Routing
          │              │              │
          ▼              ▼              ▼
    learned capacity  reasoning      specialization
                       passes
```

The architecture should therefore be capable of:

1. Reusing parameters across multiple computation steps.
2. Activating only relevant expert capacity.
3. Maintaining a persistent internal working state.
4. Learning reasoning patterns from high-quality training data.
5. Improving capability without proportionally increasing parameter count.

---

# 3. Goals

## 3.1 Primary Goals

Pixel 1.0 MUST:

* Target approximately **10M parameters**.
* Train from scratch.
* Run on a consumer GPU such as an **RTX 4050 6GB**.
* Support autoregressive text generation.
* Support short-context conversations.
* Learn general language patterns.
* Demonstrate basic multi-step reasoning.
* Experiment with sparse conditional computation.
* Reuse parameters through recurrent computation.
* Maintain a compact working-memory state.
* Be measurable through controlled experiments.
* Provide reproducible training runs.

---

## 3.2 Secondary Goals

Pixel SHOULD:

* Produce coherent conversational text.
* Handle basic arithmetic and logical problems.
* Learn simple code patterns.
* Perform short planning tasks.
* Correct some of its own intermediate reasoning.
* Improve with additional reasoning iterations during inference.
* Use high-quality distilled reasoning data effectively.
* Demonstrate better capability-per-parameter than an equivalent dense baseline.

---

# 4. Non-Goals

Pixel 1.0 is NOT intended to:

* Match ChatGPT-class models.
* Store broad world knowledge at large scale.
* Serve as a production general-purpose assistant.
* Compete with billion-parameter LLMs.
* Solve arbitrary difficult mathematical problems.
* Provide guaranteed factual accuracy.
* Use web browsing or external tools in the base model.
* Require distributed GPU infrastructure.

These may become future Pixel versions, but they are outside the initial scope.

---

# 5. Success Criteria

Pixel 1.0 is considered successful if it demonstrates measurable improvement over a conventional dense model with a similar parameter budget.

Success MUST NOT be defined only by subjective output quality.

The project MUST measure:

```text
                    Pixel Evaluation
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
     Quality            Reasoning          Efficiency
        │                  │                  │
        ▼                  ▼                  ▼
    language loss      task accuracy      GPU-hours
    perplexity        logic accuracy      tokens/sec
    coherence         arithmetic          VRAM
                      consistency          active params
```

The main research metric is:

$$
\text{Capability Efficiency}
=
\frac{\text{Measured Capability}}
{\text{Parameter Count}}
$$

A second important metric is:

$$
\text{Compute Efficiency}
=
\frac{\text{Measured Capability}}
{\text{Training Compute}}
$$

---

# 6. Design Principles

Pixel follows six core principles.

## 6.1 Parameter Efficiency

Every parameter must justify its existence.

Avoid adding parameters simply to increase model depth.

---

## 6.2 Compute Can Substitute for Parameters

Pixel may repeatedly reuse the same parameters.

Conceptually:

$$
P_{\text{model}}
\approx 10M
$$

while:

$$
C_{\text{inference}}
>
C_{\text{single-pass 10M}}
$$

This allows additional reasoning computation without permanently increasing parameter count.

---

## 6.3 Conditional Computation

Not every token needs every expert.

A router selects only a subset of available experts.

Conceptually:

```text
          TOKEN
             │
             ▼
          ROUTER
             │
      ┌──────┼──────┐
      ▼      ▼      ▼
     E2     E5     E7
      \      |      /
       \     |     /
        └────┼────┘
             ▼
           OUTPUT
```

---

## 6.4 Reusable Capacity

Instead of duplicating layers:

```text
Layer 1
Layer 2
Layer 3
Layer 4
```

Pixel may reuse a shared reasoning core:

```text
Shared Core
    ↓
Pass 1
    ↓
Pass 2
    ↓
Pass 3
    ↓
Pass 4
```

---

## 6.5 Data Quality Over Raw Data Volume

Pixel's limited parameter capacity makes low-quality data particularly harmful.

Training data MUST be:

* Deduplicated
* Filtered
* Normalized
* Quality-ranked
* Reasoning-focused where appropriate

---

## 6.6 Ablation Before Scale

No architectural technique should be assumed to help simply because it works at larger model scales.

Each major technique MUST be experimentally compared.

---

# 7. Target Hardware

Primary development hardware:

```text
GPU: RTX 4050 Laptop GPU
VRAM: 6GB
CUDA: NVIDIA CUDA-capable
```

The implementation MUST operate within the 6GB VRAM constraint for the initial training configuration.

CPU RAM, storage, and CPU model vary by machine and are not hard requirements.

---

# 8. High-Level Architecture

```text
                           INPUT
                             │
                             ▼
                    ┌────────────────┐
                    │   TOKENIZER    │
                    └───────┬────────┘
                            │
                            ▼
                    ┌────────────────┐
                    │ TOKEN EMBEDDING│
                    │    8192 × 256  │
                    └───────┬────────┘
                            │
                            ▼
               ┌──────────────────────────┐
               │    TRANSFORMER BLOCK 1   │
               │    GQA + RoPE + MoE      │
               └────────────┬─────────────┘
                            ▼
               ┌──────────────────────────┐
               │    TRANSFORMER BLOCK 2   │
               └────────────┬─────────────┘
                            ▼
               ┌──────────────────────────┐
               │    TRANSFORMER BLOCK 3   │
               └────────────┬─────────────┘
                            ▼
               ┌──────────────────────────┐
               │    TRANSFORMER BLOCK 4   │
               └────────────┬─────────────┘
                            ▼
               ┌──────────────────────────┐
               │    TRANSFORMER BLOCK 5   │
               └────────────┬─────────────┘
                            ▼
               ┌──────────────────────────┐
               │    TRANSFORMER BLOCK 6   │
               └────────────┬─────────────┘
                            │
                            ▼
                  ┌──────────────────┐
                  │  WORKING MEMORY  │
                  │    8 × 256       │
                  └────────┬─────────┘
                           │
                           ▼
              ┌─────────────────────────────┐
              │   SHARED REASONING CORE     │
              │                             │
              │       PASS 1                │
              │       PASS 2                │
              │       PASS 3                │
              │       PASS 4                │
              │                             │
              │       SAME WEIGHTS          │
              └──────────────┬──────────────┘
                             │
                             ▼
                    ┌────────────────┐
                    │   TIED LM HEAD │
                    └───────┬────────┘
                            │
                            ▼
                           TEXT
```

---

# 9. Core Configuration

Initial target configuration:

| Component              |                    Target |
| ---------------------- | ------------------------: |
| Total parameters       |                      ~10M |
| Vocabulary             |      8,192 initial target |
| Hidden dimension       |                       256 |
| Attention heads        |             8 query heads |
| KV heads               |                         2 |
| Head dimension         |                        32 |
| Transformer blocks     |          6 initial blocks |
| MoE experts            |         8 initial experts |
| Active experts         |                     Top-2 |
| Shared expert          |                         1 |
| Context length         |             512 initially |
| Working-memory slots   |                         8 |
| Reasoning passes       |               4 initially |
| Position encoding      |                      RoPE |
| Normalization          |                   RMSNorm |
| Embeddings             |               Weight tied |
| LM head                |               Weight tied |
| Optimizer baseline     |                     AdamW |
| Experimental optimizer |                      Muon |
| Precision              | FP16/BF16 where supported |

These are **initial experimental targets**, not immutable final values.

---

# 10. Parameter Budget

The entire architecture MUST remain close to the 10M parameter target.

Target:

$$
P_{\text{total}}\leq 10M
$$

with a small tolerance for implementation overhead.

---

# 11. Token Embedding

Vocabulary:

$$
V=8192
$$

Hidden dimension:

$$
d=256
$$

Embedding parameters:

$$
P_E=Vd
$$

$$
P_E=8192\times256
$$

$$
P_E=2,097,152
$$

Approximately:

$$
\boxed{2.10M}
$$

---

# 12. Weight Tying

The input embedding and output projection MUST share parameters.

Instead of:

```text
Input Embedding = 2.10M
Output Head     = 2.10M
Total           = 4.20M
```

Pixel uses:

```text
Embedding
    │
    └──────────► LM Head
```

Therefore no second large output matrix is allocated.

This saves approximately:

$$
2.10M
$$

parameters.

---

# 13. Attention Architecture

Pixel uses Grouped Query Attention.

Configuration:

```text
Query heads = 8
KV heads    = 2
Head dim    = 32
```

Therefore:

$$
8\times32=256
$$

query dimension.

K/V dimension:

$$
2\times32=64
$$

---

## 13.1 Query Projection

$$
256\times256
=
65,536
$$

---

## 13.2 Key Projection

$$
256\times64
=
16,384
$$

---

## 13.3 Value Projection

$$
256\times64
=
16,384
$$

---

## 13.4 Output Projection

$$
256\times256
=
65,536
$$

---

## 13.5 Total Attention Parameters

$$
65,536+16,384+16,384+65,536
$$

$$
=163,840
$$

Approximately:

$$
\boxed{0.164M}
$$

per attention block.

---

# 14. Position Encoding

Pixel uses Rotary Position Embeddings.

RoPE MUST NOT introduce large trainable parameter matrices.

Position encoding therefore contributes negligible trainable parameter cost.

---

# 15. Normalization

Pixel uses RMSNorm.

For hidden dimension 256:

$$
P_{\text{RMSNorm}}=256
$$

per normalization layer.

Two normalization layers:

$$
512
$$

parameters per block.

Biases SHOULD be minimized where not needed.

---

# 16. Mixture-of-Experts

Pixel uses fine-grained MoE in the feed-forward portion.

Initial configuration:

```text
Total experts = 8
Active experts = 2
Expert hidden dimension = 128
```

---

# 17. Expert Parameter Calculation

Each expert contains:

$$
256\rightarrow128\rightarrow256
$$

First projection:

$$
256\times128=32,768
$$

Second projection:

$$
128\times256=32,768
$$

Total:

$$
65,536
$$

per expert.

Eight experts:

$$
8\times65,536
$$

$$
=524,288
$$

Approximately:

$$
\boxed{0.524M}
$$

---

# 18. Active Expert Computation

Only two experts are activated for each token.

The activation ratio is:

$$
\frac{2}{8}
=
0.25
$$

Therefore only 25% of the expert pool is selected per token.

This does NOT reduce total stored model parameters, but it can reduce conditional compute relative to executing all experts.

Actual end-to-end efficiency MUST be measured because routing and dispatch overhead can reduce theoretical gains.

---

# 19. Shared Expert

One shared expert is included.

Architecture:

$$
256\rightarrow256\rightarrow256
$$

Parameter count:

$$
256\times256+256\times256
$$

$$
=131,072
$$

Approximately:

$$
\boxed{0.131M}
$$

The shared expert is always available to the token representation.

---

# 20. Router

Router input:

$$
256
$$

Router output:

$$
8
$$

Expert score matrix:

$$
256\times8
$$

$$
=2,048
$$

The router MUST support Top-K expert selection.

Initial:

$$
K=2
$$

---

# 21. Load Balancing

Initial implementation SHOULD support a loss-free routing bias mechanism.

Router behavior:

```text
token representation
        │
        ▼
router scores
        │
        ▼
capacity/load adjustment
        │
        ▼
top-k selection
        │
        ▼
selected experts
```

The system MUST monitor expert utilization.

Required telemetry:

```text
expert_id
tokens_routed
routing_probability
overflow_rate
mean_load
max_load
min_load
```

---

# 22. Transformer Block

Approximate block components:

```text
RMSNorm
   ↓
GQA + RoPE
   ↓
Residual
   ↓
RMSNorm
   ↓
Router
   ↓
Top-2 Experts
   +
Shared Expert
   ↓
Residual
```

Approximate parameter count:

```text
Attention         ≈ 163,840
Experts           ≈ 524,288
Shared expert     ≈ 131,072
Router            ≈   2,048
Norms             ≈     512
--------------------------------
Total             ≈ 821,760
```

Approximately:

$$
\boxed{0.822M}
$$

per block.

---

# 23. Transformer Depth

Initial model:

$$
N=6
$$

blocks.

Approximate parameter contribution:

$$
6\times821,760
$$

$$
=4,930,560
$$

Approximately:

$$
\boxed{4.93M}
$$

---

# 24. Working Memory

Pixel contains a compact learned working-memory mechanism.

Initial configuration:

$$
M=8
$$

slots.

Each slot:

$$
256
$$

dimensions.

Memory state:

$$
8\times256
$$

$$
=2,048
$$

trainable state parameters if represented as learned initialization.

The actual memory-update projections are counted separately.

---

# 25. Purpose of Working Memory

Working memory exists to provide a persistent latent state across reasoning iterations.

Conceptually:

```text
Input
  │
  ▼
Representation
  │
  ▼
Memory
  │
  ▼
Reasoning
  │
  ▼
Updated Memory
  │
  ▼
Reasoning
  │
  ▼
Updated Memory
  │
  ▼
Final state
```

The memory mechanism MUST allow the model to preserve information that is not represented solely by the current token activations.

---

# 26. Recurrent Reasoning

Pixel's core reasoning mechanism is recurrent.

Let:

$$
R_0
$$

represent the initial reasoning state.

Then:

$$
R_{t+1}=f(R_t,X)
$$

where \(f\) uses the same parameters for every reasoning iteration.

Initial number of iterations:

$$
T=4
$$

Thus:

$$
R_1=f(R_0,X)
$$

$$
R_2=f(R_1,X)
$$

$$
R_3=f(R_2,X)
$$

$$
R_4=f(R_3,X)
$$

The parameters remain shared.

---

# 27. Parameter Reuse

If the reasoning core contains:

$$
P_R
$$

parameters and is run four times:

Parameter count remains:

$$
P_R
$$

not:

$$
4P_R
$$

But computation increases approximately according to the number of iterations.

This creates the core Pixel tradeoff:

```text
More inference compute
          ↓
More reasoning passes
          ↓
No proportional parameter increase
```

---

# 28. Dynamic Reasoning

Dynamic early-exit reasoning is NOT required for Pixel 1.0.

Initial implementation:

```text
Always run 4 reasoning iterations.
```

Future experiments MAY evaluate:

```text
1 iteration
2 iterations
4 iterations
8 iterations
```

and compare quality versus inference compute.

---

# 29. Multi-Token Prediction

Pixel SHOULD support auxiliary future-token prediction.

Instead of only predicting:

$$
x_{t+1}
$$

the model can additionally predict:

$$
x_{t+2}
$$

$$
x_{t+3}
$$

etc.

This is intended to produce stronger training signals without requiring separate large output embeddings.

All auxiliary output projections SHOULD reuse the tied vocabulary embedding whenever technically appropriate.

---

# 30. Training Objective

The base objective is causal language modeling:

$$
\mathcal{L}_{LM}
=
-\sum_t\log P(x_t|x_{<t})
$$

Additional training objectives MAY include:

### Multi-token prediction

$$
\mathcal{L}_{MTP}
$$

### Reasoning supervision

$$
\mathcal{L}_{reason}
$$

### Distillation

$$
\mathcal{L}_{distill}
$$

Overall:

$$
\mathcal{L}
=
\lambda_1\mathcal{L}_{LM}
+
\lambda_2\mathcal{L}_{MTP}
+
\lambda_3\mathcal{L}_{reason}
+
\lambda_4\mathcal{L}_{distill}
$$

Weights MUST be configurable.

Do not hard-code the final coefficients until ablation experiments determine useful values.

---

# 31. Training Data Strategy

Pixel MUST NOT begin with indiscriminate raw web data.

Initial dataset categories:

```text
General language
Reasoning
Arithmetic
Logic
Code
Planning
Question answering
Instruction following
Conversation
Knowledge
Self-correction
```

A tentative mixture MAY begin around:

```text
40% general language
35% reasoning
25% knowledge / coding / structured data
```

This ratio is experimental and MUST be adjustable.

---

# 32. Data Quality Pipeline

Every dataset SHOULD pass through:

```text
Raw Data
   │
   ▼
Format Validation
   │
   ▼
Language Filtering
   │
   ▼
Quality Filtering
   │
   ▼
Deduplication
   │
   ▼
Toxic / Corrupt / Spam Filtering
   │
   ▼
Reasoning / Content Classification
   │
   ▼
Weighted Sampling
   │
   ▼
Training Dataset
```

---

# 33. Reasoning Data

Reasoning data SHOULD emphasize:

* Multi-step arithmetic
* Deductive reasoning
* Inductive patterns
* Logic puzzles
* Symbolic transformations
* Small planning problems
* Code reasoning
* Structured decision making
* Error detection
* Self-correction

The objective is not to teach the model to output long visible chain-of-thought by default.

Instead, reasoning data is intended to teach useful transformations and internal computation.

---

# 34. Distillation

Pixel SHOULD use teacher-generated data.

Teacher data may contain:

```text
Problem
Reasoning
Verification
Final answer
Alternative solution
Correction
```

The student can be trained against high-quality examples.

Distillation SHOULD be evaluated against non-distilled training to determine whether its benefit outweighs data-generation cost.

---

# 35. Teacher Requirements

The teacher model MUST NOT be part of Pixel's inference architecture.

The teacher is only a training-time data-generation mechanism.

Teacher outputs MUST be validated where possible.

Poor teacher generations MUST be filtered.

---

# 36. Curriculum

Pixel SHOULD use curriculum scheduling.

Suggested progression:

```text
Stage 1
Basic language
Basic patterns
Simple arithmetic
Simple reasoning

        ↓

Stage 2
Instruction following
Moderate reasoning
Code patterns

        ↓

Stage 3
Multi-step reasoning
Planning
Harder symbolic tasks

        ↓

Stage 4
Mixed training
```

Curriculum boundaries MUST remain configurable.

---

# 37. Optimizer Strategy

Baseline optimizer:

```text
AdamW
```

Experimental optimizer:

```text
Muon
```

The project MUST benchmark both under controlled conditions.

Comparison:

```text
Same architecture
Same data
Same token count
Same batch configuration
Same validation set
```

Metrics:

```text
final validation loss
loss vs tokens
loss vs GPU-hours
reasoning accuracy
training stability
```

---

# 38. Precision

Training SHOULD use mixed precision.

Preferred:

```text
FP16
```

or:

```text
BF16
```

depending on actual hardware/software support.

FP32 SHOULD be retained where required for numerical stability, optimizer state, or accumulation.

---

# 39. Memory Optimization

Training implementation SHOULD support:

* Gradient accumulation
* Mixed precision
* Activation checkpointing
* Efficient attention
* Pinned CPU memory
* Asynchronous host-to-device transfer
* Proper tensor contiguity
* Fused operations where stable
* Gradient clipping
* Efficient tokenizer pipeline

The implementation MUST expose a configuration flag to enable or disable memory-saving features independently.

---

# 40. Batch Strategy

Because RTX 4050 VRAM is limited, batch size SHOULD be expressed using effective token count.

Example:

```text
Microbatch:
small enough to fit in VRAM

Gradient accumulation:
N steps

Effective batch:
microbatch × accumulation × sequence length
```

The exact values MUST be benchmarked on the actual machine.

---

# 41. Context Length Strategy

Initial context:

$$
L=512
$$

Later experiments:

$$
L=1024
$$

Potential future:

$$
L=2048
$$

Context expansion MUST NOT happen before the 512-token system is stable.

---

# 42. FLOPs and Compute Measurement

Training MUST measure actual compute rather than relying only on theoretical FLOPs.

Required measurements:

```text
tokens/sec
steps/sec
GPU utilization
VRAM usage
CPU utilization
data-loader utilization
training loss
validation loss
GPU-hours
```

MoE-specific measurements:

```text
active experts/token
tokens/expert
routing entropy
expert imbalance
expert overflow
```

---

# 43. Baseline Models

Pixel development MUST include baseline models.

## Baseline A — Dense

Approximately 10M parameters.

```text
No MoE
No recurrent reasoning
No working memory
```

Purpose:

Measure baseline capacity.

---

## Baseline B — Dense + Recurrent

Approximately 10M parameters.

```text
Dense model
+
parameter reuse
+
reasoning iterations
```

Purpose:

Measure benefit of recurrent computation.

---

## Baseline C — MoE

Approximately 10M parameters.

```text
MoE
+
sparse routing
```

Purpose:

Measure conditional computation.

---

## Pixel 1.0

```text
MoE
+
shared expert
+
GQA
+
RoPE
+
recurrent reasoning
+
working memory
+
optional multi-token prediction
```

The final architecture MUST only retain techniques that demonstrate measurable value.

---

# 44. Required Ablation Matrix

The experiment framework MUST support:

```text
Experiment 0
Dense baseline

Experiment 1
Dense + GQA

Experiment 2
Dense + recurrent reasoning

Experiment 3
MoE

Experiment 4
MoE + shared expert

Experiment 5
MoE + recurrent reasoning

Experiment 6
MoE + memory

Experiment 7
MoE + recurrent + memory

Experiment 8
+ multi-token prediction

Experiment 9
+ distillation

Experiment 10
Muon vs AdamW
```

Each experiment MUST record:

```text
model config hash
dataset version
token count
training duration
GPU
VRAM
parameters
active parameters
validation loss
reasoning scores
checkpoint path
```

---

# 45. Evaluation Tasks

Pixel MUST be evaluated on multiple capability classes.

## Language

* Perplexity
* Validation loss
* Text coherence
* Short conversation consistency

## Arithmetic

* Single-step arithmetic
* Multi-step arithmetic

## Logic

* Boolean reasoning
* Ordering
* Deduction
* Constraint satisfaction

## Knowledge

* Basic factual questions

## Coding

* Simple code generation
* Code completion
* Code correction

## Planning

* Short multi-step plans

## Robustness

* Perturbed wording
* Distractors
* Simple contradiction tests

---

# 46. Reasoning Benchmark Design

The benchmark MUST contain held-out examples not present in training.

Each task MUST distinguish:

```text
memorization
vs
generalization
```

Synthetic procedural tasks are encouraged because they allow controlled testing of actual reasoning behavior.

Examples:

```text
A > B
B > C

Question:
Is A > C?
```

More difficult tasks may contain:

```text
A < B
C > A
D < C
B < D

Question:
What ordering relationships are guaranteed?
```

---

# 47. Hallucination Testing

Pixel MUST be tested for unsupported confidence.

Evaluation SHOULD include:

```text
Known answer
Unknown answer
Ambiguous question
Contradictory question
```

The model SHOULD learn to avoid fabricating certainty.

---

# 48. Conversational Evaluation

Pixel should support:

```text
User:
Hello

Pixel:
Hello! How can I help?

User:
What is 15 × 7?

Pixel:
105.

User:
Why?

Pixel:
Because 15 × 7 means adding 15 seven times...
```

The quality target is **coherent short interaction**, not human-level conversational intelligence.

---

# 49. Inference Architecture

Inference pipeline:

```text
User prompt
    ↓
Tokenizer
    ↓
Embedding
    ↓
Transformer
    ↓
Working memory
    ↓
4 reasoning passes
    ↓
LM head
    ↓
Logits
    ↓
Sampling / greedy decoding
    ↓
Next token
    ↓
Repeat
```

---

# 50. Sampling

Inference MUST support:

* Greedy decoding
* Temperature
* Top-K
* Top-P
* Repetition penalty

Default development setting:

```text
Temperature: configurable
Top-K: configurable
Top-P: configurable
```

---

# 51. KV Cache

Autoregressive generation SHOULD use KV caching.

The implementation MUST avoid recomputing previous attention keys and values unnecessarily.

---

# 52. Checkpointing

Checkpoints MUST save:

```text
model weights
optimizer state
scheduler state
training step
token count
configuration
random seeds
dataset version
tokenizer version
validation metrics
```

Checkpoint files SHOULD be versioned.

---

# 53. Reproducibility

Every training run MUST have:

```text
seed
model config
dataset hash
tokenizer hash
code revision
optimizer config
hardware information
```

A run MUST be reproducible as closely as hardware and nondeterministic kernels permit.

---

# 54. Project Structure

Recommended repository:

```text
pixel/
│
├── README.md
├── prd.md
├── pyproject.toml
│
├── configs/
│   ├── pixel_1m.yaml
│   ├── pixel_3m.yaml
│   ├── pixel_10m.yaml
│   └── experiments/
│
├── pixel/
│   ├── model/
│   │   ├── embeddings.py
│   │   ├── attention.py
│   │   ├── moe.py
│   │   ├── router.py
│   │   ├── memory.py
│   │   ├── reasoning.py
│   │   ├── transformer.py
│   │   └── pixel.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   ├── optimizers.py
│   │   ├── scheduler.py
│   │   ├── losses.py
│   │   └── checkpoint.py
│   │
│   ├── data/
│   │   ├── tokenizer.py
│   │   ├── preprocessing.py
│   │   ├── filtering.py
│   │   └── datasets.py
│   │
│   ├── evaluation/
│   │   ├── language.py
│   │   ├── arithmetic.py
│   │   ├── reasoning.py
│   │   ├── coding.py
│   │   └── benchmarks.py
│   │
│   └── inference/
│       ├── generate.py
│       └── sampling.py
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── benchmark.py
│   └── profile.py
│
├── datasets/
├── checkpoints/
├── experiments/
└── tests/
```

---

# 55. Configuration Requirements

All important architecture values MUST be configurable.

Example:

```yaml
model:
  vocab_size: 8192
  hidden_size: 256
  num_layers: 6

attention:
  num_query_heads: 8
  num_kv_heads: 2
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

training:
  sequence_length: 512
  optimizer: adamw
  mixed_precision: fp16
```

---

# 56. Parameter Counter

The implementation MUST include an automated parameter counter.

Every experiment MUST print:

```text
Total parameters
Trainable parameters
Embedding parameters
Attention parameters
Expert parameters
Router parameters
Memory parameters
Output parameters
```

The system MUST fail configuration validation if the model exceeds the configured parameter budget unless explicitly overridden.

Example:

```text
Target:
10,000,000

Actual:
9,842,731

Status:
PASS
```

---

# 57. Active Parameter Counter

The system SHOULD additionally estimate:

$$
P_{\text{active/token}}
$$

for MoE inference.

Example report:

```text
Total params:       9.84M
Active params:      4.12M
Experts:            8
Top-K:              2
```

The exact definition MUST be documented so comparisons are consistent.

---

# 58. Training Efficiency Dashboard

Each training run SHOULD display:

```text
Step
Tokens
Loss
Validation Loss
Perplexity
Tokens/sec
GPU utilization
VRAM
Learning rate
Gradient norm
Expert utilization
Active experts
GPU-hours
```

Optional:

```text
loss vs tokens
loss vs wall-clock time
accuracy vs compute
```

---

# 59. Early Stopping

Training MUST support early stopping based on validation behavior.

Potential criteria:

```text
validation loss plateau
reasoning accuracy plateau
training instability
expert collapse
GPU resource issues
```

---

# 60. Expert Collapse Detection

The system MUST detect expert under-utilization.

Potential failure:

```text
Expert 1 → 70%
Expert 2 → 20%
Expert 3 → 5%
Experts 4–8 → ~1%
```

This indicates routing collapse.

The training system SHOULD respond using configurable balancing mechanisms rather than silently continuing.

---

# 61. Reasoning Collapse Detection

Pixel MUST be evaluated for:

* Repeated reasoning
* Circular reasoning
* Degenerate outputs
* Excessive verbosity
* State instability across recurrent passes

The internal reasoning state SHOULD be monitored during development.

---

# 62. Memory Stability

Working memory SHOULD be checked for:

```text
exploding values
vanishing values
constant state
unwanted overwrite
unstable recurrent dynamics
```

Instrumentation SHOULD expose memory norms over reasoning iterations.

---

# 63. Inference Compute Modes

Pixel SHOULD support:

```text
FAST
  1 reasoning pass

BALANCED
  2 reasoning passes

DEFAULT
  4 reasoning passes

DEEP
  8 reasoning passes
```

These modes are experimental.

Quality versus compute MUST be benchmarked.

---

# 64. Core Research Hypothesis

Pixel is built around the following hypothesis:

> A small language model can obtain substantially better capability-per-parameter by combining sparse expert specialization, parameter sharing, recurrent reasoning computation, compact working memory, and higher-quality training data.

This hypothesis MUST be experimentally tested.

---

# 65. Primary Research Questions

The project MUST answer:

### Q1

Does MoE outperform a dense architecture at approximately 10M parameters?

### Q2

Does parameter sharing improve reasoning capability per parameter?

### Q3

Does recurrent reasoning improve held-out reasoning accuracy?

### Q4

Does working memory improve multi-step reasoning?

### Q5

Does multi-token prediction improve sample efficiency?

### Q6

Does distillation improve the final model at fixed training tokens?

### Q7

Does Muon outperform AdamW at this scale?

### Q8

What number of reasoning iterations gives the best quality/compute tradeoff?

### Q9

What expert count gives the best quality/compute tradeoff?

### Q10

What dataset composition produces the strongest model at the same training budget?

---

# 66. Experimental Priority

Experiments MUST be prioritized in this order:

```text
1. Dense baseline
2. Parameter counting validation
3. Training pipeline correctness
4. MoE
5. Recurrent reasoning
6. Working memory
7. Data quality improvements
8. Distillation
9. Multi-token prediction
10. Optimizer experiments
11. Combined architecture
```

Do not optimize a broken training pipeline.

---

# 67. Development Phases

## Phase 0 — Infrastructure

Deliver:

* Repository
* Config system
* Tokenizer
* Dataset pipeline
* Parameter counter
* Trainer
* Checkpointing
* Evaluation framework

Acceptance:

```text
Tiny model trains end-to-end.
```

---

## Phase 1 — Dense Baseline

Build approximately 10M dense model.

Goal:

Establish:

```text
loss
training speed
VRAM
reasoning baseline
```

---

## Phase 2 — MoE

Add:

* router
* experts
* Top-K
* shared expert
* routing telemetry

Acceptance:

MoE model trains stably and beats or matches baseline under at least one useful efficiency metric.

---

## Phase 3 — Recurrent Reasoning

Add:

* shared reasoning block
* recurrent state
* configurable iterations

Acceptance:

Held-out reasoning accuracy improves relative to comparable compute.

---

## Phase 4 — Working Memory

Add compact memory.

Acceptance:

Multi-step tasks improve without unacceptable instability.

---

## Phase 5 — Training Optimizations

Evaluate:

* Muon
* curriculum
* multi-token prediction
* improved data filtering
* distillation

Acceptance:

At least one optimization demonstrates improved capability per GPU-hour.

---

## Phase 6 — Pixel 1.0 Candidate

Combine the strongest components.

Acceptance:

The complete system demonstrates measurable improvement over the dense baseline.

---

# 68. Evaluation Gate

Pixel 1.0 MUST NOT be declared successful merely because:

* training completed;
* text looks interesting;
* the model produces conversational sentences;
* loss decreased.

The final evaluation MUST show measurable improvements in at least:

```text
1. Language quality
2. Reasoning
3. Parameter efficiency
4. Training efficiency
```

---

# 69. Failure Conditions

The architecture SHOULD be reconsidered if:

### Failure A

MoE decreases both quality and throughput.

Action:

Evaluate fewer experts or remove MoE.

### Failure B

Recurrent reasoning increases compute without improving accuracy.

Action:

Reduce iterations or remove recurrent reasoning.

### Failure C

Memory provides no measurable benefit.

Action:

Remove memory mechanism.

### Failure D

Expert collapse occurs.

Action:

Investigate routing/load balancing.

### Failure E

The model learns language but not reasoning.

Action:

Improve reasoning curriculum and distillation data.

### Failure F

Training becomes unstable.

Action:

Tune normalization, learning rate, gradient clipping, initialization, routing, and recurrent dynamics.

---

# 70. Versioning

Pixel versions:

```text
Pixel 0.x
Research prototypes

Pixel 1.0
First validated ~10M architecture

Pixel 1.1
Training/data improvements

Pixel 1.2
Efficiency improvements

Pixel 2.0
New architecture or substantially larger capability
```

---

# 71. Future Extensions

Potential future research:

```text
Dynamic reasoning halting
Adaptive expert count
More efficient attention
Latent reasoning tokens
External memory
Retrieval
Speculative decoding
Self-distillation
Online curriculum
Mixture-of-depth
Hierarchical experts
Learned compute allocation
Long-context memory
Tool use
```

These are explicitly outside the initial Pixel 1.0 architecture.

---

# 72. Important Architecture Constraint

The project MUST NOT blindly copy any large-model architecture.

A technique is included only if:

$$
\text{Measured Benefit}
>
\text{Added Complexity}
$$

For every major technique:

```text
Implement
    ↓
Benchmark
    ↓
Ablate
    ↓
Keep or remove
```

---

# 73. Final Initial Architecture

The first serious Pixel configuration is:

```text
                 PIXEL 1.0
               ~10M PARAMS

Vocabulary                 8,192
Hidden dimension             256
Context                       512

Query heads                     8
KV heads                         2
Head dimension                  32
Position encoding              RoPE
Normalization             RMSNorm

Transformer blocks               6

MoE experts                      8
Active experts                   2
Expert hidden                   128
Shared expert                  Yes

Working-memory slots             8

Recurrent reasoning passes       4
Weight sharing                 Yes

Input/output embeddings       Tied

Training objective:
    Causal LM
    + Multi-token prediction
    + Reasoning supervision
    + Distillation

Optimizer:
    AdamW baseline
    Muon experiment

Precision:
    FP16/BF16

Primary GPU:
    RTX 4050 6GB
```

---

# 74. Mathematical Design Summary

The main parameter contributions are approximately:

$$
P_{\text{embedding}}
=
8192\times256
=
2.097M
$$

$$
P_{\text{attention}}
=
163,840
$$

$$
P_{\text{experts}}
=
8(256\times128+128\times256)
=
0.524M
$$

$$
P_{\text{shared}}
=
256\times256+256\times256
=
0.131M
$$

$$
P_{\text{router}}
=
256\times8
=
0.002M
$$

Therefore:

$$
P_{\text{block}}
\approx0.822M
$$

Six blocks:

$$
6(0.822M)
\approx4.93M
$$

Embedding:

$$
2.10M
$$

Subtotal:

$$
7.03M
$$

Remaining budget:

$$
10M-7.03M
\approx2.97M
$$

This remaining budget is reserved for:

* shared reasoning capacity
* memory projections
* controller
* additional expert capacity
* normalization and implementation overhead
* architecture tuning

The exact final parameter count MUST be generated automatically by the implementation rather than inferred manually.

---

# 75. Core Pixel Philosophy

Pixel 1.0 is based on three independent forms of efficiency:

```text
                 PIXEL
                   │
      ┌────────────┼────────────┐
      │            │            │
      ▼            ▼            ▼
 PARAMETER      COMPUTE      ROUTING
 EFFICIENCY     EFFICIENCY   EFFICIENCY
      │            │            │
      ▼            ▼            ▼
Weight sharing   Recurrent    Sparse MoE
Tied weights     reasoning    Experts
Compact state    Reuse        Top-K
```

This creates the fundamental design:

$$
\boxed{
\text{Small Parameter Count}
+
\text{Repeated Computation}
+
\text{Conditional Capacity}
}
$$

The project is therefore not simply:

> "Build a 10M GPT."

It is:

> **"Build the most capable reasoning-oriented language model we can within a ~10M parameter budget."**

---

# 76. Definition of Done

Pixel 1.0 is complete when all of the following are true:

* [ ] Model architecture implemented.
* [ ] Total parameter count automatically verified.
* [ ] RTX 4050 6GB training configuration works.
* [ ] Tokenizer implemented and versioned.
* [ ] Dataset preprocessing pipeline implemented.
* [ ] Dense baseline trained.
* [ ] MoE variant trained.
* [ ] Recurrent reasoning variant trained.
* [ ] Working-memory variant trained.
* [ ] Ablation suite completed.
* [ ] Distillation experiment completed.
* [ ] Multi-token prediction experiment completed.
* [ ] AdamW vs Muon comparison completed.
* [ ] Reasoning benchmarks completed.
* [ ] Language benchmarks completed.
* [ ] Training efficiency measured.
* [ ] Inference efficiency measured.
* [ ] Best architecture selected based on measured results.
* [ ] Final model checkpoint produced.
* [ ] Final configuration frozen.
* [ ] Results documented.

---

# 77. Final Principle

Pixel 1.0 MUST optimize for:

$$
\boxed{
\frac{\text{Useful Intelligence}}
{\text{Parameters}\times\text{Training Compute}}
}
$$

rather than simply maximizing model size.

The central research question is:

> **How intelligent can a language model become when every parameter, every training token, and every unit of computation must be used efficiently?**

That is the purpose of Pixel 1.0.
