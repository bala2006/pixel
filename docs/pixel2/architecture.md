# Architecture: compact nested multimodal students

## Candidate parameter accounting
Use 512 hidden width, 12 language blocks (8 gated convolution and 4 GQA attention; explicit mixer definitions still needed), 8 query heads, 2 KV heads, head dimension 64, shared tokenizer 65,536 tokens, tied factorized embedding/output rank 128. Each layer has a shared SwiGLU width 256 and routed experts width 512. Flash accesses first 10 experts per layer; Pro accesses all 15. Default top-1 Flash, top-2 Pro; test top-1–2 and top-1–4 respectively. Both models use shared backbone, not an additional 12-layer Pro extension. Different routes require distinct forward passes and caches; joint training is not free.

| Component | Flash M | Pro M |
|---|---:|---:|
| Embedding factors | 8.454 | 8.454 |
| Sequence mixers (budget) | 11.022 | 11.022 |
| Shared experts | 4.719 | 4.719 |
| Routed experts | 94.372 | 141.558 |
| Router + norms (budget) | 0.075 | 0.105 |
| Compact vision (budget) | 30 | 30 |
| Actions + reasoning (budget) | 2 | 2 |
| Approx. total | 150.642 | 197.858 |

Numbers are arithmetic estimates, not counts from instantiated full-size model. Vision, mixer, and controller specifications are incomplete. The expert partition formula is 3*d*m = 786,432 per routed expert, 12*10 or 12*15 experts. Shared FFNs 12*3*512*256 = 4,718,592. Tied factorization 65536*128+128*512 = 8,454,144. Typical active language parameter accounting ~33.7M / 43.2M (excluding optional heads, vision and extra thinking). Counts include full output projection; actual FLOPs, memory traffic and weight residency differ. Pure INT4 raw total weights ~75.3 MB / 98.9 MB; metadata, mixed precision, cache and runtime increase size.

Do not arbitrarily force width 512 or rank 128 if activation-aware teacher compression indicates unacceptable loss. Compare compressed dense baselines and alternative width/depth/rank budgets at matched memory, compute and time. Full model must implement causal masking/positions, cache correctness, mixer state, efficient routing, layer mapping and real initialization; archived 4-layer pilot is NOT that model.

## Neural and system design
- Learn text, vision, UI grounding, tool selection, typed argument prediction, task completion and recovery. Native action heads can avoid verbose JSON; general tools still support schema-constrained variable-length arguments.
- Dynamic routing with shared expert; train gate using selected probability mass (renormalized top-1 alone has no useful gradient); measure utilization and avoid expert collapse. Use fused/grouped dispatch only where supported; compare dense kernels at batch=1 on Android.
- Optional adaptive thinking: Instant/Low/Medium/High/Adaptive, repeat small trained reasoning circuit only if useful. Distinguish extra FLOPs from unique active parameters. Do not equate more cycles with improved intelligence before evaluation.
- Shared compact vision encoder distilled from 450M vision teacher (~86M vision encoder); selective screen crops, visual token compression, UI tree plus screenshot. Target 30M for student vision, train aligned projection. Preserve text capability via replay.
- Pixel independent Android runtime (Kotlin SDK, native inference engine, permissions, accessibility, intents, tools, local persistent storage). Learned policy plans and selects actions; runtime provides real observations and strict consent/permissions/argument validation. Verify completion, stale node IDs, failures and side effects. System-level access requires privileges; never imply unrestricted OS access.
- Maintain current screen + task ledger, exact dates/amounts/constraints, completed steps, durable episodic memory; retrieve relevant history. No unbounded context accumulation. Respect privacy and local storage limits.

## Deployment
INT4 groupwise weight quantization with FP16/INT8 sensitive components; INT8 KV initially; validate actual kernel speed and quantized task scores. Retain router/normalization/critical heads in higher precision as needed. Use static/paged KV, bounded sliding-window attention, chunked prefill, avoid repeated KV copies and host synchronization; evaluate native CPU/GPU/NPU support before claiming performance. Speculative/self-speculative decoding is optional and requires correct acceptance/state rollback; Flash and Pro different expert routes cannot blindly share caches.

For an example 2 global + 2 local GQA layers with 2 KV heads of dim 64, INT8 cache = 2*(2*128)*L + 2*(2*128)*min(L,1024) bytes (both variants if shared mixers identical), before scale metadata. At 8K ~4.5 MiB; 16K ~8.5 MiB; 32K ~16.5 MiB; 64K ~32.5 MiB. Actual implementation may use different layer split. Cache traffic, prefill buffers and vision matter.

Bandwidth model: if M active INT4 weights are streamed per output token, ideal weight traffic at R tokens/s is M*0.5*R MB/s (M in millions). At 34M and 2,000 t/s = 34 GB/s before other traffic; 60% efficiency requires ~56.7 GB/s. At 43M and 1,000 t/s = 21.5 GB/s ideal. Cache residency/reuse changes estimates; actual phone compute, thermal throttling, output logits, and routing may dominate. Report prefill and output decode separately, batch 1 and sustained thermal runs; no speed guarantee.

## Pixel 1.x observations (historical recorded notes, not reproduced here)
9.965M dense TinyStories model: ~81.45M processed tokens, held-out test loss 1.7820/ppl 5.94, RTX 4050 packed training ~101,218 t/s; GPU batch-1 cached decode ~119 t/s; batch-32 aggregate ~3,674 t/s. 7.028M matched dense vs MoE: 111,498 vs 89,190 training t/s, sparse model slower despite fewer active weights; quality comparison incomplete. Reference .workbuddy-ai/memory/2026-09-16.md. Audit before reuse: FP16 scaling order, accumulation token accounting, LR warmup timing, DDP, document masking, evaluation mutation, KV concat and Python expert dispatch. Raw historical runs/weights not in repository. 
