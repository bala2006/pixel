# Mathematical knowledge compression

## Problem and limits
Teacher weights total nominal 1.03B, with overlapping lineage; 150M/200M students give nominal 6.87x/5.15x parameter compression. Not proof of redundancy or losslessness. FP16 teacher storage vs INT4 student nominal reduction ~27.5x/~20.6x. Cannot exactly reconstruct arbitrary teacher weights, or exactly match conflicting teacher distributions. Seek behavioral retention on broad held-out distributions, not literal weight equality or guaranteed full knowledge. No empirical checkpoint spectrum or retention analysis completed.

Teacher links:
- https://huggingface.co/LiquidAI/LFM2.5-350M
- https://huggingface.co/LiquidAI/LFM2.5-VL-450M
- https://huggingface.co/LiquidAI/LFM2.5-230M
Verify config, license, revisions and tokenizer hashes; pin checkpoint revisions. V1/V2 observed identical text teacher vocab mapping, 65,536 output logits, 354,483,968 and 229,693,184 parameters. Do not assume hidden representations align merely because architectures match.

## Compression before recovery training
1. On representative calibration data, measure activation spectra, feature similarities (e.g. CKA), saliency, per-domain teacher reliability. Compare dense student baselines. Align hidden spaces and layer depths with learned projections, not arbitrary weight averaging. Include vision and tool domains.
2. For W=U Sigma V^T, rank-r approximation W_r has Frobenius error sum of discarded singular values squared. Prefer activation-weighted min E||Wx-ABx||^2, or covariance-weighted SVD with regularization; preserve rare important directions. No guarantee small matrix error implies intelligence parity.
3. Factorized tied embedding E=A B, A[vocab,r], B[r,d]. Rank 128 cuts embeddings from original 67.1M to 8.45M at width 512, but may reduce language fidelity. Sweep ranks 128/256 and test.
4. Structured channel/head/layer pruning, estimate salience with gradient/Hessian diagonal or activation-calibrated reconstruction; protect worst domains, not only aggregate average. Fit transferred student modules to teacher outputs before end-to-end KD. For incompatible widths and norms, optimize reconstruction rather than assume direct slicing is exact.
5. Dense SwiGLU f(x)=W_d[SiLU(W_g x) * W_u x] partitions exactly as sum of neuron-group outputs if all retained, no router weighting, apart from rounding. Initialize shared channels from broadly important circuits; cluster remainder by activation similarity and complementary salience. Sparse top-k drops contributions, creates approximation error. Progressive sparsification and KD recover behavior. Adding/removing/duplicating experts under budget requires measured fidelity. Do not assume dense neuron partition alone fills desired 10/15 expert layout.
6. Distill vision patch features and object grounding, learn smaller encoder/projector; do not blindly copy incompatible projector. Match teacher coordinates, OCR and visual tokens.
7. Evaluate compressed architecture before costly training; reject if errors irrecoverable or hardware latency unacceptable.

## Multi-teacher target
For input x and temperature tau, teacher p_j=softmax(z_j/tau). Reliability-weighted mixture q=sum alpha_j(x) p_j, alpha>=0 sum=1. For text, use 350M and 230M; for images, 450M. Initial weights text 0.8/0.2; tune on verified held-out examples. For tool tasks try 0.6/0.4; do not mix unrelated image condition or uncalibrated predictions. Validate correctness independently rather than favoring confidence.

Identity: sum_j alpha_j KL(p_j||p_S) = sum_j alpha_j KL(p_j||q)+KL(q||p_S). The first term is irreducible disagreement. Cannot perfectly match every teacher when predictions conflict. Choose correct outputs and preserve domain-specific skills.

## Joint objective (proposed KPND; not a validated algorithm)
- Temperature-scaled logits: tau^2 KL(q||p_S), plus ground-truth CE.
- Feature matching: normalized student activations against learned projected teacher activations at aligned layers; guard against projection collapse; relational cosine/Gram loss on sampled tokens, not full quadratic history.
- Vision features, grounding boxes, OCR and image-conditioned output loss.
- Tool/action schema, arguments, completion/recovery labels and verified outcomes; train on student rollouts where possible.
- Nested KD: KL(stopgrad(p_Pro)||p_Flash), in addition to original teachers for both.
- Routing load-balancing and compute cost penalty, track expert utilization per domain.
- Quantization-aware functional loss: KL(stopgrad(p_FP16)||p_fakequant) + task loss; preserve sensitive modules at higher precision.
Joint L=lambda_F L_F + lambda_P L_P + lambda_N L_nested. Calibrate weights by gradient magnitudes and domain validation, not arbitrary equal loss weights. Both students need actual forwards when routes differ.

Constrained optimization: minimize objective under parameter budgets, measured latency/RAM/energy, and per-capability scores >= strongest applicable teacher minus epsilon. Track worst-domain retention and confidence intervals. Adaptive sampling / multipliers for degraded domains. For accuracy with meaningful chance baseline c, R=(student-c)/(teacher-c); do not use when denominator is near zero or negative. Report raw scores and paired bootstrap intervals too.

## Teacher cache
Full FP16 65,536 logits: 131,072 bytes/token, 131 TB per billion tokens per teacher. Cache top-k token IDs (uint16), probabilities (FP16), and FP32 residual mass: 4k+4 bytes/token (top32=132 bytes/token, 13.2 GB/100M). Actual pilot tensors are int64 indices + float32 probabilities, larger than planned compact representation. Store temperature, checkpoint ID, tokenizer hash and dataset row hash. Tail mass is a single category: CE/KL computed on selected IDs and aggregated tail, loses details of tail distribution. Use stable FP32 logsumexp over complement for exact tail mass if needed; avoid subtractive cancellation, compare sparse/full loss on calibration. Only cache selected training examples or on-the-fly teacher; count teacher generation compute and disk time. Full logits only on small difficult subsets. Do not fabricate distillation throughput.
