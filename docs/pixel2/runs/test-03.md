# Test 3 — Mathematical compression

Completed and failed executions only, in chronological version order. Gaps in version numbers are intentional. Original numeric evidence is linked below.

## Test 3 V3 — execution PASS; direct compression fidelity POOR

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test3-weight-transfer) · [Source](../../../experiments/pixel2/test3-weight-transfer.py) · [Metadata](test3-v3/metadata.json) · [Raw logs](test3-v3/logs.json) · [Results](test3-v3/results.json) · [All 12 cases CSV](test3-v3/metrics.csv)

### Hypothesis and method

Compare random orthogonal projection, randomized low-rank SVD and token-frequency-weighted SVD at ranks 128 and 256 on each teacher's actual 65,536 × 1,024 embedding matrix. Reconstruct the original matrix in its original shape, substitute it into the existing teacher, measure next-token KL, CE and top-1 agreement on six small held-out authored examples (74 next-token positions per teacher, inferred from reported agreement increments). The same original embeddings are restored after each case. No student recovery training is performed. The script calculates original teacher CE but does not print it; baseline CE cannot be recovered from these logs.

![Top-1 agreement](test3-v3/agreement.svg)

![KL divergence](test3-v3/kl.svg)

![Relative squared reconstruction error](test3-v3/reconstruction.svg)

| Teacher | Method | Rank | Relative squared error | Weighted squared error | KL nats/token | CE nats/token | Top-1 agreement |
|---|---|---:|---:|---:|---:|---:|---:|
|350M|random_orthogonal|128|87.716%|87.715%|8.1430|11.4701|1.351%|
|350M|random_orthogonal|256|75.197%|75.200%|6.4706|11.0748|5.405%|
|350M|unweighted_svd|128|60.368%|60.320%|9.1619|16.0000|2.703%|
|350M|unweighted_svd|256|49.581%|49.565%|7.8560|14.9230|1.351%|
|350M|calibration_weighted_svd|128|60.422%|60.273%|8.2915|15.2532|2.703%|
|350M|calibration_weighted_svd|256|49.630%|49.479%|7.5936|15.0289|4.054%|
|230M|random_orthogonal|128|87.557%|87.558%|7.0094|10.6933|0.000%|
|230M|random_orthogonal|256|75.002%|75.002%|6.1158|10.4924|14.865%|
|230M|unweighted_svd|128|71.437%|71.396%|4.2463|8.9210|13.514%|
|230M|unweighted_svd|256|58.947%|58.937%|3.5027|9.1118|14.865%|
|230M|calibration_weighted_svd|128|71.482%|71.335%|3.6483|8.5739|14.865%|
|230M|calibration_weighted_svd|256|59.009%|58.852%|2.9011|8.6272|16.216%|

### Findings

- All 12 cases completed; the final measured case occurred at 26.13s from script timing origin. No exceptions in captured logs. Exact GPU wall-clock charge is not isolated here.
- Original matrix: 67,108,864 parameters per teacher. Rank 128: 8,519,680 factor parameters (7.88x compression); rank 256: 17,039,360 (3.94x).
- 350M: random rank 256 yields lowest observed KL (6.4706) and highest top-1 agreement (5.41%); standard rank 256 SVD minimizes unweighted squared reconstruction error (49.58%). Low reconstruction error does not imply preserved function.
- 230M: weighted rank 256 yields best observed KL (2.9011) and top-1 agreement (16.22%); weighted rank 128 gives lowest CE among tested variants (8.5739).
- Frequency weighting is weak calibration, not activation- or Hessian-aware fitting. The embedding/output tying status was not logged; potential coupled impact on output head remains unverified. The pretrained teacher hidden width is 1024, while proposed student width is 512; factors are NOT directly compatible with the complete student without learned alignment.
- Reject direct untrained matrix truncation as a validated knowledge preservation method. Next test: joint functional reconstruction of embedding/output head and projected hidden states, rank sweep including 512, controlled recovery optimization, uncompressed baseline, held-out CE/KL/top-1 and larger independent validation, compare with a random-init student. No guarantee of lossless transfer.
- Rank-128 weighted factor tensors remain in Kaggle output; rank-256 factors were not persisted. No binary artifact copied to Git. Only tiny authored validation, not model intelligence or generalization.

### Decisions

Test 4 V2 launched separately after Test 3 completed, with the original full-depth feasibility source. It does not integrate the compressed factors, and does not validate full pretrained transfer. No production training authorization.
