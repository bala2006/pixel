# Test 2 — Four-layer throughput

Completed and failed executions only, in chronological version order. Gaps in version numbers are intentional. Original numeric evidence is linked below.

## Test 2 V1 — PASS

[Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-test2-throughput) · [Exact source](../../../experiments/pixel2/test2-throughput.py) · [Metadata](test2-v1/metadata.json) · [All logs](test2-v1/logs.json) · [Structured results](test2-v1/results.json) · [8 cases CSV](test2-v1/metrics.csv)

![Measured throughput](test2-v1/throughput.svg)

| Batch/GPU | Reference tok/s | Sorted tok/s | Sorted peak GiB |
|---:|---:|---:|---:|
|1|1220.52|1492.10|1.2806|
|2|2419.07|2999.03|1.5549|
|4|4748.22|5538.42|2.1055|
|8|8317.66|9471.01|3.2089|

Sorted dispatch improves matched-batch throughput by 13.9–24.0%. Initial max output difference 0.00108152; tolerance passed, not bitwise equivalence. 9.13x vs V4 uses a different timing method. Cached repeated text only; no production or quality inference. Recommend full-depth sweep before selecting production batch.
