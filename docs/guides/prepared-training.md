# Prepared-data training candidate

**Not GPU-validated. No production authorization.** Use only after the owner authorizes a new experiment; do not restart the cancelled throughput job automatically.

Prerequisites: the exact private step-11886 checkpoint (SHA in config), frozen `prepared.json` from completed balanced DDP V2 with independently recorded SHA, original data manifest, compatible dual T4 environment. Do not substitute an unverified artifact. Use a fresh attempt ID and empty local checkpoint chain.

```sh
python scripts/training/run_prepared.py \
  --config configs/pixel2/training/balanced-prepared.json \
  --prepared /private/prepared.json --prepared-sha256 ACTUAL_SHA256 \
  --parent /private/checkpoint-step-000000011886-2b25421bccdf.pt \
  --output /private/evidence --attempt smoke-v1 \
  --checkpoint-root /private/candidate-checkpoints --seconds 400
```

The wrapper enforces a bounded subprocess lifetime. Model state and nested losses retain the existing parameter naming and baseline objective. Alternative weighted/masked objectives require measured gradient and optimizer parity before adoption; larger batches change optimization dynamics. Local checkpoints use the existing persistent checkpoint API and a separate candidate identity. A fresh-process local restore may use `--restore-local` and a new attempt ID with the same exact config and source/data identity when updates remain; full restore parity is not established by this implementation. Do not overwrite the production parent or publish a candidate as production. Raw evaluation and sample ledger outputs may contain restricted data and stay private until reviewed/redacted. The runner does not populate every research contract file automatically; complete the archive with actual environment, artifact manifest, reproduction instructions and decision after the run.
