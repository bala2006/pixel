# Shared training components

`BalancedModel` preserves the original state dict names; `baseline` reproduces the rank-local seven-domain mean CE, and `weighted` and `masked` are experimental full-vocabulary alternatives. `BalancedCursor` never consumes a batch before commit. `synchronized_step` coordinates nonfinite gradients and retries the same inputs. Existing `pixel2.train` and archived notebooks remain unchanged.

These components are not yet an end-to-end production trainer. CPU tests must pass, then validate against exact balanced DDP V2 parent/pools, including complete gradient parity, optimizer replay, retention, and fresh-process restore. Long streaming and remote publication are separate gated tasks.
