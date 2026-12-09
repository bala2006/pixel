# Optimization lab — version 2 retry

Same protocol as V1, exact notebook archived at experiments/pixel2/optimization-lab-v2.ipynb; source pin b88568d4dffd652655ec707edbf1d27e08242c3c. V1 terminated before benchmark execution due to 110s checkpoint download timeout. New preflight checks mounts first; tries exact dataset v3 with up to 300s then verified smoke-output copy with up to 240s; bounded global preparation budget, same expected SHA and bytes, rejects corrupt inputs. CLI error output withheld to avoid leaking signed URLs. The 45-minute maximum session cap remains. No new performance or quality claims, no production authorization. No second simultaneous session.

## Submission

Provider accepted version 2 of kernel 150728251; status RUNNING; exact archived code cells matched. [Notebook](https://www.kaggle.com/code/sekhar826/pixel-2-optimization-lab-v1). CI workflow 48276037478 completed successfully and PR #14 merged. No live logs were returned at the latest check. No measured GPU results yet. This version does not implement periodic remote publication; per-case evidence is local and may be lost on abrupt termination. See the mandatory durability amendment in the lab plan. No production promotion.
