# Entropy audit

Read-only Run A checkpoint diagnostic. See [results](../../results/dialogue_css_entropy_audit_20261209/README.md). The script verifies frozen source hashes, recomputes training priors, replays original test predictions and compares raw vs prior-adjusted entropy at inference only. No training or production model change. Commands and device records are in the results status.json; physical GPU2 on biggpu, never GPU4.
