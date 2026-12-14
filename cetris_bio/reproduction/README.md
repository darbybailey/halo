# Timed reproduction

On December 14, 2026 UTC, a fresh Modal B200 worker ran the exact paired command in the submission. Wall time inside the worker was 172.025 seconds for the command. The worker mounted the existing cache and the archived adapter. No saved predictions were included in its payload.

The cached base reference matched the revision in the recovered PEFT configuration, `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. The recovered weight SHA-256 was `f8b098ae11625d3c9e28db0452897442ba79c5eb2aa0ec82fc9f9eb8b3703367`. All six generated JSONL files, including both prompt formats and 4,608 responses overall, matched the original files byte for byte. This is a reproducibility check on the same evaluation items. The number of independent test cases remains 384.

Run `python -B cetris_bio/reproduction/check.py` to compare the [new digests](report.json) against the saved predictions. For an independent GPU run follow the [main instructions](../README.md). The adapter hash in the original training metadata refers to weights, and its config hash refers to the training YAML. The separate PEFT configuration hash is recorded in this report.
