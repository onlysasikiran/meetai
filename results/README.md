# Benchmark results

| Location | Contents |
| --- | --- |
| [Latest benchmark](performance/README.md) | The 42-question replay, paired measurements, host capacity, claim reviews and verification |
| [Reference results](reference/) | The earlier scores and review records used to reproduce the current dashboard and scores |
| [Archived checkpoints](../unnecessary-files/results/) | Earlier raw measurements, configuration sweeps, audits and recovery batches |

The current scorer verifies input fingerprints and joins each real answer to its reviewed digest. The static dashboard uses the saved scores and scale cases. From the repository root, with the pinned environment installed, run the following checks.

```bash
.venv/bin/python -m bench.performance_score
python3 scripts/render_dashboard.py --check
```

[Datasets and evaluation](../DOCUMENTATION.md#datasets) · [How to repeat a measurement](../DOCUMENTATION.md#reproduce-and-verify) · [Dashboard](../dashboard.html)
