# Phase 4 benchmark checkpoints

Each completed folder records measurements from both systems on the same CPU runner. A JSON manifest records the experiment fingerprint, run ID, source commit and SHA-256 for every result. The hosted workflow publishes pairs as they finish.

Pick up from the delivery branch and check the saved state. The pending command works with the Python standard library.

```bash
python -m bench.phase4 --pending
```

The review packets contain model predictions and corresponding source evidence. They are encrypted with the project's public certificate. The private recovery file stays in the project recovery folder. A reviewer can restore only completed packets without running inference.

```bash
.venv/bin/python -m bench.phase4_score --review-key /path/to/review-private.pem
.venv/bin/python -m bench.phase4_score
```

The second command combines all finished batches and grades the exact published fingerprints using the saved adjudications. Previously reviewed answer digests can be reused across matching question IDs. Source and model assets are downloaded from their original providers. [Hosted workflow and artifacts](https://github.com/onlysasikiran/meetai/actions/runs/46203604582) · [Frozen inputs](../../../../configs/phase4-freeze.json)
