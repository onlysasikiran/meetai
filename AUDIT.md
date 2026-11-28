# Phase 4 technical audit

## Findings and fixes

| Finding | Change | Verification |
| --- | --- | --- |
| The Phase 3 retriever lost required evidence when its turn shortlist displaced relevant parent passages. | Use the tuned 12-candidate parent retriever for open QA. Scoped decisions retain temporal and alias retrieval. The six development configurations compared 12, 24 and 36 candidates under the same evidence ceiling. | [Development traces](results/phase4/development.json) |
| Phase 3 strict grounding rejected some correct answers. The same generations scored 40.4% F1 with validation and 55.4% without it. | Keep strict validation on unresolved scoped decisions. For open QA check citation scope, literal numbers and named placeholders, then veto apparent contradictions. | [Phase 3 validation ablation](results/phase3/scores.json) · [Phase 4 review rubric](BENCHMARK.md) |
| Generation dominated latency. Explicit ownership, deadlines and gate requirements can be read directly from cited source turns. | Answer only supported explicit records on that route. When scoped statements conflict, fall back to retrieval and generation. A gate linked through an alias carries both citations. | [Regression tests](tests/test_phase4.py) · [Model-backed results](results/phase4/checkpoints) |
| The old benchmark assumed one generation per answer. It also ran the standard system first on every host. | Count actual model calls. Pair both systems in separate processes on one host and choose order by a fixed batch hash. Record input and platform fingerprints in each batch. | [Freeze](configs/phase4-freeze.json) · [Runner](bench/phase4.py) |
| An interrupted or corrupt checkpoint could invite regeneration or a skipped replacement. | Validate every manifest and content hash before reusing an existing result. Publish each finished pair immediately. | [Resume and recovery](results/phase4/checkpoints/README.md) |
| Anonymized speaker tags and ambiguous reference summaries can skew comparisons. | Grade exact outputs with the same rubric for both systems. The evaluation records reference discrepancies before scoring. Report the real subset without attendance questions as well. | [Roster and reference notes](configs/phase4-protocol.json) |
| An uploaded filename, unsupported file type, empty question or over-limit input must fail predictably. | Use a temporary file with a known extension, bound the upload, validate operations, and release the file after the request. Serialize local model execution. | [API tests](tests/test_phase4.py) · [Interface acceptance](bench/phase4_acceptance.py) |

## Scope checked

The review covered ingestion and fragment IDs, sparse and dense ranking, alias and chronology logic, claim validation, structured output, cache identity, API input handling, setup, container configuration, measurement fairness, and result reproducibility. Runtime and benchmark verification ran in separate hosted jobs. The qualitative output review was performed with system labels removed. It was one Work review pass.

Models, datasets and dependencies are pinned with sources in [SOURCES.md](SOURCES.md). The API and UI launch on loopback in the local script. Docker exposes the UI on loopback. The SQLite index and exact answers persist on the local machine or in the named cache volume. PDF support uses an existing text layer.
