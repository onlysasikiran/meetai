# MeetAI performance replay

The replay uses the three published question rosters with the latest code and pinned model files. The host details and input fingerprints are saved with every run. [Host capacity, thread count and GPU use](hardware.json) This checkpoint measures first ingestion, unchanged reopen on disk, unchanged reuse in memory, reingestion after an edit and query-to-result time.

| Workload | Sources | Standard RAG | MeetAI |
| --- | --- | --- | --- |
| Mixed follow-up · 14 questions | Four QMSum test meetings and two generated meetings | [Measurements](followup-baseline.json) | [Measurements](followup-meetai.json) |
| Real topic cohort · 10 questions | Five separate QMSum test meetings | [Measurements](topics-baseline.json) | [Measurements](topics-meetai.json) |
| Controlled scale · 18 questions | Nine generated inputs, two questions per input | [Measurements](scale-baseline.json) | [Measurements](scale-meetai.json) |

Each timed process saves after every completed transcript. The recorded QA fingerprint links each reviewed prediction to the result. Raw corpus-derived answer text stays in the encrypted review archive. The public controlled-fixture rows include actual answers and citations.

- [Scored results](scores.json), with hardware attached to each cohort
- [Verification results](verification.json)
- [Topic prompt development trial](topic-pilot.json)
- [Reviewed scale outcomes](scale-reviews.json)
- [New digest-linked reviews](reviews.json) and encrypted packets for the [14-question run](followup-review.cms), [standard topic run](topics-baseline-review.cms) and [MeetAI topic run](topics-meetai-review.cms)
- [Dashboard](../../dashboard.html) and [recording](../../meetai-dashboard.mp4)
- [Runner](../../bench/performance.py) and [scorer](../../bench/performance_score.py)

[Dataset links and manifests](../../README.md#benchmark-datasets) · [All benchmark records](../README.md)
