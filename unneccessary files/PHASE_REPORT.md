# Phase 4 · Final MeetAI delivery

**Problem.** The relevant parts of a transcript can disagree about an owner, deadline or release requirement. MeetAI has to return the current answer and cite the original discussion that establishes it.

**What made Phase 3 weaker.** Its smaller evidence selections dropped relevant dialogue. Its strict validator also dropped correct claims. Phase 3 reached 40.4% F1 with validation. The same generations reached 55.4% after removing that validator. Standard RAG reached 57.9%. [Phase 3 measurements](../results/phase3/scores.json)

## Changes verified in Phase 4

- Kept the tuned 12-candidate parent retriever for open questions. In development this recovered 53.8% of answer evidence on the real questions. Expanding to 24 candidates with the same packer retrieved 48.7%. [Development comparison](../results/phase4/development.json)
- Resolve explicit owners, deadlines and release gates directly from source evidence. Alias answers cite the relationship and the requirement. When chronology or scope is unclear, use the linked evidence and model. The shipped open QA path uses the standard generator and citation parser. [Technical audit](AUDIT.md)
- Delivered local QA, a meeting summary, structured minutes, source evidence display, JSON export, setup scripts and Docker Compose. [README](../README.md)

## Shipped release

The first comparison improved overall F1 and exposed a regression. On 15 real questions outside attendance, the candidate scored 21.4% F1 against 36.1% for standard RAG. The final configuration preserves the standard evidence, prompt and answer parser on open requests. The final audit checked exact prompt and evidence identity on all 15. Meeting-specific handling applies to explicit attendance, scoped decisions and alias links. [Exact parity](../results/phase4/release/standard-path-audit.json)

The shipped MeetAI scored 71.4% F1 versus 52.4% for standard RAG on 14 follow-up questions. The four new real QMSum questions received identical answers and evidence from both systems. The improvement came from the ten controlled questions on owners, deadlines, aliases and unknowns.

| Shipped release | Standard RAG | MeetAI |
| --- | ---: | ---: |
| Factual-unit F1 | 52.4% | 71.4% |
| Evidence recall | 45.8% | 66.7% |
| Unsupported claims | 1/21 (4.8%) | 1/19 (5.3%) |
| Fresh query median / P95 | 16.02 s / 23.41 s | 0.01 s / 22.50 s |
| Ingestion throughput | 6,829 tokens/s | 7,321 tokens/s |
| Peak process RAM | 4.90 GiB | 5.11 GiB |

On the 10 controlled questions, F1 was 73.3% for standard RAG and 100.0% for MeetAI. The four QMSum cases scored 0.0% F1 in both systems. MeetAI skipped generation on 8 of 14 fresh requests. Both systems ran on the same AMD EPYC 9V74 80-Core Processor with 6 threads. The small follow-up confirms the routing and controlled decision gains. [Release scores and measurements](../results/phase4/release)

## Initial Phase 4 comparison

The initial candidate scored 57.7% F1 against 42.8% for standard RAG on 35 fresh questions. It skipped generation on 13 of those requests. The full breakdown includes the real-meeting answers and the separately generated stress cases.

| Fresh comparison | Standard RAG | MeetAI |
| --- | --- | --- |
| Factual-unit F1 | 42.8% | 57.7% |
| Evidence recall | 62.0% | 69.1% |
| Unsupported claims | 8/71 (11.3%) | 4/71 (5.6%) |
| Fresh latency, median / P95 | 44.76 / 63.07 s | 31.70 / 64.49 s |
| Ingest throughput | 7,191 tokens/s | 6,873 tokens/s |
| Peak RAM | 4.95 GiB | 5.16 GiB |

B is standard RAG and M is MeetAI. Both processed 270,058 tokens across the fresh measurement set and the two real MeetingBank agenda segments. Each pair used the same host, model files, evidence ceiling and output limit. Reported response time excludes model startup and index construction. Exact cache P95 was 0.098 ms for standard RAG and 0.107 ms for MeetAI. [Protocol](BENCHMARK.md) · [Raw checkpoints](../results/phase4/checkpoints)

| Workload | Questions | F1, B / M | Recall, B / M | Answered, B / M |
| --- | --- | --- | --- | --- |
| ELITR-Bench | 15 | 34.5% / 43.3% | 58.5% / 67.0% | 9 / 10 |
| QMSum | 5 | 20.2% / 14.1% | 21.5% / 21.5% | 5 / 5 |
| MeetAI-Stress | 15 | 58.7% / 86.7% | 83.3% / 91.7% | 9 / 10 |
| All real | 20 | 30.9% / 36.0% | 49.2% / 55.6% | 14 / 15 |
| Real without attendance | 15 | 36.1% / 21.4% | 42.2% / 42.2% | 12 / 11 |

| MeetAI minus standard RAG | Measured difference | 95% paired interval |
| --- | --- | --- |
| All-question F1 | +14.9 pp | -1.8 to +30.9 pp |
| Complex question F1 | +15.2 pp | +5.2 to +28.9 pp |
| Evidence recall | +7.1 pp | -0.7 to +15.1 pp |
| Unsupported claim rate | -5.6 pp | -11.6 to +2.6 pp |
| Fresh P95, relative | +2.3% | -7.4 to +6.0% |

The engineering targets were ten percentage points of additional complex F1 and evidence recall, 30% fewer unsupported claims, 20% lower fresh P95, at least 80% of the baseline's ingestion throughput, and about 12 GB or less RAM. The initial candidate gained 15.2 points in complex F1 and 7.1 points in recall. Unsupported claim rate fell by 50%. Fresh P95 rose by 2.3%. Throughput was 95.6% of standard RAG's.

On the 19 Phase 3 regression questions, standard RAG scored 57.9% and the Phase 4 candidate scored 70.0%. The separately published Phase 3 MeetAI scored 40.4% on that roster. Both systems ran on the same host within each replay pair. Phase 3 used earlier hosts and recorded output fingerprints separately. [Scored measurements and interval details](../results/phase4/scores.json)

## Large transcripts and reliability

| Actual source tokens | Speaker turns | Build seconds, B / M | Mean answer seconds, B / M | Evidence recall, B / M |
| --- | --- | --- | --- | --- |
| 5,024 | 219 | 0.45 / 0.46 | 46.58 / 0.01 | 75.0% / 100.0% |
| 20,019 | 852 | 1.82 / 1.73 | 48.07 / 0.01 | 75.0% / 100.0% |
| 50,017 | 2,070 | 3.22 / 3.30 | 33.28 / 0.01 | 100.0% / 100.0% |
| 100,012 | 4,089 | 8.51 / 8.40 | 54.42 / 0.01 | 100.0% / 100.0% |
| 250,040 | 10,147 | 20.66 / 21.06 | 48.87 / 0.01 | 50.0% / 100.0% |
| 500,023 | 19,855 | 41.73 / 42.07 | 47.74 / 0.01 | 75.0% / 100.0% |
| 503,752 | 20,000 | 42.39 / 43.12 | 49.07 / 0.01 | 50.0% / 100.0% |

Each scale row uses the same owner/deadline and alias/gate questions for both systems. This scoped path is also used in the shipped release. At 20,000 turns MeetAI cited the revised owner and date while standard RAG returned the former owner. At 20,019 tokens, TXT, Markdown and text-layer PDF gave identical answers and delivered evidence IDs within each system. Peak MeetAI RAM across the scale tests was 5.72 GiB. [Saved pairs](../results/phase4/checkpoints)

The hosted suite passed 43 tests. The shipped build passed 44 tests locally. The live HTTP smoke returned the correct cited owner from a PDF. The real-model interface check also exercised whole-meeting summaries, structured minutes and exact replay after the release correction. The GitHub runner built the Docker image, started both Compose services and verified a model-backed HTTP answer inside the API container. [Release acceptance](../results/phase4/release/acceptance.json) · [Interface outputs](../results/phase4/interface-local.json) · [Hosted audit and results](https://github.com/onlysasikiran/meetai/actions/runs/46203604582)

## Limitations

The initial set contains 20 real and 15 synthetic questions. Five real questions test meeting attendance. The data spans 13 QA meetings. Results for broader topics and real questions without attendance are reported above. A single Work reviewer graded the recorded outputs with system labels hidden. The large synthetic fixtures use repetitive dialogue. Timing covers the hosted CPUs listed in the batch records. The target Ryzen laptop and scanned PDFs were outside the tested hardware and file formats.

All measured batches are saved so the experiment can resume and rescore without repeating inference. [Recovery instructions](../results/phase4/checkpoints/README.md)
