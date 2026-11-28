# Phase 3 · Benchmarking and optimization

**Problem.** Meetings can change an owner or deadline, and a project can appear under two names. A relevant search result can still support an obsolete answer. This phase tested whether reconstructing evidence improves answers enough to justify the extra work.

**Decision.** The standard RAG remains the default. On 19 held-out questions it answered 13 with 57.9% factual-unit F1. MeetAI answered 9 with 40.4% F1. MeetAI reduced unsupported claims from 5/36 to 1/26 and median fresh-query latency from 50.01 s to 13.36 s. Its slowest queries took longer. The linked configuration stays available through `--system meetai`. [Architecture](README.md#solution-and-architecture) · [Frozen configuration](configs/meetai.json)

## Held-out results

| Held-out measure | Standard RAG | MeetAI | Engineering target |
| --- | --- | --- | --- |
| Answer correctness, factual-unit F1 | 57.9% | 40.4% | Complex subset below |
| Complex answer F1 (11 questions) | 56.4% | 33.4% | +10 points. Missed |
| Evidence recall (17 eligible) | 68.4% | 56.4% | +10 points. Missed |
| Unsupported claims | 5/36 (13.9%) | 1/26 (3.8%) | 30% relative reduction. Met |
| Fresh query P95 | 65.01 s | 69.64 s | 20% reduction. Missed |
| Fresh ingestion throughput | 4,662 tokens/s | 4,609 tokens/s | At least 80% of baseline. Met |
| Peak process RAM, primary run | 4.96 GiB | 5.31 GiB | Within approximately 12 GB. Met |

Across ten fresh indexes, both systems read 216,420 source tokens. The longest real input was a 91,126-token MeetingBank agenda segment. Both used Qwen3-4B Q4, the same embeddings and query prompt, and a 1,024-token evidence ceiling. Each comparison ran on the same physical host for its pair. There were 38 fresh queries and 95 exact cache hits per system. Exact-hit P95 was 0.162 ms for standard RAG and 0.170 ms for MeetAI. [Benchmark protocol](BENCHMARK.md) · [Raw scores and category breakdowns](results/phase3/scores.json)

| Dataset | Questions | Answered, baseline / MeetAI | F1, baseline / MeetAI | Recall, baseline / MeetAI |
| --- | --- | --- | --- | --- |
| ELITR-Bench | 6 | 2 / 1 | 18.1% / 3.3% | 63.2% / 40.3% |
| QMSum | 3 | 3 / 2 | 8.3% / 4.8% | 11.1% / 5.6% |
| MeetAI-Stress | 10 | 8 / 6 | 96.7% / 73.3% | 93.8% / 87.5% |

On the nine real questions, F1 was 14.8% for standard RAG and 3.8% for MeetAI. Both systems abstained correctly on both unanswerable questions. Across the 17 answerable cases, standard RAG abstained four times and MeetAI eight. Specific citations supported 17/36 baseline claims and 19/26 MeetAI claims. Among the two held-out multi-hop questions, MeetAI retrieved all required evidence. A released gate answer still omitted the cited link between the alias and the project. [Reviewed output fingerprints](results/phase3/reviews.json)

| MeetAI minus standard RAG | Observed difference | 95% paired interval |
| --- | --- | --- |
| All-question F1 | -17.5 pp | -24.9 to -11.5 pp |
| Complex F1 | -23.0 pp | -28.7 to -18.2 pp |
| Evidence recall | -12.0 pp | -24.5 to +2.9 pp |
| Unsupported claim rate | -10.0 pp | -18.2 to -6.2 pp |
| Fresh query P95, relative | +7.1% | -8.4 to +10.7% |

Intervals resample complete meetings within each dataset, preserving the system pairing (5,000 draws). There are only eight QA meetings. [Per-meeting measurements and CPU types](results/phase3/batch-index.json)

## Bottlenecks and component decisions

Development used six meetings and 23 questions, including 21 with gold evidence. Recall below gives the three datasets equal weight. The four-question generation probe is diagnostic. A1 introduces the shared turn-level retrieval stage as well as the hierarchy, so its difference from A0 includes both changes.

| Cumulative version | Dev recall | Mean tokens | Retrieval | Four-question F1 |
| --- | --- | --- | --- | --- |
| A0 · Standard RAG | 70.4% | 842 | 94 ms | 37.5% |
| A1 · Hierarchy and turn reranking | 62.8% | 440 | 191 ms | 41.7% |
| A2 · Add semantic links | 55.0% | 448 | 186 ms | 0.0% |
| A3 · Add adaptive expansion | 53.9% | 441 | 186 ms | 0.0% |
| A4 · Add coverage selection | 41.1% | 297 | 178 ms | 50.0% |
| A5 · Smaller pool and dialogue windows | 50.3% | 324 | 144 ms | 50.0% |

Among the four predefined full-architecture candidates, Phase 2 scored 41.1% dev recall, a 20-turn pool alone scored 41.1%, and both windowed variants scored 50.3%. The 20-turn windowed version used 324 mean evidence tokens versus 375 with 36 candidate turns. Removing 16 cross-encoder slots reduced mean second-stage reranking from 87.6 to 52.8 ms. The configuration was frozen before held-out scoring. [All trials](results/phase3/dev.json) · [Freeze and selection rules](configs/phase3-freeze.json)

| One component removed from A5 | Dev recall | Mean tokens | Four-question F1 |
| --- | --- | --- | --- |
| Hierarchy | 54.4% | 359 | 50.0% |
| Semantic links | 52.2% | 298 | 25.0% |
| Adaptive expansion | 56.1% | 334 | 50.0% |
| Coverage selection | 63.1% | 509 | 16.7% |
| Smaller turn pool | 50.3% | 375 | 50.0% |
| Dialogue windows | 41.1% | 233 | 50.0% |

Windowing recovered adjacent evidence. Removing coverage selection improved broad development recall but lowered the four-question answer F1 to 16.7%. The four cases cannot establish a general benefit for the hierarchy or routing. The validation ablation reused the exact held-out generations. With the claim checks off, MeetAI answered 12/19 at 55.4% F1 and released one unsupported claim among 39 atoms. With checks on it answered 9/19 at 40.4% and released one among 26. The validator suppressed correct material and did not reduce the observed unsupported count on these generations. [Generation ablations](results/phase3/probe.json) · [Scores](results/phase3/scores.json)

Generation dominated first-pass query time, at 99.8% for the baseline and 98.9% for MeetAI. Mean generation took 50.35 s and 25.73 s. MeetAI delivered 367 evidence tokens per question versus 864. Its additional turn reranking and claim validation averaged 70 ms and 80 ms. Widening the retrieval ceiling to 2,048 tokens increased MeetAI recall from 56.4% to 63.7%. The 4,096 and 8,192 ceilings yielded the same 63.7% with the frozen candidate limits. Baseline recall stayed at 68.4% throughout the sweep. These larger-budget results measure retrieval only.

Including index construction, MeetAI was faster after one fresh question on five of eight meetings, and slower on all three QMSum meetings. Across the eight meetings, the median estimated savings after 1, 5 and 20 fresh questions were 9.7 s, 48.8 s and 195.1 s. These estimates apply each meeting's observed mean request cost to repeated fresh questions. [Per-meeting break-even estimates](results/phase3/scores.json)

## Large transcripts and input formats

B is standard RAG, M is MeetAI. The final row independently fixes the number of turns. Each test measured a complete transcript index and two fresh answers. Generator evidence stayed within 1,024 tokens.

| Actual source tokens | Turns | Ingest seconds, B / M | Peak GiB, B / M | Two-question evidence recall, B / M |
| --- | --- | --- | --- | --- |
| 5,024 | 219 | 0.49 / 0.50 | 4.81 / 5.00 | 75% / 100% |
| 20,019 | 852 | 1.99 / 1.86 | 4.83 / 5.02 | 75% / 100% |
| 50,017 | 2,070 | 4.61 / 4.63 | 4.88 / 5.08 | 100% / 100% |
| 100,012 | 4,089 | 7.61 / 7.38 | 4.95 / 5.15 | 100% / 100% |
| 250,040 | 10,147 | 22.96 / 22.64 | 5.16 / 5.36 | 50% / 100% |
| 500,023 | 19,855 | 47.07 / 47.67 | 5.55 / 5.74 | 75% / 100% |
| 503,752 | 20,000 | 61.03 / 61.33 | 5.55 / 5.74 | 50% / 100% |

MeetAI returned the correct revised owner, deadline and release gate at all seven TXT workloads. At 20,000 turns, standard RAG returned the former owner with the revised date. At 250,040 tokens it abstained on that question. At 20,019 tokens, TXT, Markdown and text-layer PDF produced identical normalized turns, evidence IDs and answers within each system. On all three formats the baseline abstained on the gate question and MeetAI answered it. Across all sizes, MeetAI's maximum observed process RAM was 5.74 GiB. [Baseline scale traces](results/phase3/scale-baseline.json) · [MeetAI scale traces](results/phase3/scale-meetai.json)

## Verification, limitations and next phase

- All 18 hosted batches completed. The verifier checked 22 frozen files, matched all ten source inputs, 76 fresh requests, 190 cache hits and 36 scale queries. The hosted suite passed 33 tests at launch. The extended local suite passed 35 after interruption recovery was added. After the final scoring change, all 32 non-integration tests passed, including the six Phase 3 tests and a regression for a truncated nonfactual line. [Hosted run](https://github.com/onlysasikiran/meetai/actions/runs/46132175836) · [Verification record](results/phase3/verification.json)
- The QA roster is small. The nine real cases use a subset of questions from two official test sets, and the ten synthetic questions share two controlled scenarios. One ChatGPT Work reviewer graded shuffled answer fingerprints. Synthetic scale workloads repeat a limited range of dialogue. Timing reflects four-vCPU Intel and AMD runners with six application threads and a fixed baseline-first order. The target Ryzen laptop and scanned PDFs remain untested.
- For Phase 4, start from this checkpoint, audit the scoring and fairness independently, and inspect the real-meeting false abstentions and missing alias citations. The dedicated folder stores per-batch results with checksums. Scoring can be replayed from the public records without loading the model. A rerun uses intact completed batches. [Recovery](results/phase3/checkpoints/README.md) · [Reproduction](BENCHMARK.md#resume-or-rescore-phase-3) · [Phase 2 checkpoint](https://github.com/onlysasikiran/meetai/blob/a757327a82391773402626a3d5ea140d4de44612/PHASE_REPORT.md)
