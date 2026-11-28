# MeetAI · Meeting transcript RAG

MeetAI answers questions about one English meeting, summarizes discussions and extracts cited decisions and action items. It reads TXT, Markdown and text-layer PDF files and runs on CPU without an API key.

## Problem statement

A meeting can assign a task, change its owner, and revise the deadline hundreds of turns later. A search for the project name can retrieve the original plan, a correction, and a different project with a similar name. The system must return the current answer and cite the lines that establish it.

In one checkpoint meeting, the baseline returned the revised deadline but named the former owner. Both required pieces of evidence were in its context. In another case it correctly named the new owner but cited an unrelated calibration update. These failures motivate measuring retrieval, answer quality and citation support separately.

## Phase 3 results

The standard RAG remains the default. On 19 held-out questions it answered 13 with 57.9% factual-unit F1. MeetAI answered 9 with 40.4% F1. MeetAI reduced unsupported claims from 5/36 to 1/26 and median fresh-query latency from 50.01 s to 13.36 s. Its slowest queries took longer.

| Held-out measure | Standard RAG | MeetAI | Engineering target |
| --- | --- | --- | --- |
| Answer correctness, factual-unit F1 | 57.9% | 40.4% | Complex subset below |
| Complex answer F1 (11 questions) | 56.4% | 33.4% | +10 points. Missed |
| Evidence recall (17 eligible) | 68.4% | 56.4% | +10 points. Missed |
| Unsupported claims | 5/36 (13.9%) | 1/26 (3.8%) | 30% relative reduction. Met |
| Fresh query P95 | 65.01 s | 69.64 s | 20% reduction. Missed |
| Fresh ingestion throughput | 4,662 tokens/s | 4,609 tokens/s | At least 80% of baseline. Met |
| Peak process RAM, primary run | 4.96 GiB | 5.31 GiB | Within approximately 12 GB. Met |

The test roster includes nine real and ten synthetic questions. Both systems correctly abstained on the two deliberately unanswerable questions. At 20,000 speaker turns, MeetAI recovered the revised owner and date. The baseline returned the previous owner. [Phase report](PHASE_REPORT.md) · [Raw scores](results/phase3/scores.json) · [Saved benchmark batches](results/phase3/checkpoints)

## Solution and architecture

Both systems use the same speaker turns, BGE-small embeddings, BM25, MiniLM reranker, Qwen3-4B generator and citation format.

| Stage | Standard baseline | MeetAI |
| --- | --- | --- |
| Organize | Fixed 160-token children with two-child parents | Group neighboring children into discussion blocks by embedding similarity. Build sparse cross-block links from shared terms and semantic neighbors. Record explicit, unambiguous aliases with source IDs. |
| Retrieve | Rerank 12 candidate passages and expand three children | Start with the same hybrid search. For missing evidence, revisions or topic questions, also inspect parent blocks, remote links and alias references. Rerank at most 20 source turns. For ordinary fact and topic questions, include neighboring dialogue when it helps preserve a response with its question. |
| Assemble | Chronological evidence under 1,024 tokens | Prioritize complementary facts, filter similar project names, deduplicate and restore source order. The simple route has a 320-token ceiling and the expanded route has 1,024. |
| Validate | Check that cited turns were delivered | Also check numbers, named subjects and evidence for revisions. A local entailment model scores each claim against its citations. Unsupported claims can trigger abstention. |
| Summarize or extract | Contiguous map/reduce summaries | Select turns across discussion blocks, consolidate original citations hierarchically, and produce summaries or typed minutes with cited owners and deadlines. |
| Reuse | SQLite index and exact-answer cache | Also persist the hierarchy and links. The two systems have separate answer-cache keys. |

On the 190-turn Juniper development fixture, MeetAI returned **Marek** at turn 145 and **May 9** at turn 170. A separate question needed turn 23 to connect Juniper to its internal name and turn 94 to establish the **Cedar** gate. Both citations appeared in the answer. These are Phase 2 functional examples. The separate held-out protocol uses previously unseen meetings. [Executed Phase 2 cases](results/phase2-functional.json)

## Datasets

| Dataset | Phase 3 use | Source |
| --- | --- | --- |
| ELITR-Bench | Six factual questions from official English test2 meetings 001–003. | [Questions and reference answers](https://github.com/utter-project/ELITR-Bench) · [Original transcripts](https://hdl.handle.net/11234/1-4692) |
| QMSum | Three topic-summary questions from official test meetings Bed003, Bmr006 and ES2004a. | [Dataset and annotations](https://github.com/Yale-LILY/QMSum) |
| MeetingBank | First and longest-by-word-count test agenda segments for indexing throughput and RAM. | [Dataset downloads](https://huggingface.co/datasets/huuuyeah/meetingbank) · [Project](https://meetingbank.github.io/) |
| MeetAI-Stress | Ten questions from two held-out scenarios. Separate scale tests exercise up to 500,000 source tokens and 20,000 speaker turns. | [Held-out generator and ground truth](bench/phase3_data.py) |

The original URLs and SHA-256 checksums are in the [base manifest](configs/assets.json) and [Phase 3 additions](configs/phase3-assets.json). The [benchmark protocol](BENCHMARK.md) lists the disjoint tuning and evaluation splits. See [source and license notes](SOURCES.md) for reuse terms.

## Phase 1 baseline measurements

| Checkpoint workload | Questions | Answer correctness, factual-unit F1 | Evidence recall | Unsupported claims |
| --- | ---: | ---: | ---: | ---: |
| ELITR-Bench, real QA | 8 | 63.3% | 62.5% | 3/13 |
| QMSum, real topic summaries | 4 | 0.0% | 6.25% | 1/14 |
| MeetAI-Stress, synthetic QA | 10 | 65.0% | 87.5% | 1/8 |

On QMSum the baseline returned information about the meetings but missed all scored reference facts. For example, an answer about microphone quality omitted the requested setup guidance about consent, digit reading and microphone placement. This four-question result establishes a failure to investigate.

The benchmark measured **25.28 s P95** for 44 requests that required fresh inference, **0.166 ms P95** for 110 exact cache hits, and **5.00 GiB** peak process RAM. Eight fresh indexes processed **190,037 source tokens at 7,357 tokens/s**. The largest input was an **84,887-token MeetingBank agenda segment**. Hardware was a six-thread AMD EPYC CPU run. Measurements on the target Ryzen laptop remain open.

## Project record

| File | Contents |
| --- | --- |
| [Phase report](PHASE_REPORT.md) | Current phase, measurements, decisions, limitations and handoff |
| [Paired results](results/phase3/scores.json) · [Verification](results/phase3/verification.json) | Phase 3 comparison, component ablations, confidence intervals and input-format checks |
| [MeetAI settings](configs/meetai.json) · [Functional results](results/phase2-functional.json) | Current settings and archived Phase 2 acceptance outputs |
| [Benchmark protocol](BENCHMARK.md) | Data splits, six metrics, claim-review rules and reproduction commands |
| [Research and dependencies](SOURCES.md) | Research decisions, upstream data terms, model sources and pinned assets |
| [Frozen settings](configs/baseline.json) | Winning retrieval settings and generator configuration |
| [Tuning trials](results/tuning.json) | All 24 configurations and the selection outcome |
| [Checkpoint measurements](results/checkpoint.json) | Per-question evidence, latency, token use and ingestion measurements |
| [Quality scores](results/scores.json) | Dataset and category results for the six metrics |
| [Claim reviews](results/claim_review.json) · [Validation](results/validation.json) | Scoring decisions, prediction hashes and evidence replay |

## Local entry points

The CLI defaults to the frozen baseline for existing callers. Use `--system meetai` for linked retrieval. `--extract` selects MeetAI automatically.

```bash
bash scripts/setup.sh
.venv/bin/python -m meetai examples/launch.pdf --system meetai --ask "Who is the current launch owner?" --trace
.venv/bin/python -m meetai examples/riverside.txt --system meetai --summary
.venv/bin/python -m meetai examples/riverside.txt --extract
.venv/bin/python -m meetai examples/launch.md --system baseline --ask "Who is the current launch owner?"
```

Every released claim includes source IDs. The `evidence` object resolves them to the speaker, original text, turn number and timestamp when available. Extracted minutes can include decisions, actions, commitments, open issues and follow-ups. An absent or unsupported owner or deadline is returned as `null`.
