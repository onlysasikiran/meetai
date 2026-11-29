# MeetAI documentation

## Project at a glance

| | |
| --- | --- |
| **Problem** | A meeting can propose one owner, approve another and use a different project name in a later decision. A cited answer needs the current fact and the source turns that establish it. |
| **Input** | One English transcript in TXT, Markdown or a PDF with a usable text layer. |
| **Output** | Cited answers, a whole-meeting summary or typed minutes with decisions, actions, commitments, open issues and follow-ups. |
| **Baseline** | Tuned sparse and dense retrieval with a cross-encoder reranker, parent passages and a local Qwen generator. |
| **MeetAI** | Uses the baseline for general QA and adds routing for explicit decisions, aliases, attendance, wider topic evidence and whole-meeting processing. |
| **Runtime** | Python, FastAPI, Streamlit, SQLite, ONNX Runtime and llama.cpp. Inference uses a local CPU. |

## Problem statement

Consider a transcript where Alex volunteers to own a launch, Priya is later assigned ownership, and the same release is called “Project Orchid” when the group agrees on a security gate. A relevant passage can include Alex or Orchid without establishing the current answer. There may also be no explicit owner. The system needs to distinguish similar names, preserve revisions, recover evidence spread across the transcript and abstain when the available evidence is insufficient.

The baseline addresses relevance and context with hybrid search, reranking and neighboring dialogue. The residual cases depend on speaker-turn order and explicit relationships between several pieces of evidence. Whole-meeting tasks also need coverage across topic blocks when a full transcript exceeds the generator context.

## What each system implements

| Layer | Standard RAG | MeetAI |
| --- | --- | --- |
| Parsing | Extract text, normalize speaker turns and split long turns into citation-addressable fragments. | Shares the same parser and fragment format. |
| First-stage retrieval | BM25 lexical scores and BGE-small cosine similarity over 160-token child chunks. Fuse ranks with reciprocal rank fusion at `k=60`. | Uses this pipeline for general QA. Adds topic blocks, a bounded graph and scoped metadata for meeting-specific routes. |
| Reranking | Score the top 12 question/passage pairs with a MiniLM cross-encoder. Seed evidence with the three highest-ranked chunks and allow parents of up to two children. | Reuses this search. Recognized broad topic questions retain all baseline evidence and add neighboring discussion within the remaining budget. |
| Chronology | Pack fragments from nominated passages and show source IDs. | Check explicit alias and decision patterns, scope candidates by entity, then interpret updates using source order and available markers. |
| Evidence budget | 1,024 evidence tokens within a 4,096-token Qwen context, with up to 120 output tokens for QA. | Same ceilings for QA. Whole-meeting summaries and structured minutes are separate workflows. |
| Answering | One Qwen3-4B Q4_K_M call on a fresh question. Parse answer lines and retain valid citation IDs. | Resolve supported explicit scoped facts directly when eligible. Ambiguous scoped questions use linked retrieval and the generator. Broad topic and general QA use the standard generator and citation parser. |
| Validation | Check that citation IDs are present in the delivered evidence. | Adds literal and entailment checks on relevant fallback routes and checks owner and deadline fields separately in structured minutes. |
| Caching | Persist the index and exact answers in SQLite. | Adds linked index data. Exact answer keys include the indexed transcript, system settings and question. |

The baseline was selected from a 24-configuration sweep. Validation measured evidence delivered inside the context budget, including all required fragments of a split turn. Both systems use the same pinned Qwen, BGE and MiniLM assets. The active config preserves the frozen baseline parameters. [Standard config](configs/baseline.json) · [MeetAI config](configs/meetai-current.json) · [Phase 1 tuning results](unnecessary-files/results/tuning.json)

## Request lifecycle

1. **Ingest the transcript.** `meetai/text.py` reads the text layer of PDFs with pypdf and decodes TXT and Markdown as text. It assigns one-based turn numbers and suffixes split fragments with IDs such as `T66.2`. The normalized text stored in the index retains speaker and chronology.
2. **Build or reuse the index.** `meetai/retrieval.py` keys the data by source bytes, settings, model assets and parser version. It builds chunks, BM25 statistics and normalized BGE vectors. MeetAI can also use the topic blocks and sparse links in `meetai/linked_index.py`. A tokenizer optimization grows a bounded prefix for long turns. It avoids re-tokenizing the entire unconsumed tail at every split. The API holds one index in memory. When an edited transcript arrives, MeetAI reuses a prior embedding batch only when every passage in it matches in text, order and count under the same asset ID. It parses the edited input and rebuilds the lexical index, turn IDs, topic blocks and links.
3. **Choose an evidence path.** `meetai/interface.py` dispatches QA through the selected configuration. `meetai/topic_qa.py` recognizes some summary-style questions by wording, preserves baseline fragments by ID and tries complete dialogue fragments from nearby and ranked chunks. `meetai/evidence_qa.py` handles explicit scoped decisions and their fallback. The linked fallback can expand once when there is an evidence gap.
4. **Return supported output.** A scoped decision can be read directly when the source supports it. Other routes can call the common local generator. Deliver only citation IDs inside the evidence bundle. Summary and minutes use topic-block representatives and model passes within their respective budgets. Minutes validate the JSON fields and attach evidence to text, owner and deadline.
5. **Present the result.** The CLI and `POST /analyze` use the same request logic. The local Streamlit app exposes the answer and original source evidence. Exact replay can return the prior validated QA response with zero model calls. Model startup and first ingestion still take time.

[Parser](meetai/text.py) · [Retrieval](meetai/retrieval.py) · [Routing](meetai/interface.py) · [Topic retrieval](meetai/topic_qa.py) · [Minutes](meetai/minutes.py) · [API](meetai/web.py)

## Project phases

| Phase | Delivered and measured |
| --- | --- |
| **1 · Baseline** | Built the pinned ingestion and QA pipeline, benchmark roster and six metrics. Tuned 24 retrieval configurations and scored the frozen model on a separate checkpoint roster. [Checkpoint](unnecessary-files/results/checkpoint.json) |
| **2 · MeetAI** | Added hierarchical retrieval, links, chronological handling, validation and summaries or minutes. Passed 13 functional checks on development inputs and examples. [Functional outputs](unnecessary-files/results/phase2-functional.json) |
| **3 · Comparison and ablation** | On 19 held-out questions, standard RAG scored 57.9% factual-unit F1. The Phase 3 MeetAI scored 40.4%. The same MeetAI predictions scored 55.4% with strict validation removed, implicating both retrieval and validation. [Ablations](results/reference/phase3/scores.json) |
| **4 · Audit and release** | The first Phase 4 candidate scored 57.7% against 42.8% across 35 questions, but lost accuracy on real non-attendance questions. The release restored standard open QA and retained scoped decisions. On a 14-question follow-up it scored 71.4% versus 52.4%. The ten controlled cases explain that gain. Both systems scored 0% on the four real topic questions in that follow-up. [Initial comparison](results/reference/phase4/scores.json) · [Release comparison](results/reference/phase4/release/scores.json) |
| **Follow-up · Performance and topic QA** | Reduced long-turn parsing work, corrected speaker labels in public-hearing transcripts and tested a budgeted evidence top-up on ten new real questions. Measured CPU, turns, tokens and outcomes on nine controlled scale and format cases. [Topic QA results](unnecessary-files/results/enhancements/) |

The tokenizer microbenchmark used one long speaker turn, the pinned Qwen tokenizer and the same fragment cap. At 29,840 normalized source tokens it fell from 15.53 s to 1.88 s wall time and from 15.52 to 1.85 CPU-s, with 209 fragments on each version. It measures splitting, excluding embedding, index storage and generation. In the parliamentary example the parser now preserves all 321 upstream turns. The earlier parser produced 269. Four other checked meetings produced exactly the same parsed turns before and after the fix. [Tokenizer profile](results/reference/enhancements/fragment-profile.json) · [Parser audit](unnecessary-files/results/enhancements/parser-audit.json)

## Datasets

| Source | Role and terms |
| --- | --- |
| **ELITR-Bench** | Official English meeting QA. The QA layer uses CC BY 4.0. The separately licensed ELITR Minuting Corpus supplies the original transcripts under CC BY-NC-SA 4.0. [QA](https://github.com/utter-project/ELITR-Bench) · [Transcripts](https://hdl.handle.net/11234/1-4692) |
| **QMSum** | Human topic questions, reference answers and annotated source spans. The current follow-up uses five official test meetings outside the earlier rosters. The repository declares MIT. The originating corpora have separate data terms. [Corpus](https://github.com/Yale-LILY/QMSum) · [Pinned follow-up inputs](configs/topic-audit-assets.json) |
| **MeetingBank** | Real agenda segments for ingestion, memory and a summary check. The dataset card declares CC BY-NC-SA 4.0. [Dataset](https://huggingface.co/datasets/huuuyeah/meetingbank) · [Project](https://meetingbank.github.io/) |
| **MeetAI-Stress** | Deterministic fixtures for revised decisions, distant aliases, unknown answers and very large transcripts. Inputs, gold evidence and scale tiers are generated by code. [Fixtures](bench/phase4_data.py) · [Scale generator](bench/phase3_scale.py) |

The repository keeps public measurements, reference outlines where allowed and review marks tied to output digests. Original corpus text stays outside the working tree. The research notes link to model licenses, upstream artifacts and the work that informed hybrid retrieval, hierarchical evidence and linking. [Source notes](unnecessary-files/SOURCES.md)

## Evaluation

| Primary metric | What it measures |
| --- | --- |
| **Factual-unit F1** | Mean per-question balance of predicted facts and matched reference facts. For gold questions with no answer, an abstention scores 1. |
| **Evidence recall** | Share of curated evidence requirements satisfied by the complete turns delivered to a route. A group may accept alternative sets of turns. Official QMSum span recall is reported separately. |
| **Unsupported-claim rate** | Share of asserted facts contradicted by or missing from the full transcript. Citation support checks whether the cited passage itself supports the claim. |
| **Fresh P95 latency** | Nearest-rank 95th percentile for a request with a loaded model and index and no answer-cache hit. Exact-cache P95 is separate. |
| **Ingestion throughput** | Normalized source tokens divided by fresh index construction wall time. |
| **Peak RAM** | Maximum resident memory for the benchmark process. It includes loaded models. |

The follow-up holds the transcript, roster, local model weights, thread cap, answer limit and QA evidence cap fixed for each pair. It measures process CPU seconds separately from wall seconds. A process using six cores for one second can accumulate about six CPU seconds. Evidence, prompt and completion tokens are separate counters. Transcript turns count utterances before fragmentation. A request using a direct answer still has delivered evidence and consumes no generator tokens. The dashboard lists per-question results and claims for the synthetic cases and digest-linked correctness for the real cases.

The follow-up topic roster has ten questions across five meetings. Its factual units and evidence groups were frozen before generation. One reviewer inspected distinct outputs with systems hidden and assessed the source and citation separately. The scale roster uses the same two question shapes at each tier. TXT, Markdown and text-layer PDF were compared at 20,019 source tokens. The longest fixture contains 20,000 speaker turns. [Frozen inputs](configs/enhancements-freeze.json) · [Benchmark code](bench/enhancements.py) · [Definitions](TECHNICAL_TERMS.md)

## Previous topic and scale comparison

| Fresh benchmark | Standard RAG | MeetAI |
| --- | ---: | ---: |
| Real topic factual-unit F1, 10 questions | 28.5% | 30.9% |
| Real topic curated evidence recall | 28.7% | 33.4% |
| Real topic official span recall | 16.1% | 22.8% |
| Real topic unsupported claims | 2/32 | 1/33 |
| Real topic median / P95 wall seconds | 20.24 / 25.26 | 25.39 / 27.34 |
| Real topic CPU seconds, 10 requests | 1,179.04 | 1,465.03 |
| Synthetic decisions fully correct, 18 questions each | 12/18 | 18/18 |
| Synthetic decision generation calls | 18 | 0 |
| Synthetic decision query CPU seconds, 18 requests | 1,901.45 | 0.052 |
| Synthetic ingestion CPU seconds, 9 inputs | 517.00 | 522.65 |
| Synthetic peak process RAM | 5.40 GiB | 5.51 GiB |

The real-topic route traded about five seconds of median latency for a small answer F1 gain and wider evidence coverage on this cohort. It used 1,015.6 evidence tokens on average, versus 785.7 for standard RAG. Both called the same model on all ten real questions. The synthetic speedup comes from answering explicit decisions directly after indexing. At 20,000 turns, standard RAG named the former owner and the revised date. MeetAI cited the revised owner and date. The 20,019-token format variants returned identical answers and delivered evidence IDs within each system. [Dashboard](dashboard.html) · [Raw scores](results/reference/enhancements/scores.json)

The corrected speaker parser changed one meeting. Its two questions were remeasured under both systems using the corrected input mapping. The other four pairs were retained after verifying exact normal and timestamp-aware parser equality with the upstream turns. CPU timing compares the paired workload on one host. The ten real topic questions share only five meetings, so the observed F1 change is descriptive.

## Reingestion and response measurement

| Operation | Timed work |
| --- | --- |
| **First ingestion** | From transcript bytes and an empty SQLite database to a complete index, with model startup timed separately. |
| **Same bytes, SQLite reload** | Content hash, read saved fragments and embeddings, then reconstruct the searchable index structures. |
| **Same bytes, memory reuse** | Content hash and reuse of the process's most recent index. Cached inference uses a separate answer key. |
| **Edited reingestion** | Re-parse and index the transcript after ten new turns. MeetAI skips BGE inference for identical batches from the preceding index. Standard RAG embeds every chunk in the edited source. |
| **Fresh query to result** | Answer-cache miss on a loaded index, from retrieval or direct decision lookup through citation attachment and the ready-to-serialize public answer. |
| **Exact query replay** | Same question against the same transcript and settings. It reads the validated answer from SQLite and attaches the cited source fragments. |

The runner records wall time, CPU work across all threads, resident RAM at operation return and the process high-water mark. Turns/s is source utterances divided by the stage's wall time. For unchanged files it describes index reopening. For edited files it describes the effective whole-transcript rate, with reused and computed chunks counted separately. HTTP upload and browser latency are outside these measurements. [Stage measurements](results/performance/) · [Dashboard](dashboard.html) · [Recording](meetai-dashboard.mp4)

The replay reuses the 14-question release roster, the separate ten real-topic questions and the 18 controlled scale questions. The hosted CPU differs from the earlier checkpoint. Compare current systems on the same host. Batch reuse is most effective for appends and edits that leave the other batches intact. It requires a previous index in the running service. An edit that shifts the chunk boundaries throughout a transcript can require a full embedding pass. A four-question development trial shortened the topic evidence and prompt. It preserved aggregate evidence recall, but omitted reference points and copied dialogue in some answers, so the released topic route stayed in place. [Development trial](results/performance/topic-pilot.json)

## Latest replay results

| Cohort and metric | Standard RAG | MeetAI |
| --- | ---: | ---: |
| Follow-up F1, 14 questions | 52.4% | 73.5% |
| Follow-up evidence recall | 45.8% | 70.8% |
| Follow-up fresh median | 22.43 s | 10.28 ms |
| Follow-up fresh P95 | 31.07 s | 35.47 s |
| Real-topic F1, 10 questions | 22.9% | 35.7% |
| Real-topic evidence recall | 28.7% | 33.4% |
| Real-topic fresh median | 28.39 s | 36.29 s |
| Real-topic fresh P95 | 34.06 s | 39.89 s |
| Real-topic unsupported claims | 2/26 | 6/38 |
| Fully correct controlled decisions, 18 questions | 12/18 | 18/18 |
| Controlled decision fresh median | 23.23 s | 1.62 ms |
| Controlled decision fresh P95 | 32.94 s | 15.28 ms |
| Controlled decision query CPU work | 2,467.73 CPU-s | 0.0468 CPU-s |
| Peak process RAM during scale replay | 5.13 GiB | 5.59 GiB |

Both systems made ten generator calls on the topic questions. Its packed evidence averaged 1,013 tokens versus 788 for Standard RAG. The topic route recovered more reference facts on this cohort, at higher latency and with more unsupported statements. The follow-up and topic replays ran on an AMD EPYC 7763. The scale and format replay ran on an AMD EPYC 9V74. Both hosts exposed 9 logical CPUs and 9.73 GiB of total RAM. Each run used six model threads and zero GPU offload. The earlier host produced some different generated answers. The reingestion optimization preserves model identity and the retrieval and answer rules. [Current scores and stage profiles](results/performance/)

On the 503,752-token, 20,000-turn fixture, the measured wall times were as follows.

| Index operation | Standard RAG | MeetAI |
| --- | ---: | ---: |
| First ingestion | 56.92 s at 351.4 turns/s | 54.02 s at 370.3 turns/s |
| Unchanged SQLite reopen | 316.49 ms | 276.88 ms |
| Unchanged memory reopen | 1.66 ms | 1.72 ms |
| Reingestion after appending ten turns | 54.86 s at 364.8 turns/s | 14.27 s at 1,401.8 turns/s |
| CPU work for that append | 179.17 CPU-s | 14.47 CPU-s |

MeetAI reused 4,160 of 4,167 embedding chunks in that append. Across the 18 scale queries, MeetAI took the direct cited decision route with no model generation. A generator call remained necessary for all ten real-topic questions. [Measured stage profiles](results/performance/scale-meetai.json) · [Side-by-side dashboard](dashboard.html)

## Reproduce and verify

Start with [the installation instructions](README.md#install-and-run). The checked-in measurements can be scored without downloading model weights or generating answers again.

```bash
.venv/bin/python -m bench.performance_score
python3 scripts/render_dashboard.py --check
```

Use a separate checkout to regenerate benchmark results on a different host. Keep the committed scores, reviews and profiles for comparison. The runner records the host and frozen input fingerprint, saves completed transcripts and resumes after an interruption on the matching host. Move the six `results/performance/{followup,topics,scale}-{baseline,meetai}.json` run files out of the way in that checkout before a new measurement. Output digests that change require a fresh review. Update `results/performance/hardware.json` with the recording host's `MemTotal` when replaying on a different machine.

```bash
.venv/bin/python -m bench.performance --hydrate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
for workload in followup topics scale; do
  for system in baseline meetai; do
    .venv/bin/python -m bench.performance --scope "$workload" --system "$system"
  done
done
```

Use the original checkpoint for a historical replay. Those commits preserve the model references, file paths and fingerprints used in each phase. Current scoring and dashboard generation use the earlier summary scores and claim reviews under `results/reference/`. [Benchmark records](results/README.md) · [Archived runs and original commits](unnecessary-files/README.md)

## Applications and limitations

| If this happens | Behavior and scope |
| --- | --- |
| **Missing answer or ambiguous final decision** | The scoped path requires explicit support or falls back to retrieval and generation. It can abstain. A wrong but plausible answer is still possible on the generator path. |
| **Topic spread throughout a long meeting** | Evidence is limited by ranking and the token budget. Neighbor expansion helps some requests and can add competing facts. A short answer can omit reference units. |
| **One very long turn** | The optimized splitter keeps speaker and turn number on fragments. Full-turn recall demands all fragments, which a large turn may exceed within a QA context. |
| **Scanned PDF, audio, video or multiple meetings** | Supply a text transcript for one meeting. The app does not run OCR, speech recognition or cross-meeting search. PDF layout and reading order affect parsing. |
| **Mixed language or irregular labels** | The pinned models and test rosters target English. The parser recognizes common speaker formats. Unusual text layouts and transcription errors can merge or misattribute dialogue. |
| **Private deployment and concurrency** | The self-hosted UI is local. SQLite persists transcript evidence and answers on that machine. The service serializes access to a shared model. Shared multi-user access, retention policies and enterprise isolation require separate controls. |
| **Production performance claims** | Timings come from the recorded hosted CPU, and the real follow-up is small. Scale decisions are templated. These measurements establish the tested behaviors and costs without projecting accuracy or latency to every meeting. |

For fault scenarios and answers you can use in an interview, see [INTERVIEW.md](INTERVIEW.md). Implementation-level metric and retrieval definitions are in [TECHNICAL_TERMS.md](TECHNICAL_TERMS.md).
