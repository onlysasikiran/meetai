# MeetAI

MeetAI answers questions, summarizes meetings and extracts cited actions, owners and deadlines from an English PDF, Markdown or TXT transcript. The models run locally on CPU without an API key. The app uses FastAPI and Streamlit.

## Problem statement

A meeting can assign an owner, change the deadline and refer to the same project by its internal name. Relevance search can surface the original decision, the update and a similarly named project. Users need the current answer with citations that show how the facts fit together.

## Phase 4 results

The shipped MeetAI scored 71.4% F1 versus 52.4% for standard RAG on 14 follow-up questions. The four new QMSum cases received identical answers and evidence. Both systems missed the scored reference facts on those cases. The improvement came from the ten controlled questions on owners, deadlines, aliases and unknowns.

| Shipped release | Standard RAG | MeetAI |
| --- | ---: | ---: |
| Factual-unit F1 | 52.4% | 71.4% |
| Evidence recall | 45.8% | 66.7% |
| Unsupported claims | 1/21 (4.8%) | 1/19 (5.3%) |
| Fresh query median / P95 | 16.02 s / 23.41 s | 0.01 s / 22.50 s |
| Ingestion throughput | 6,829 tokens/s | 7,321 tokens/s |
| Peak process RAM | 4.90 GiB | 5.11 GiB |

The earlier 35-question comparison improved from 42.8% to 57.7% F1. It exposed an accuracy loss on real questions outside attendance, so the shipped release preserves the standard open-question path. [Phase report](PHASE_REPORT.md) · [Release results](results/phase4/release/scores.json) · [Full benchmark](results/phase4/scores.json)

## How it works

| Request | Evidence path |
| --- | --- |
| Open question or topic summary | Combine BGE embeddings and BM25, rerank 12 candidates with MiniLM, and preserve adjacent dialogue through parent passages. Use the standard generator prompt and validate citation IDs. |
| Revised owner, deadline or distant alias | Use the linked turn index to locate scoped evidence and put updates in source order. Explicit decisions answer directly with source IDs. Ambiguous cases go through linked retrieval and grounded generation. |
| Attendance | Use documented speaker turns. |
| Whole-meeting summary and minutes | Consolidate evidence across topic blocks. Extract cited actions, decisions, commitments, open issues and follow-ups. |

The standard RAG remains available for direct comparison. [Phase report](PHASE_REPORT.md) · [Benchmark protocol](BENCHMARK.md) · [Technical audit](AUDIT.md)

## Run locally

Use Linux x86-64, Python 3.12 with venv support, a C++ compiler and about 3 GB of disk for the model files. Setup verifies the download hashes. Inference runs offline.

```bash
bash scripts/start.sh
```

The app opens on `http://127.0.0.1:8501`. Upload a transcript, choose a task and open **Source evidence** to see the cited turns. The local API documentation is on `http://127.0.0.1:8000/docs`. The app stores its index and exact answers in the local SQLite cache.

### Docker

```bash
docker compose build
docker compose run --rm api python scripts/assets.py --group models
docker compose up
```

The app uses the same local port and keeps model files and its cache in named volumes. Use a PDF with a text layer. Scanned images require OCR before upload.

### CLI

```bash
.venv/bin/python -m meetai examples/launch.pdf --system meetai --ask "Who is the current launch owner?" --trace
.venv/bin/python -m meetai examples/riverside.txt --system meetai --summary
.venv/bin/python -m meetai examples/riverside.txt --extract
```

## Datasets and benchmark records

| Dataset | Use | Source |
| --- | --- | --- |
| ELITR-Bench | Official English meeting QA | [QA and license](https://github.com/utter-project/ELITR-Bench) · [Original transcripts](https://hdl.handle.net/11234/1-4692) |
| QMSum | Topic-specific summaries and source spans | [Corpus and annotations](https://github.com/Yale-LILY/QMSum) |
| MeetingBank | Real agenda segments for ingestion time and memory profiling | [Dataset](https://huggingface.co/datasets/huuuyeah/meetingbank) · [Project](https://meetingbank.github.io/) |
| MeetAI-Stress | Controlled revisions, similar names, aliases, unknown answers and large transcripts | [Phase 4 fixtures](bench/phase4_data.py) · [Scale generator](bench/phase3_scale.py) |

[Saved Phase 4 checkpoints](results/phase4/checkpoints) · [Benchmarks and six metrics](BENCHMARK.md) · [Sources and licenses](SOURCES.md)
