# MeetAI

**Problem.** Meeting decisions change as people talk. Standard retrieval can surface the first proposed owner or deadline and miss the later decision. MeetAI follows the speaker turns, links project aliases and cites the turns that establish the current answer. It also summarizes meetings and extracts action items from TXT, Markdown and text-layer PDF.

**How it scales.** MeetAI indexes each transcript in SQLite, retrieves at most 1,024 evidence tokens for a QA request and reuses unchanged embedding batches after edits. The largest measured input had **20,000 turns and 503,752 source tokens** on a CPU-only host. Scaling across meetings would use separate meeting indexes and background ingestion workers. Concurrent-user throughput remains unmeasured. [Scale results](#results-by-transcript-turns)

[Install and run](#install-and-run) · [Benchmark datasets](#benchmark-datasets) · [Watch the dashboard](#watch-the-dashboard)

## Standard RAG and MeetAI components

| Layer | Standard RAG | MeetAI |
| --- | --- | --- |
| Ingestion | Speaker turns, citation IDs and 160-token search chunks with adjacent parent passages | Same parser and chunks, plus topic blocks, a linked turn index and an entity map |
| Retrieval | BM25 and BGE-small embeddings, reciprocal rank fusion and a MiniLM cross-encoder that reranks 12 candidates | Same hybrid search, plus chronological evidence, alias links and nearby context for recognized topic questions |
| Answering | Qwen3-4B Q4_K_M generates each fresh answer from up to 1,024 evidence tokens | Returns directly supported decisions with citations. Other questions use generation and applicable grounding checks. |
| Index and cache | SQLite index and exact-answer cache, plus an in-memory reopen of the latest index | Same caches, plus reuse of identical embedding batches after a transcript edit |
| Meeting outputs | Cited QA and summaries | Cited QA, summaries and structured minutes with separately supported owners and deadlines |

Both use the same Qwen, BGE and MiniLM weights and the same QA evidence cap. [Standard RAG config](configs/baseline.json) · [MeetAI config](configs/meetai-current.json)

## Benchmark datasets

| Source | What MeetAI tested | Exact inputs |
| --- | --- | --- |
| [QMSum](https://github.com/Yale-LILY/QMSum) | Latest replay. Four selected real questions in the mixed follow-up and ten separate topic questions from five meetings. | [Follow-up manifest](configs/phase4-release-assets.json) · [Topic manifest](configs/topic-audit-assets.json) |
| [MeetAI-Stress](bench/phase4_data.py) | Latest replay. Ten generated decision questions in the mixed follow-up and 18 controlled questions across nine scale and format inputs. Includes changed owners and deadlines, distant aliases and TXT, Markdown and PDF parity. | [Follow-up generator](bench/phase4_release.py) · [Scale generator](bench/phase3_scale.py) · [Scale runs](results/performance/README.md) |
| [ELITR-Bench](https://github.com/utter-project/ELITR-Bench) and [ELITR Minuting Corpus](https://hdl.handle.net/11234/1-4692) | Earlier phases. Selected human meeting questions and the source turns for checking answer correctness and evidence. | [Earlier rosters](unnecessary-files/BENCHMARK.md#what-is-being-measured) |
| [MeetingBank](https://huggingface.co/datasets/huuuyeah/meetingbank) | Earlier phases. Real city-council agenda segments for ingestion, memory and a summary check. | [Earlier rosters](unnecessary-files/BENCHMARK.md#what-is-being-measured) · [Dataset project](https://meetingbank.github.io/) |

The replay compares both systems on the same 42 questions. Counts describe the selected workloads. [Dataset terms and assessment protocol](DOCUMENTATION.md#datasets) · [Measurements and reproduction](results/performance/README.md)

## Install and run

### Docker

1. On Linux, install Docker Engine, Buildx and the Compose plugin using Docker's package repository. With an existing Engine installation, install the Compose plugin separately if needed. [Ubuntu Engine install](https://docs.docker.com/engine/install/ubuntu/) · [Compose plugin install](https://docs.docker.com/compose/install/linux/)
2. On Windows or macOS, install and start Docker Desktop. Compose is included. [Docker Desktop install](https://docs.docker.com/desktop/setup/install/)
3. Check Docker and Compose, then clone and start MeetAI.

<details>
<summary>Ubuntu terminal installation</summary>

Set up Docker's package repository for your Ubuntu release and install the engine and plugins. [Docker Engine instructions](https://docs.docker.com/engine/install/ubuntu/#install-using-the-apt-repository)

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -d -m 0755 /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod 0644 /etc/apt/keyrings/docker.asc
. /etc/os-release
printf '%s\n' 'Types: deb' 'URIs: https://download.docker.com/linux/ubuntu' \
  "Suites: ${UBUNTU_CODENAME:-$VERSION_CODENAME}" 'Components: stable' \
  "Architectures: $(dpkg --print-architecture)" 'Signed-By: /etc/apt/keyrings/docker.asc' \
  | sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

</details>

```bash
docker version
docker compose version
git clone https://github.com/onlysasikiran/meetai.git
cd meetai
docker compose build
docker compose run --rm api python scripts/assets.py --group models
docker compose up -d
```

Open [the app](http://127.0.0.1:8501). The one-time setup downloads and verifies the pinned model files into a named volume. The API runs inside the Compose network. To check or stop the services while keeping the models and index cache, use the following commands.

```bash
docker compose ps
docker compose logs --tail 100 api ui
docker compose down
```

### Native Linux

Use Linux x86-64, Python 3.12 with venv, a C++ compiler with CMake support and about 3 GB of disk for the model files.

```bash
git clone https://github.com/onlysasikiran/meetai.git
cd meetai
bash scripts/start.sh
```

Open [the app](http://127.0.0.1:8501), upload a transcript and expand **Source evidence** to inspect citations. The API documentation is at [port 8000](http://127.0.0.1:8000/docs).

<details>
<summary>Command-line examples</summary>

```bash
.venv/bin/python -m meetai examples/launch.pdf --system meetai --ask "Who is the current launch owner?" --trace
.venv/bin/python -m meetai examples/riverside.txt --system meetai --summary
.venv/bin/python -m meetai examples/riverside.txt --extract
```

Use `--system baseline` to run Standard RAG for the same question.

</details>

## What makes MeetAI faster

- **Direct answers for explicit decisions.** MeetAI resolves supported owners, deadlines and release gates against ordered speaker turns and their linked aliases. It returns the supporting citations without a Qwen call. On the 18 controlled questions, Standard RAG made 18 generation calls and MeetAI made zero. The fresh median dropped from **23.23 s to 1.62 ms** (about **14,317×**), and fully correct answers rose from **12/18 to 18/18**.
- **Reuse after an edit.** MeetAI re-embeds changed chunks and reuses batches whose text and order match. It still rebuilds turn IDs and links from the updated transcript. After ten new turns on the 20,000-turn input, it reused **4,160 of 4,167 chunks**. Wall time dropped from **54.86 s to 14.27 s** (**3.84×** speedup, **40.58 s** saved), and CPU work dropped from **179.17 to 14.47 CPU-s**.

| Replay metric | Standard RAG | MeetAI |
| --- | ---: | ---: |
| Mixed follow-up, 14 questions · F1 / evidence recall | 52.4% / 45.8% | **73.5% / 70.8%** |
| Mixed follow-up · fresh median / P95 | 22.43 s / **31.07 s** | **10.28 ms** / 35.47 s |
| Real topic questions, 10 questions · F1 / evidence recall | 22.9% / 28.7% | **35.7% / 33.4%** |
| Real topic questions · fresh median / P95 | **28.39 s / 34.06 s** | 36.29 s / 39.89 s |
| Scale run · peak process RAM | **5.13 GiB** | 5.59 GiB |

**Trade-offs.** MeetAI's mixed-cohort median was about **2,181×** faster, while P95 was **4.40 s slower**. Every real-topic question still used Qwen. MeetAI packed more evidence and recovered more facts, with a **7.90 s slower** median and **6/38 unsupported claims**, versus **2/26** for Standard RAG. MeetAI used **0.46 GiB** more peak RAM in the scale run. First-ingestion speed varied by input, and edit speed depends on how many embedding batches remain reusable. All fresh query times start after the index is ready. [Measured scores](results/performance/scores.json)

## Benchmark hardware

| Workload | Exact CPU model | Logical CPUs available / threads used | Total host RAM | GPU / HPU used |
| --- | --- | ---: | ---: | --- |
| Mixed follow-up and real-topic questions | AMD EPYC 7763 64-Core Processor | 9 / 6 | 9.73 GiB | None |
| Scale and format checks | AMD EPYC 9V74 80-Core Processor | 9 / 6 | 9.73 GiB | None |

Each pair ran on the same host. Qwen offloaded zero layers to a GPU and the ONNX models used the CPU provider. Host RAM is capacity. Peak process RAM above is measured usage. [Hardware record](results/performance/hardware.json)

## Watch the dashboard

https://github.com/user-attachments/assets/478798f6-54d2-4c02-be52-0cd7953f5156

[Open the updated dashboard](dashboard.html) · [Download or play the dashboard MP4](meetai-dashboard.mp4)

## Architecture

```mermaid
flowchart TD
    A["PDF, Markdown or TXT"] --> B["Parse speaker turns and build a local index"]
    B --> C{"Task"}
    C --> D["QA: hybrid retrieval and reranking"]
    C --> E["Summary or structured minutes"]
    D --> F["MeetAI: scoped decisions or topic evidence"]
    E --> G["Cited result"]
    F --> G
    D -->|Standard RAG| G
```

## Additional links

| Resource | What it contains |
| --- | --- |
| [Full documentation and datasets](DOCUMENTATION.md) | Pipeline, dataset sources, benchmark design, results and limitations |
| [Results dashboard](dashboard.html) | Side-by-side quality, latency, CPU, RAM, tokens, turns and case-level evidence. Bold red marks the better value. |
| [Dashboard recording](meetai-dashboard.mp4) | Updated scrolling video of the dashboard, including the red metric highlights |
| [Interview questions](INTERVIEW.md) | Basic, intermediate and hard questions covering design choices, failures and trade-offs |
| [Technical terms](TECHNICAL_TERMS.md) | Metric definitions and where each technique is implemented |

## Project structure

```text
meetai/
|-- meetai/              # RAG, transcript parsing, CLI and API
|-- bench/               # Dataset loaders, timing and scoring
|-- configs/             # Pinned systems, model assets and test rosters
|-- tests/               # Regression and model-backed tests
|-- examples/            # Sample TXT, Markdown and PDF inputs
|-- scripts/             # Installation, asset download and dashboard build
|-- results/
|   |-- performance/     # Latest paired runs and verification
|   `-- reference/       # Earlier scores and reviews used by the report
`-- unnecessary-files/   # Archived reports, batches and replay tools
```

[Current benchmark records](results/README.md) · [Archive index](unnecessary-files/README.md)

<details>
<summary>Full tree with all 343 tracked files</summary>

```text
meetai/
|-- .github/
|   `-- workflows/
|       |-- phase3.yml  # Runs and publishes Phase 3 benchmark checkpoints
|       `-- phase4.yml  # Runs Phase 4 measurements and delivery checks
|-- bench/
|   |-- __init__.py  # Benchmark package marker
|   |-- data.py  # Resolves stable transcript IDs and ground truth
|   |-- enhancements.py  # Earlier real-topic and scale measurement harness
|   |-- metrics.py  # Shared correctness, evidence recall and latency calculations
|   |-- performance.py  # Measures paired QA and each indexing stage
|   |-- performance_score.py  # Scores and verifies the latest paired runs
|   |-- phase2_smoke.py  # Real-model Phase 2 functional acceptance checks
|   |-- phase3_checkpoint.py  # Runs, saves and gathers complete Phase 3 batches
|   |-- phase3_data.py  # Held-out meeting sources and synthetic ground truth
|   |-- phase3_dev.py  # Development-only retrieval and ablation sweeps
|   |-- phase3_probe.py  # Four-question comparison of generation variants
|   |-- phase3_restore.py  # Restores encrypted Phase 3 review packets
|   |-- phase3_run.py  # Measures cold builds, cold queries and exact replay
|   |-- phase3_scale.py  # Tests large inputs, turn counts and format parity
|   |-- phase3_score.py  # Computes scores and meeting-cluster intervals
|   |-- phase3_verify.py  # Checks frozen inputs, cache runs and scale invariants
|   |-- phase4.py  # Runs and restores paired Phase 4 measurements
|   |-- phase4_acceptance.py  # Tests the real API, UI and all three input formats
|   |-- phase4_data.py  # Defines the Phase 4 meetings and stress cases
|   |-- phase4_dev.py  # Compares alternative contexts for open questions
|   |-- phase4_release.py  # Measures released QA routing and verifies parity
|   |-- phase4_score.py  # Verifies and scores saved Phase 4 batches
|   |-- run.py  # Executes the Phase 1 baseline benchmark
|   |-- score.py  # Scores the Phase 1 checkpoint with reviewed claims
|   |-- stress.py  # Generates meetings with revisions and distractor evidence
|   |-- tune.py  # Sweeps Standard RAG retrieval settings
|   `-- verify.py  # Rebuilds and verifies the original scored evidence
|-- configs/
|   |-- assets.json  # Pinned source URLs and hashes for baseline assets
|   |-- baseline.json  # Frozen Standard RAG settings
|   |-- enhancements-freeze.json  # Frozen inputs to the earlier topic and scale audit
|   |-- enhancements-parser-correction.json  # Records the speaker-label correction and rerun scope
|   |-- meetai-assets.json  # Asset manifest for MeetAI models
|   |-- meetai-current.json  # Active MeetAI routing, limits and embedding reuse settings
|   |-- meetai-final.json  # Frozen Phase 4 final settings
|   |-- meetai-phase2.json  # Frozen Phase 2 functional configuration
|   |-- meetai.json  # Phase 3 linked retrieval settings
|   |-- phase3-assets.json  # Pinned Phase 3 datasets
|   |-- phase3-freeze.json  # Frozen Phase 3 input fingerprints
|   |-- phase3-gold.json  # Phase 3 reference facts and source evidence spans
|   |-- phase3-harness-correction.json  # Records the Phase 3 harness correction
|   |-- phase3-protocol.json  # Phase 3 workload and experiment protocol
|   |-- phase3-review-public.pem  # Public certificate for encrypting review packets
|   |-- phase4-assets.json  # Pinned Phase 4 datasets
|   |-- phase4-freeze.json  # Frozen Phase 4 input fingerprints
|   |-- phase4-gold.json  # Phase 4 reference facts and evidence spans
|   |-- phase4-protocol.json  # Phase 4 experiment protocol
|   |-- phase4-release-assets.json  # Sources and hashes for the release replay
|   |-- phase4-release-gold.json  # Reference answers for the release replay
|   |-- protocol.json  # Original frozen baseline scoring protocol
|   |-- topic-audit-assets.json  # Pinned QMSum assets for the real-topic audit
|   `-- topic-audit-gold.json  # Reference facts and evidence for the real-topic audit
|-- examples/
|   |-- launch.md  # Sample launch handover in Markdown
|   |-- launch.pdf  # Sample launch handover as a text-layer PDF
|   |-- launch.txt  # Sample launch handover in plain text
|   `-- riverside.txt  # Sample Riverside meeting with decisions and follow-ups
|-- meetai/
|   |-- __init__.py  # MeetAI package marker
|   |-- __main__.py  # Command-line entry point
|   |-- evidence_qa.py  # Cited direct decisions and scoped fallback
|   |-- grounding.py  # Checks claims against evidence and model entailment
|   |-- interface.py  # Selects the QA route and formats public responses
|   |-- linked_index.py  # Builds topic blocks and linked evidence
|   |-- linked_retrieval.py  # Retrieves connected turns for scoped questions
|   |-- minutes.py  # Generates summaries and grounded structured minutes
|   |-- models.py  # Loads Qwen, embeddings, reranker and grounding models
|   |-- pipeline.py  # Runs shared QA, summarization and validation
|   |-- retrieval.py  # Hybrid retrieval, SQLite cache and incremental embedding reuse
|   |-- text.py  # Parses transcripts and assigns speaker turn IDs
|   |-- topic_qa.py  # Adds neighboring evidence for broad topic questions
|   `-- web.py  # FastAPI upload and analysis endpoints
|-- results/
|   |-- performance/
|   |   |-- followup-baseline.json  # Standard RAG mixed-cohort measurements
|   |   |-- followup-meetai.json  # MeetAI mixed-cohort measurements
|   |   |-- followup-review.cms  # Encrypted review material for mixed-cohort cases
|   |   |-- hardware.json  # CPU model, thread cap, RAM capacity and accelerator use
|   |   |-- README.md  # Guide to the latest benchmark records
|   |   |-- reviews.json  # Digest-linked answer review for the latest replay
|   |   |-- scale-baseline.json  # Standard RAG scale, format and ingestion timings
|   |   |-- scale-meetai.json  # MeetAI scale, format and ingestion timings
|   |   |-- scale-reviews.json  # Correctness review of latest scale answers
|   |   |-- scores.json  # Latest combined quality, timing, CPU and RAM results
|   |   |-- topic-pilot.json  # Development test of a shorter topic prompt
|   |   |-- topics-baseline-review.cms  # Encrypted Standard RAG topic review packet
|   |   |-- topics-baseline.json  # Latest Standard RAG topic measurements
|   |   |-- topics-meetai-review.cms  # Encrypted MeetAI topic review packet
|   |   |-- topics-meetai.json  # Latest MeetAI topic measurements
|   |   `-- verification.json  # Earlier clean-checkout and embedding equality checks
|   |-- reference/
|   |   |-- enhancements/
|   |   |   |-- fragment-profile.json  # Long-turn tokenizer timing before and after optimization
|   |   |   |-- scale-reviews.json  # Reviewed outcomes for the earlier scale cases
|   |   |   |-- scores.json  # Aggregated scores for the earlier enhancements
|   |   |   `-- topic-reviews.json  # Reviewed outcomes for the earlier topic cases
|   |   |-- phase3/
|   |   |   `-- scores.json  # Phase 3 aggregate scores, intervals and ablations
|   |   `-- phase4/
|   |       |-- release/
|   |       |   |-- reviews.json  # Digest-linked release predictions and claim grades
|   |       |   `-- scores.json  # Original Phase 4 release replay scores
|   |       `-- scores.json  # Initial Phase 4 aggregate results and paired intervals
|   `-- README.md  # Index of current, reference and archived benchmark records
|-- scripts/
|   |-- assets.py  # Downloads and verifies pinned assets
|   |-- dashboard_template.html  # Static dashboard layout and styles
|   |-- publish_phase3_batch.sh  # Publishes a verified Phase 3 batch
|   |-- publish_phase4_batch.sh  # Publishes a verified Phase 4 batch
|   |-- render_dashboard.py  # Renders the dashboard from saved measurements
|   |-- setup.sh  # Installs dependencies and fetches verified assets
|   `-- start.sh  # Starts the local API and Streamlit UI
|-- tests/
|   |-- test_baseline.py  # Tests parsing, Standard RAG and real-format parity
|   |-- test_efficiency.py  # Tests long-turn splitting and incremental reingestion
|   |-- test_linked.py  # Tests linked retrieval, cache and evidence QA
|   |-- test_phase3.py  # Tests Phase 3 inputs, metrics and scale behavior
|   `-- test_phase4.py  # Tests direct answers and the local application
|-- unnecessary-files/
|   |-- configs/
|   |   |-- meetai-release.json  # Frozen release QA configuration
|   |   `-- phase4-release-freeze.json  # Frozen inputs to the release replay
|   |-- results/
|   |   |-- enhancements/
|   |   |   |-- parser-audit.json  # Audit of speaker labels and citation IDs
|   |   |   |-- README.md  # Guide to the earlier topic and scale runs
|   |   |   |-- scale-baseline.json  # Earlier Standard RAG large-transcript measurements
|   |   |   |-- scale-meetai.json  # Earlier MeetAI large-transcript measurements
|   |   |   |-- topic-baseline.json  # Earlier Standard RAG topic QA measurements
|   |   |   |-- topic-meetai.json  # Earlier MeetAI topic QA measurements
|   |   |   |-- topic-review.cms  # Encrypted review material for the earlier topic cases
|   |   |   `-- verification.json  # Earlier enhancement verification report
|   |   |-- phase3/
|   |   |   |-- checkpoints/
|   |   |   |   |-- bank/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for bank
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for bank
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for bank
|   |   |   |   |-- Bed003/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for Bed003
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for Bed003
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for Bed003
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for Bed003
|   |   |   |   |-- Bmr006/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for Bmr006
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for Bmr006
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for Bmr006
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for Bmr006
|   |   |   |   |-- ES2004a/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for ES2004a
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for ES2004a
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for ES2004a
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for ES2004a
|   |   |   |   |-- meeting_en_test2_001/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for meeting_en_test2_001
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for meeting_en_test2_001
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for meeting_en_test2_001
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for meeting_en_test2_001
|   |   |   |   |-- meeting_en_test2_002/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for meeting_en_test2_002
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for meeting_en_test2_002
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for meeting_en_test2_002
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for meeting_en_test2_002
|   |   |   |   |-- meeting_en_test2_003/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for meeting_en_test2_003
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for meeting_en_test2_003
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for meeting_en_test2_003
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for meeting_en_test2_003
|   |   |   |   |-- probe/
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for probe
|   |   |   |   |   |-- probe.json  # Variant comparison on the development probe for probe
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for probe
|   |   |   |   |-- size-100000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-100000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-100000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-100000
|   |   |   |   |-- size-20000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-20000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-20000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-20000
|   |   |   |   |-- size-250000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-250000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-250000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-250000
|   |   |   |   |-- size-5000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-5000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-5000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-5000
|   |   |   |   |-- size-50000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-50000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-50000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-50000
|   |   |   |   |-- size-500000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-500000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-500000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-500000
|   |   |   |   |-- size-turns/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for size-turns
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for size-turns
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for size-turns
|   |   |   |   |-- test-s24911/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for test-s24911
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for test-s24911
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for test-s24911
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for test-s24911
|   |   |   |   |-- test-s81037/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for test-s81037
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for test-s81037
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for test-s81037
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for test-s81037
|   |   |   |   |-- tests/
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for tests
|   |   |   |   |   `-- pytest.txt  # Pytest console output for tests
|   |   |   |   `-- README.md  # Guide to resumable Phase 3 batches
|   |   |   |-- baseline-amd-reference.json  # Phase 3 Standard RAG remeasurement on AMD
|   |   |   |-- baseline.json  # Phase 3 Standard RAG held-out measurements
|   |   |   |-- batch-index.json  # Index of Phase 3 batches and checkpoints
|   |   |   |-- dev.json  # Phase 3 development scores and winner selection
|   |   |   |-- environment.json  # Phase 3 CPU, memory and runtime details
|   |   |   |-- meetai.json  # Phase 3 MeetAI held-out measurements
|   |   |   |-- probe.json  # Phase 3 development generation probe results
|   |   |   |-- reviews.json  # Digest-linked Phase 3 correctness reviews
|   |   |   |-- scale-baseline.json  # Phase 3 Standard RAG scale and format results
|   |   |   |-- scale-meetai.json  # Phase 3 MeetAI scale and format results
|   |   |   `-- verification.json  # Phase 3 source, cache and scale verification
|   |   |-- phase4/
|   |   |   |-- checkpoints/
|   |   |   |   |-- audit/
|   |   |   |   |   |-- container.txt  # Docker and image startup checks for audit
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for audit
|   |   |   |   |   |-- interface.json  # Interface smoke and format parity results for audit
|   |   |   |   |   `-- pytest.txt  # Pytest console output for audit
|   |   |   |   |-- bank/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for bank
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for bank
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for bank
|   |   |   |   |-- Bed008/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for Bed008
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for Bed008
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for Bed008
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for Bed008
|   |   |   |   |-- Bmr014/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for Bmr014
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for Bmr014
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for Bmr014
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for Bmr014
|   |   |   |   |-- Bro004/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for Bro004
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for Bro004
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for Bro004
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for Bro004
|   |   |   |   |-- el-004/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for el-004
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for el-004
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for el-004
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for el-004
|   |   |   |   |-- el-005/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for el-005
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for el-005
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for el-005
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for el-005
|   |   |   |   |-- el-006/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for el-006
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for el-006
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for el-006
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for el-006
|   |   |   |   |-- el-007/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for el-007
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for el-007
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for el-007
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for el-007
|   |   |   |   |-- el-008/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for el-008
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for el-008
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for el-008
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for el-008
|   |   |   |   |-- ES2011a/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for ES2011a
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for ES2011a
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for ES2011a
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for ES2011a
|   |   |   |   |-- fresh-273211/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for fresh-273211
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for fresh-273211
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for fresh-273211
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for fresh-273211
|   |   |   |   |-- fresh-314159/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for fresh-314159
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for fresh-314159
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for fresh-314159
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for fresh-314159
|   |   |   |   |-- fresh-90733/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for fresh-90733
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for fresh-90733
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for fresh-90733
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for fresh-90733
|   |   |   |   |-- IS1003a/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for IS1003a
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for IS1003a
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for IS1003a
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for IS1003a
|   |   |   |   |-- prior-Bed003/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-Bed003
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-Bed003
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-Bed003
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-Bed003
|   |   |   |   |-- prior-Bmr006/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-Bmr006
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-Bmr006
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-Bmr006
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-Bmr006
|   |   |   |   |-- prior-ES2004a/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-ES2004a
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-ES2004a
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-ES2004a
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-ES2004a
|   |   |   |   |-- prior-meeting_en_test2_001/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-meeting_en_test2_001
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-meeting_en_test2_001
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-meeting_en_test2_001
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-meeting_en_test2_001
|   |   |   |   |-- prior-meeting_en_test2_002/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-meeting_en_test2_002
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-meeting_en_test2_002
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-meeting_en_test2_002
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-meeting_en_test2_002
|   |   |   |   |-- prior-meeting_en_test2_003/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-meeting_en_test2_003
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-meeting_en_test2_003
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-meeting_en_test2_003
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-meeting_en_test2_003
|   |   |   |   |-- prior-test-s24911/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-test-s24911
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-test-s24911
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-test-s24911
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-test-s24911
|   |   |   |   |-- prior-test-s81037/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for prior-test-s81037
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for prior-test-s81037
|   |   |   |   |   |-- meetai.json  # MeetAI predictions and measurements for prior-test-s81037
|   |   |   |   |   `-- review.cms  # Encrypted review packet with answers and evidence for prior-test-s81037
|   |   |   |   |-- scale-100000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-100000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-100000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-100000
|   |   |   |   |-- scale-20000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-20000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-20000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-20000
|   |   |   |   |-- scale-250000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-250000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-250000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-250000
|   |   |   |   |-- scale-5000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-5000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-5000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-5000
|   |   |   |   |-- scale-50000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-50000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-50000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-50000
|   |   |   |   |-- scale-500000/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-500000
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-500000
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-500000
|   |   |   |   |-- scale-turns/
|   |   |   |   |   |-- baseline.json  # Standard RAG predictions and measurements for scale-turns
|   |   |   |   |   |-- done.json  # Completion manifest and content hashes for scale-turns
|   |   |   |   |   `-- meetai.json  # MeetAI predictions and measurements for scale-turns
|   |   |   |   `-- README.md  # Guide to Phase 4 paired checkpoint files
|   |   |   |-- release/
|   |   |   |   |-- acceptance.json  # Phase 4 release test suite, API and CLI checks
|   |   |   |   |-- baseline.json  # Released Standard RAG paired measurements
|   |   |   |   |-- done.json  # Release benchmark completion manifest
|   |   |   |   |-- meetai.json  # Released MeetAI paired measurements
|   |   |   |   |-- review.cms  # Encrypted release QA review material
|   |   |   |   `-- standard-path-audit.json  # Evidence parity check for the open-QA route
|   |   |   |-- development.json  # Phase 4 open-question context trials
|   |   |   |-- http-local.json  # Local HTTP service smoke results
|   |   |   |-- interface-local.json  # Local format, summary and minutes tests
|   |   |   |-- reviews.json  # Digest-linked Phase 4 claim grades
|   |   |   `-- verification-local.json  # Local Phase 4 test and hosting evidence
|   |   |-- checkpoint.json  # Phase 1 baseline benchmark runs and runtime profile
|   |   |-- claim_review.json  # Human review of Phase 1 answer claims
|   |   |-- phase2-functional.json  # Phase 2 functional acceptance measurements
|   |   |-- scores.json  # Original baseline scores by dataset and workload
|   |   |-- tuning.json  # Standard RAG configuration sweep and winner
|   |   `-- validation.json  # Original baseline evidence and determinism checks
|   |-- scripts/
|   |   |-- reproduce.sh  # Reproduces the original baseline benchmark
|   |   `-- reproduce_phase3.sh  # Reproduces the matched Phase 3 benchmark
|   |-- AUDIT.md  # Archived Phase 4 audit findings
|   |-- BENCHMARK.md  # Archived benchmark design and result notes
|   |-- PHASE_REPORT.md  # Archived project phase and milestone report
|   |-- README.md  # Archive index and exact commits for historical replays
|   `-- SOURCES.md  # Archived sources and research references
|-- .dockerignore  # Excludes local artifacts and caches from the Docker build
|-- .gitattributes  # Repository file attributes
|-- .gitignore  # Keeps local environments, model weights and caches out of Git
|-- app.py  # Streamlit upload, question and results interface
|-- compose.yaml  # Runs API and UI services with persistent model and index volumes
|-- dashboard.html  # Generated side-by-side results with better values in bold red
|-- Dockerfile  # Builds the Python and local inference image
|-- DOCUMENTATION.md  # Project design, benchmark protocol, datasets and results
|-- INTERVIEW.md  # Interview questions, reasoning and failure scenarios
|-- meetai-dashboard.mp4  # Scrolling recording of the current dashboard
|-- pytest.ini  # Declares test markers
|-- README.md  # Problem, dataset sources, quick start and per-turn results
|-- requirements-ui.lock  # Pinned Streamlit and API dependencies
|-- requirements.lock  # Pinned local inference and evaluation dependencies
`-- TECHNICAL_TERMS.md  # Definitions of metrics, models and implemented techniques
```

</details>

## Results by transcript turns

Each row reports first ingestion, ingestion throughput and median fresh query latency for two controlled questions per input. The TXT, Markdown and PDF rows at 852 turns use the same content. All rows ran on the **AMD EPYC 9V74** with **6 model threads** and **no GPU**. [Standard RAG measurements](results/performance/scale-baseline.json) · [MeetAI measurements](results/performance/scale-meetai.json)

| Speaker turns | Source tokens | Format | Standard first ingestion / turns/s | MeetAI first ingestion / turns/s | Standard fresh median / correct | MeetAI fresh median / correct |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 219 | 5,024 | TXT | 648.63 ms / 337.6 | 522.04 ms / 419.5 | 18.00 s / 2/2 | 8.16 ms / 2/2 |
| 852 | 20,019 | TXT | 1.98 s / 429.5 | 2.14 s / 397.6 | 18.55 s / 1/2 | 1.50 ms / 2/2 |
| 852 | 20,019 | Markdown | 2.42 s / 352.2 | 2.25 s / 379.0 | 23.94 s / 1/2 | 2.88 ms / 2/2 |
| 852 | 20,019 | PDF | 2.56 s / 332.3 | 2.09 s / 406.8 | 27.29 s / 1/2 | 2.94 ms / 2/2 |
| 2,070 | 50,017 | TXT | 6.26 s / 330.5 | 5.96 s / 347.5 | 25.07 s / 2/2 | 1.34 ms / 2/2 |
| 4,089 | 100,012 | TXT | 12.39 s / 330.0 | 10.51 s / 389.1 | 28.83 s / 1/2 | 1.42 ms / 2/2 |
| 10,147 | 250,040 | TXT | 25.81 s / 393.1 | 26.30 s / 385.8 | 21.39 s / 1/2 | 1.43 ms / 2/2 |
| 19,855 | 500,023 | TXT | 49.09 s / 404.4 | 56.48 s / 351.5 | 22.53 s / 2/2 | 2.56 ms / 2/2 |
| 20,000 | 503,752 | TXT | 56.92 s / 351.4 | 54.02 s / 370.3 | 22.98 s / 1/2 | 1.38 ms / 2/2 |
