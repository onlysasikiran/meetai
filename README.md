# MeetAI

Ask questions, summarize a meeting or extract actions and deadlines from an English TXT, Markdown or text-layer PDF transcript. MeetAI cites the original speaker turns and runs on CPU with no API key.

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

## Install and run

Use Linux x86-64, Python 3.12 with venv, a C++ compiler with CMake support and about 3 GB of disk for the model files. Setup downloads and verifies the pinned weights. Inference can run offline after setup.

```bash
git clone https://github.com/onlysasikiran/meetai.git
cd meetai
bash scripts/start.sh
```

Open [the app](http://127.0.0.1:8501), upload a transcript and choose a task. Expand **Source evidence** to inspect the citations. Local API documentation is available at [port 8000](http://127.0.0.1:8000/docs).

<details>
<summary>Docker and CLI</summary>

```bash
docker compose build
docker compose run --rm api python scripts/assets.py --group models
docker compose up
```

Docker serves the app on the same port and keeps model files and cache data in named volumes.

```bash
.venv/bin/python -m meetai examples/launch.pdf --system meetai --ask "Who is the current launch owner?" --trace
.venv/bin/python -m meetai examples/riverside.txt --system meetai --summary
.venv/bin/python -m meetai examples/riverside.txt --extract
```

Use `--system baseline` to compare the standard RAG on a question.

</details>

## Benchmark hardware

| Current replay | CPU | Visible logical CPUs / model threads | Total host RAM | GPU used |
| --- | --- | ---: | ---: | --- |
| Final follow-up and real topic questions | AMD EPYC 7763 | 9 / 6 | 9.73 GiB | None |
| Large transcripts and format checks | AMD EPYC 9V74 | 9 / 6 | 9.73 GiB | None |

Each Standard RAG and MeetAI pair ran on the same host. Both used CPU inference with zero Qwen layers offloaded to GPU. Process RAM and CPU time are in the [benchmark dashboard](dashboard.html).

## Repository structure

| Path | Purpose |
| --- | --- |
| [meetai/](meetai/) and [app.py](app.py) | Retrieval, generation, CLI, FastAPI and Streamlit |
| [configs/](configs/) and [scripts/](scripts/) | Pinned model files and settings, setup and report generation |
| [examples/](examples/) and [tests/](tests/) | Sample inputs and executable tests |
| [bench/](bench/) and [results/](results/) | Evaluation scripts and saved measurements |
| [unneccessary files/](<unneccessary files/>) | Historical reports that the app does not require |

[Full documentation and datasets](DOCUMENTATION.md) · [Results dashboard](dashboard.html) · [Dashboard recording](meetai-dashboard.mp4) · [Interview questions](INTERVIEW.md) · [Technical terms](TECHNICAL_TERMS.md)
