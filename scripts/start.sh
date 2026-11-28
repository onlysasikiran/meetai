#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if ! .venv/bin/python -c 'import fastapi, streamlit' >/dev/null 2>&1 || [[ ! -f .assets/models/qwen.gguf ]]; then
    bash scripts/setup.sh --app
fi
.venv/bin/python -m uvicorn meetai.web:app --host 127.0.0.1 --port 8000 &
meetai_api_pid=$!
trap 'kill "$meetai_api_pid" 2>/dev/null || true' EXIT
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
