FROM python:3.12-slim-bookworm AS wheels
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock requirements-ui.lock ./
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_OPENMP=ON -DLLAMA_CURL=OFF" CMAKE_BUILD_PARALLEL_LEVEL=4
RUN python -m pip wheel --no-binary=llama-cpp-python -r requirements.lock -r requirements-ui.lock -w /wheels

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 meetai
WORKDIR /app
COPY requirements.lock requirements-ui.lock ./
RUN --mount=type=bind,from=wheels,source=/wheels,target=/wheels \
    python -m pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.lock -r requirements-ui.lock
COPY meetai/ meetai/
COPY configs/ configs/
COPY scripts/assets.py scripts/assets.py
COPY app.py ./
RUN mkdir -p .assets .work && chown -R meetai:meetai .assets .work
ENV OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
USER meetai
CMD ["python", "-m", "uvicorn", "meetai.web:app", "--host", "0.0.0.0", "--port", "8000"]
