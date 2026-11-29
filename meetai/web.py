"""FastAPI endpoint for one local meeting transcript at a time."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pypdf.errors import PdfReadError

from .interface import ROOT, answer_request, public_result, system_settings
from .models import Models
from .pipeline import summarize
from .retrieval import Cache, Index

MAX_UPLOAD = 20 * 1024 * 1024
app = FastAPI(title="MeetAI", version="1.0")
MODEL_ROOT = Path(os.environ.get("MEETAI_ASSETS", ROOT / ".assets/models"))
CACHE = Path(os.environ.get("MEETAI_CACHE", ROOT / ".work/web.sqlite"))
FORMATS = {".txt", ".md", ".pdf"}


class MeetingService:
    def __init__(self):
        self.lock = Lock()
        self.model = None
        self.previous_index = None

    def analyze(self, path, operation, question, system, trace):
        cfg = system_settings(system)
        with self.lock:
            if self.model is None:
                if not (MODEL_ROOT / "qwen.gguf").is_file():
                    raise FileNotFoundError("Model assets must be installed")
                self.model = Models(MODEL_ROOT, cfg["threads"], cfg["window"])
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            cache = Cache(CACHE)
            try:
                index = Index.build(
                    path, self.model, cfg, cache, previous=self.previous_index
                )
                self.previous_index = index
                if operation == "extract":
                    from .minutes import whole_meeting

                    result = whole_meeting(index, self.model, cfg, structured=True)
                elif operation == "summary":
                    result = summarize(index, self.model, cfg)
                else:
                    result = answer_request(index, question, self.model, cfg, cache)
                return public_result(result, index, trace)
            finally:
                cache.close()


service = MeetingService()


@app.get("/health")
def health():
    return {
        "status": "ready" if (MODEL_ROOT / "qwen.gguf").is_file() else "models_missing"
    }


@app.post("/analyze")
def analyze(
    transcript: Annotated[UploadFile, File()],
    operation: Annotated[Literal["ask", "summary", "extract"], Form()] = "ask",
    question: Annotated[str, Form(max_length=2000)] = "",
    system: Annotated[Literal["meetai", "baseline"], Form()] = "meetai",
    trace: Annotated[bool, Form()] = False,
):
    suffix = Path(transcript.filename or "").suffix.lower()
    if suffix not in FORMATS:
        raise HTTPException(415, "Upload a TXT, Markdown, or text-layer PDF transcript")
    if operation == "ask" and not question.strip():
        raise HTTPException(422, "Enter a question")
    if operation == "extract" and system != "meetai":
        raise HTTPException(422, "Structured minutes require MeetAI")
    if transcript.size is not None and transcript.size > MAX_UPLOAD:
        raise HTTPException(413, "Transcript exceeds the 20 MiB limit")
    with TemporaryDirectory(prefix="meetai-") as folder:
        path = Path(folder) / ("transcript" + suffix)
        written = 0
        with path.open("wb") as target:
            while block := transcript.file.read(256 * 1024):
                written += len(block)
                if written > MAX_UPLOAD:
                    raise HTTPException(413, "Transcript exceeds the 20 MiB limit")
                target.write(block)
        if not written:
            raise HTTPException(422, "The transcript is empty")
        try:
            return service.analyze(path, operation, question.strip(), system, trace)
        except FileNotFoundError:
            raise HTTPException(
                503, "Install the local model assets and retry"
            ) from None
        except (ValueError, PdfReadError) as exc:
            raise HTTPException(422, str(exc)) from None
