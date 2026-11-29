"""Shared entry point output for the local web service and CLI."""

import json
from pathlib import Path

from .pipeline import answer

ROOT = Path(__file__).resolve().parents[1]


def system_settings(system):
    name = "meetai-current" if system == "meetai" else "baseline"
    return json.loads((ROOT / "configs" / (name + ".json")).read_text())


def answer_request(index, question, models, cfg, cache=None, use_answer_cache=True):
    """Use meeting-specific handling only on requests where it adds source evidence."""
    if cfg.get("topic_context"):
        from .topic_qa import is_topic

        if is_topic(question):
            return answer(index, question, models, cfg, cache, use_answer_cache)
    if cfg.get("preserve_open_answers"):
        from .evidence_qa import ATTENDANCE, claimed_fields, explicit

        attendance = ATTENDANCE.fullmatch(question.strip(" ?."))
        focused = bool(claimed_fields(question) and index.focus(question))
        can_list_speakers = attendance and explicit(index, question, (), set())
        if not (focused or can_list_speakers):
            baseline = dict(cfg, system="baseline", evidence_qa=False)
            result = answer(index, question, models, baseline, cache, use_answer_cache)
            result["trace"] = {"route": "standard_open_answer", "budget": cfg["budget"]}
            return result
    return answer(index, question, models, cfg, cache, use_answer_cache)


def public_result(result, index, trace=False):
    cited = {ref for claim in result["claims"] for ref in claim["cites"]}
    public = {key: result[key] for key in ("claims", "abstained", "llm_calls")}
    cited_lines = (
        index.lines[index.by_id[ref]]
        for ref in sorted(cited, key=index.by_id.__getitem__)
    )
    public["evidence"] = {
        line.id: {
            "turn": line.turn,
            "speaker": line.speaker,
            "text": line.text,
            **({"timestamp": line.timestamp} if line.timestamp else {}),
        }
        for line in cited_lines
    }
    if "items" in result:
        public["items"] = result["items"]
    if trace:
        public["trace"] = result.get("trace", {})
        public["validation"] = result.get("validation", result.get("rejected", []))
        public["delivered_ids"] = result.get("ids", [])
        public["timings"] = result.get("timings", {})
        public["ingestion"] = index.ingest
    if "cache_hit" in result:
        public["cache_hit"] = result["cache_hit"]
    return public
