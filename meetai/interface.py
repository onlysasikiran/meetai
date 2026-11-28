"""Shared entry point output for the local web service and CLI."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def system_settings(system):
    name = "meetai-final" if system == "meetai" else "baseline"
    return json.loads((ROOT / "configs" / (name + ".json")).read_text())


def public_result(result, index, trace=False):
    cited = {ref for claim in result["claims"] for ref in claim["cites"]}
    public = {key: result[key] for key in ("claims", "abstained", "llm_calls")}
    public["evidence"] = {
        line.id: {
            "turn": line.turn,
            "speaker": line.speaker,
            "text": line.text,
            **({"timestamp": line.timestamp} if line.timestamp else {}),
        }
        for line in index.lines
        if line.id in cited
    }
    if "items" in result:
        public["items"] = result["items"]
    if trace:
        public["trace"] = result.get("trace", {})
        public["validation"] = result.get("validation", result.get("rejected", []))
        public["delivered_ids"] = result.get("ids", [])
        public["timings"] = result.get("timings", {})
    if "cache_hit" in result:
        public["cache_hit"] = result["cache_hit"]
    return public
