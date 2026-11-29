"""Verify the shipped open-answer routing and measure it on four new QMSum meetings."""

import argparse
import resource
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

from meetai.interface import answer_request, system_settings
from meetai.models import Models
from meetai.retrieval import Cache, Index

from .data import RAW, ROOT, WORK, save_transcript
from .metrics import evidence_score, fingerprint
from .phase3_score import review
from .phase4 import FRESH, hardware, read, sha, write
from .phase4_data import panel
from .phase4_score import combine

OUT = ROOT / "results/phase4/release"
PRIVATE = WORK / "phase4/release"
SYSTEMS = ("baseline", "meetai")
GOLD = ROOT / "configs/phase4-release-gold.json"


def hydrate():
    for name, asset in read(ROOT / "configs/phase4-release-assets.json").items():
        location = RAW / (name + ".json")
        if location.is_file() and sha(location) == asset["sha256"]:
            continue
        location.parent.mkdir(parents=True, exist_ok=True)
        temporary = location.with_suffix(".download")
        try:
            with urlopen(asset["url"], timeout=60) as response:
                temporary.write_bytes(response.read())
            if sha(temporary) != asset["sha256"]:
                raise ValueError(f"Source digest changed for {name}")
            temporary.replace(location)
        finally:
            temporary.unlink(missing_ok=True)


def fixtures():
    from random import Random

    for n, project, old, new, alias, gate, due in [
        (4071, "Lynx", "Faye", "Damon", "Zephyr", "Copper", "September 14"),
        (9239, "Avenue", "Curt", "Alina", "Redwood", "Opal", "December 17"),
    ]:
        rng = Random(n)
        turns = [
            (
                rng.choice(("Chair", "Pat", "Sam")),
                f"Log {i + 1}: {rng.choice(('checked the status', 'issued a copy', 'closed the queue', 'booked a slot'))} for the {rng.choice(('library', 'front desk', 'store', 'engineering', 'audit'))} group.",
            )
            for i in range(317 if n == 4071 else 1129)
        ]
        count = len(turns)
        positions = [
            round(f * count) for f in (0.08, 0.22, 0.38, 0.54, 0.72, 0.91, 0.96)
        ]
        initial, bridge, _, proof, transfer, deadline, _ = positions
        notes = [
            f"The original operations plan assigned {project} to {old}.",
            f"The internal name {alias} refers to {project}.",
            f"Rejected the draft that keeps {old} as the owner for {project}.",
            f"The release gate for {alias} is {gate}.",
            f"The chair confirmed the transfer. {new} now owns {project}.",
            f"The approved deadline for {project} is {due}.",
            f"{old} still owns {project} West. This is a separate service.",
        ]
        for pos, text in zip(positions, notes, strict=True):
            turns[pos - 1] = ("Chair", text)
        fields = [
            (
                f"Who was the original owner for {project}?",
                [old],
                [[[initial]]],
                "historical",
            ),
            (
                f"Who took over ownership for {project}?",
                [new],
                [[[transfer]]],
                "temporal",
            ),
            (
                f"What are the current owner and deadline for {project}?",
                [new, due],
                [[[transfer]], [[deadline]]],
                "temporal",
            ),
            (
                f"Which release gate applies to {project}?",
                [gate],
                [[[bridge]], [[proof]]],
                "multi-hop",
            ),
            (
                f"What did the support contract for {project} cost?",
                [],
                [],
                "unanswerable",
            ),
        ]
        yield (
            f"release-{n}",
            "MeetAI-Stress",
            save_transcript(f"release-{n}", turns),
            [
                {
                    "id": f"r-{n}-{i}",
                    "question": q,
                    "facts": facts,
                    "reference": ", ".join(facts) or "UNKNOWN",
                    "evidence": groups,
                    "category": cat,
                }
                for i, (q, facts, groups, cat) in enumerate(fields, 1)
            ],
        )


def workload():
    for name, label in read(GOLD).items():
        content = read(RAW / (name + ".json"))
        turns = [
            (d["speaker"], d["content"] or "[pause]")
            for d in content["meeting_transcripts"]
        ]
        q = content["specific_query_list"][0]
        yield (
            name,
            "QMSum",
            save_transcript("release-" + name, turns),
            [
                {
                    "id": "r-" + name,
                    "question": q["query"],
                    "reference": q["answer"],
                    "category": "topic-summary",
                    **label,
                }
            ],
        )
    yield from fixtures()


def audit_open():
    cfg = system_settings("meetai")
    baseline = system_settings("baseline")
    model = Models(
        ROOT / ".assets/models", cfg["threads"], cfg["window"], vocab_only=True
    )
    callers = []

    def capture(*args, **kwargs):
        callers.append((args, kwargs))
        return "UNKNOWN", {}

    model.generate = capture
    results = []
    for batch in FRESH:
        for _, dataset, path, cases, _ in panel(batch):
            if dataset == "MeetAI-Stress":
                continue
            a = Index.build(path, model, baseline)
            b = Index.build(path, model, cfg)
            for q in cases:
                if q["category"] == "attendance":
                    continue
                callers.clear()
                left = answer_request(
                    a, q["question"], model, baseline, use_answer_cache=False
                )
                right = answer_request(
                    b, q["question"], model, cfg, use_answer_cache=False
                )
                assert len(callers) == 2 and callers[0] == callers[1], q["id"]
                assert left["ids"] == right["ids"] and left["claims"] == right["claims"]
                results.append(
                    {
                        "id": q["id"],
                        "evidence_tokens": left["context_tokens"],
                        "prompt_fingerprint": fingerprint(callers[0]),
                        "matches_standard": True,
                    }
                )
    assert len(results) == 15
    write(OUT / "standard-path-audit.json", results)
    print(
        "All 15 open-question fixtures preserved the standard model prompt and evidence IDs.",
        flush=True,
    )


def measure(system):
    cfg = system_settings(system)
    platform = hardware()
    threads = min(cfg["threads"], platform["cpus"])
    models = Models(ROOT / ".assets/models", threads, cfg["window"])
    if system == "meetai":
        _ = models.nli
    result = {
        "system": system,
        "hardware": platform,
        "threads": threads,
        "queries": [],
        "ingestion": {},
    }
    private = []
    with TemporaryDirectory() as folder:
        cache = Cache(Path(folder) / "release.sqlite")
        try:
            for meeting, ds, path, cases in workload():
                idx = Index.build(path, models, cfg, cache)
                result["ingestion"][meeting] = {**idx.ingest, "source": sha(path)}
                for q in cases:
                    started = perf_counter()
                    p = answer_request(idx, q["question"], models, cfg, cache)
                    cold = perf_counter() - started
                    assert not p["cache_hit"] and p["context_tokens"] <= cfg["budget"]
                    assert all(set(c["cites"]) <= set(p["ids"]) for c in p["claims"])
                    warm = []
                    digest = fingerprint(p["claims"])
                    for i in range(5):
                        started = perf_counter()
                        hit = answer_request(idx, q["question"], models, cfg, cache)
                        warm.append(perf_counter() - started)
                        assert (
                            hit["cache_hit"]
                            and hit["llm_calls"] == 0
                            and fingerprint(hit["claims"]) == digest
                        )
                    data = {
                        "id": q["id"],
                        "meeting": meeting,
                        "dataset": ds,
                        "category": q["category"],
                        "answer_digest": digest,
                        "gold_units": len(q["facts"]),
                        "claim_lines": len(p["claims"]),
                        "abstained": p["abstained"],
                        "llm_calls": p["llm_calls"],
                        "context_tokens": p["context_tokens"],
                        "evidence_recall": evidence_score(
                            q["evidence"], p["complete_turns"]
                        ),
                        "cold_repeats_s": [cold],
                        "warm_s": warm,
                        "stage_s": p["timings"],
                        "route": p.get("trace", {}).get("route", "standard"),
                        "evidence_ids": p["ids"],
                    }
                    result["queries"].append(data)
                    indexed = {l.id: l.render() for l in idx.lines}
                    if p["claims"]:
                        private.append(
                            {
                                **q,
                                "key": q["id"] + "/" + digest,
                                "claims": p["claims"],
                                "dataset": ds,
                                "meeting": meeting,
                                "cited": {
                                    r: indexed[r]
                                    for c in p["claims"]
                                    for r in c["cites"]
                                },
                            }
                        )
                    print(system, q["id"], round(cold, 3), p["llm_calls"], flush=True)
                # Preserve progress after each complete, source-identified meeting.
                result["peak_rss_mib"] = (
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                )
                write(PRIVATE / (system + "-review.json"), private)
                write(OUT / (system + ".json"), result)
        finally:
            cache.close()


def score():
    systems = {key: read(OUT / (key + ".json")) for key in SYSTEMS}
    labels = read(OUT / "reviews.json")
    a, b = systems.values()
    assert a["hardware"] == b["hardware"] and a["threads"] == b["threads"]
    assert len(a["queries"]) == len(b["queries"]) == 14
    assert len(a["ingestion"]) == len(b["ingestion"]) == 6
    assert a["ingestion"].keys() == b["ingestion"].keys()
    for name in a["ingestion"]:
        assert all(
            a["ingestion"][name][k] == b["ingestion"][name][k]
            for k in ("source", "tokens", "turns")
        )
    assert [r["id"] for r in a["queries"]] == [r["id"] for r in b["queries"]]
    results = {}
    for key, val in systems.items():
        queries = [review(r, labels) for r in val["queries"]]
        ingest = list(val["ingestion"].values())
        results[key] = {
            **combine(queries),
            "real": combine([r for r in queries if r["dataset"] == "QMSum"]),
            "synthetic": combine(
                [r for r in queries if r["dataset"] == "MeetAI-Stress"]
            ),
            "ingestion_tokens_s": sum(i["tokens"] for i in ingest)
            / sum(i["seconds"] for i in ingest),
            "peak_rss_mib": val["peak_rss_mib"],
        }
    assert [
        (r["answer_digest"], r["evidence_ids"])
        for r in a["queries"]
        if r["dataset"] == "QMSum"
    ] == [
        (r["answer_digest"], r["evidence_ids"])
        for r in b["queries"]
        if r["dataset"] == "QMSum"
    ]
    results["models"] = {**a["hardware"], "threads": a["threads"]}
    results["matching_real_answers"] = 4
    write(OUT / "scores.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--hydrate", action="store_true")
    action.add_argument("--audit-open", action="store_true")
    action.add_argument("--system", choices=SYSTEMS)
    action.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.system:
        measure(args.system)
    elif args.hydrate:
        hydrate()
    elif args.audit_open:
        audit_open()
    else:
        score()


if __name__ == "__main__":
    main()
