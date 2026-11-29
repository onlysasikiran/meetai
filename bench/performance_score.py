"""Score digest-linked runs and compute stage metrics from saved measurements."""

from collections import Counter
from statistics import mean, median

from .data import ROOT
from .metrics import fingerprint, quantile, rollup
from .performance import OUT, ROSTERS, SYSTEMS, freeze
from .phase3_score import review
from .phase4 import read, write

REFERENCE = ROOT / "results/reference"


def status(row):
    if row["correctness"] == 1:
        return "correct"
    if row["abstained"]:
        return "abstained"
    return "partial" if row["matched"] else "incorrect"


def validate_pair(a, b, scope):
    assert a["done"] and b["done"] and a["scope"] == b["scope"] == scope
    assert a["hardware"] == b["hardware"] and a["inputs"] == b["inputs"] == freeze()
    assert a["records"].keys() == b["records"].keys()
    for name, doc in a["records"].items():
        other = b["records"][name]
        assert doc["sha256"] == other["sha256"]
        for method in ("first", "disk", "memory", "append_10_turns"):
            if doc[method] is not None:
                assert all(
                    doc[method][k] == other[method][k]
                    for k in ("tokens", "turns", "chunks")
                )
        assert [q["id"] for q in doc["queries"]] == [q["id"] for q in other["queries"]]
    if scope == "scale":
        for run in (a, b):
            formats = [
                r for n, r in run["records"].items() if n.startswith("scale-20000.")
            ]
            assert len(formats) == 3
            signatures = [
                [(q["answer_digest"], q["evidence_ids"]) for q in r["queries"]]
                for r in formats
            ]
            assert all(signature == signatures[0] for signature in signatures)


def index_rollup(rows):
    elapsed = sum(r["wall_s"] for r in rows)
    cpu = sum(r["cpu_s"] for r in rows)
    turns, tokens = sum(r["turns"] for r in rows), sum(r["tokens"] for r in rows)
    return {
        "files": len(rows),
        "turns": turns,
        "tokens": tokens,
        "turns_per_s": turns / elapsed,
        "tokens_per_s": tokens / elapsed,
        "wall_s": elapsed,
        "median_s": median(r["wall_s"] for r in rows),
        "p95_s": quantile([r["wall_s"] for r in rows], 0.95),
        "cpu_s": cpu,
        "mean_cores": cpu / elapsed,
        "max_end_rss_mib": max(r["rss_mib"] for r in rows),
        "embedded_chunks": sum(r["embedded_chunks"] for r in rows),
        "reused_embedding_chunks": sum(r["reused_embedding_chunks"] for r in rows),
    }


def score_run(run, reviews, scale_labels):
    documents = run["records"]
    cases = []
    for name, doc in documents.items():
        for q in doc["queries"]:
            if run["scope"] == "scale":
                assert q["answer_digest"] == fingerprint(q["claims"])
                label = scale_labels[run["system"]][name][q["id"]]
                assert label["digest"] == q["answer_digest"]
                scored = {"outcome": label["outcome"], "note": label["reason"]}
            else:
                graded = review(q, reviews)
                scored = {
                    k: graded[k]
                    for k in (
                        "correctness",
                        "matched",
                        "unsupported",
                        "atom_count",
                        "citations_supported",
                    )
                }
                scored["outcome"] = status(graded)
            cases.append({**q, **scored, "source": name, "dataset": doc["dataset"]})

    summary = {
        "questions": len(cases),
        "outcomes": dict(Counter(q["outcome"] for q in cases)),
        "warm_p95_s": quantile([t for q in cases for t in q["warm_s"]], 0.95),
        "cold_p95_s": quantile([q["fresh"]["wall_s"] for q in cases], 0.95),
        "fresh_median_s": median(q["fresh"]["wall_s"] for q in cases),
        "fresh_wall_s": sum(q["fresh"]["wall_s"] for q in cases),
        "fresh_cpu_s": sum(q["fresh"]["cpu_s"] for q in cases),
        "query_end_rss_mib": max(q["fresh"]["rss_mib"] for q in cases),
        "process_peak_mib": max(
            stage["process_peak_mib"]
            for doc in documents.values()
            for stage in (
                doc["first"],
                doc["disk"],
                doc["memory"],
                doc["append_10_turns"],
                *(q["fresh"] for q in doc["queries"]),
            )
            if stage is not None
        ),
        "warm_cpu_s": sum(t["cpu_s"] for q in cases for t in q["replays"]),
        "warm_queries": sum(len(q["replays"]) for q in cases),
        "context_tokens_mean": mean(q["context_tokens"] for q in cases),
        "prompt_tokens": sum(q["prompt_tokens"] for q in cases),
        "output_tokens": sum(q["completion_tokens"] for q in cases),
        "llm_calls": sum(q["llm_calls"] for q in cases),
        "startup": run["startup"],
    }
    summary["query_mean_cores"] = summary["fresh_cpu_s"] / summary["fresh_wall_s"]
    first = [doc["first"] for doc in documents.values()]
    stage_stats = {
        method: index_rollup(
            [r[method] for r in documents.values() if r[method] is not None]
        )
        for method in ("first", "disk", "memory", "append_10_turns")
        if any(r[method] is not None for r in documents.values())
    }
    assert summary["questions"] == ROSTERS[run["scope"]]
    if run["scope"] == "scale":
        summary["evidence_recall"] = mean(q["evidence_recall"] for q in cases)
        summary["cited_evidence"] = mean(q["cited_evidence"] for q in cases)
    else:
        summary.update(rollup(cases))
        for label, subset in (
            ("real", [q for q in cases if q["dataset"] == "QMSum"]),
            ("controlled", [q for q in cases if q["dataset"] == "MeetAI-Stress"]),
        ):
            if subset:
                summary[label] = rollup(subset)
        spans = [
            q["official_span_recall"] for q in cases if "official_span_recall" in q
        ]
        if spans:
            summary["official_span_recall"] = mean(spans)
    assert stage_stats["first"]["turns"] == sum(r["turns"] for r in first)
    return {"query": summary, "index": stage_stats, "cases": cases}


def main():
    reviews = {
        **read(REFERENCE / "phase4/release/reviews.json"),
        **read(REFERENCE / "enhancements/topic-reviews.json"),
        **read(OUT / "reviews.json"),
    }
    scale_labels = read(OUT / "scale-reviews.json")
    results, host_by_scope = {}, {}
    capacity = read(OUT / "hardware.json")
    for scope in ROSTERS:
        pair = [read(OUT / f"{scope}-{system}.json") for system in SYSTEMS]
        validate_pair(*pair, scope)
        recorded = pair[0]["hardware"]
        machine = capacity["workloads"][scope]
        same_host_profile = (
            machine["cpu"],
            machine["logical_cpus_visible"],
            machine["threads"],
        ) == (recorded["cpu"], recorded["cpus"], recorded["threads"])
        host_by_scope[scope] = {
            **recorded,
            **capacity["inference"],
            "host_ram_mib": machine["host_ram_kib"] / 1024
            if same_host_profile
            else None,
        }
        results[scope] = {
            run["system"]: score_run(run, reviews, scale_labels) for run in pair
        }
    write(
        OUT / "scores.json",
        {"hardware": host_by_scope, "protocol": pair[0]["inputs"], **results},
    )


if __name__ == "__main__":
    main()
