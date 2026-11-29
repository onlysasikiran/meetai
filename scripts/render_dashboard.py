"""Build the static report using the recorded results and reviewed outcomes."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median
from string import Template

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/enhancements"
SYSTEMS = ("baseline", "meetai")
NAMES = ("Standard RAG", "MeetAI")
OUTCOMES = ("correct", "partial", "incorrect", "abstained")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def num(value, decimals=0):
    return f"{value:,.{decimals}f}"


def table(label, columns, rows, width="compact"):
    headers = "".join(f'<th scope="col">{escape(col)}</th>' for col in columns)
    body = []
    for first, *cells in rows:
        values = "".join(f"<td>{cell}</td>" for cell in cells)
        body.append(f'<tr><th scope="row">{first}</th>{values}</tr>')
    return (
        f'<div class="table-wrap" role="region" tabindex="0" aria-label="{escape(label)}">'
        f'<table class="{width}"><thead><tr>{headers}</tr></thead><tbody>'
        + "".join(body)
        + "</tbody></table></div>"
    )


def pair(values):
    b, m = values
    return f'<span class="bcell">{b}</span> / <span class="mcell">{m}</span>'


def comparison(label, rows):
    rows = [(title, a, f'<span class="mcell">{b}</span>') for title, a, b in rows]
    return table(label, ("Metric", *NAMES), rows)


def indicator(label, value, note):
    return (
        f'<article class="card"><h3 class="card-title">{label}</h3>'
        f'<p class="metric">{value}</p><p>{note}</p></article>'
    )


def bar_group(label, values):
    rows = []
    for system, color, value in zip(NAMES, ("b", "m"), values, strict=True):
        rows.append(
            f'<div class="bar-row" aria-label="{system} {pct(value)}">'
            f'<div class="track" aria-hidden="true"><i class="bar {color}" '
            f'style="width:{100 * value:.2f}%"></i></div><span>{pct(value)}</span></div>'
        )
    return f'<div class="bar-group"><strong>{label}</strong>{"".join(rows)}</div>'


def badge(status):
    if status not in OUTCOMES:
        raise ValueError(f"Unknown review status {status}")
    return f'<span class="pill {status}">{status.capitalize()}</span>'


def topic_status(review):
    if review["abstained"]:
        return "abstained"
    if review["correctness"] == 1:
        return "correct"
    return "partial" if review["matched"] else "incorrect"


def topic_tables(data, score):
    labels = ("Meeting", "Turns", "Source tokens", "Ingest wall s", "Ingest CPU-s")
    sources = []
    answers = []
    for a, b in zip(*(d["records"] for d in data), strict=True):
        name = a["name"]
        assert name == b["name"] and a["source_sha256"] == b["source_sha256"]
        ingest = [r["ingestion"] for r in (a, b)]
        sources.append(
            (
                escape(name),
                num(ingest[0]["turns"]),
                num(ingest[0]["tokens"]),
                pair(num(r["wall_s"], 3) for r in ingest),
                pair(num(r["cpu_s"], 3) for r in ingest),
            )
        )
        for queries in zip(a["queries"], b["queries"], strict=True):
            assert queries[0]["id"] == queries[1]["id"]
            for system, system_name, q in zip(SYSTEMS, NAMES, queries, strict=True):
                review = score[system]["by_question"][q["id"]]
                answers.append(
                    (
                        escape(q["id"].removeprefix("topic-")),
                        system_name,
                        badge(topic_status(review)),
                        pct(review["correctness"]),
                        f"{review['matched']}/{review['gold_units']}",
                        pct(q["evidence_recall"]),
                        f"{review['citations_supported']}/{review['atom_count']}",
                        num(q["cold_repeats_s"][0], 2),
                        num(q["cpu_s"], 2),
                        num(q["context_tokens"]),
                        num(q["usage"]["prompt_tokens"]),
                        num(q["usage"]["completion_tokens"]),
                        num(q["llm_calls"]),
                    )
                )
    columns = (
        "Question",
        "System",
        "Outcome",
        "F1",
        "Gold facts",
        "Recall",
        "Supported citations",
        "Wall s",
        "CPU-s",
        "Evidence tokens",
        "Prompt tokens",
        "Output tokens",
        "Calls",
    )
    return table("Real transcript ingestion", labels, sources, "mid"), table(
        "Real question outcomes and resources", columns, answers, "wide"
    )


def scale_tables(data, reviews):
    sources, entries = [], []
    counts = {s: Counter() for s in SYSTEMS}
    for a, b in zip(*(d["records"] for d in data), strict=True):
        name = a["name"]
        assert name == b["name"] and a["source_sha256"] == b["source_sha256"]
        ingest = [r["ingestion"] for r in (a, b)]
        query_wall = [
            median(q["cold_repeats_s"][0] for q in r["queries"]) for r in (a, b)
        ]
        sources.append(
            (
                escape(name.removeprefix("scale-")),
                num(ingest[0]["tokens"]),
                num(ingest[0]["turns"]),
                pair(num(r["wall_s"], 3) for r in ingest),
                pair(num(r["cpu_s"], 3) for r in ingest),
                pair(num(w, 4) for w in query_wall),
                pair(num(r["rss_mib"] / 1024, 2) for r in (a, b)),
            )
        )
        for queries in zip(a["queries"], b["queries"], strict=True):
            assert queries[0]["id"] == queries[1]["id"]
            for system, system_name, q in zip(SYSTEMS, NAMES, queries, strict=True):
                mark = reviews[system][name][q["id"]]
                if mark["digest"] != q["answer_digest"]:
                    raise ValueError(f"Unreviewed output {system} {name} {q['id']}")
                outcome = mark["outcome"]
                counts[system][outcome] += 1
                generated = "; ".join(
                    f"{c['text']} [{', '.join('T' + ref for ref in c['cites'])}]"
                    for c in q["claims"]
                )
                entries.append(
                    (
                        escape(name.removeprefix("scale-")),
                        system_name,
                        escape(q["question"]),
                        escape("; ".join(q["expected"])),
                        escape(generated or "Abstained"),
                        badge(outcome) + "<br>" + escape(mark["reason"]),
                        pct(q["cited_evidence"]),
                        num(q["cold_repeats_s"][0], 4),
                        num(q["cpu_s"], 4),
                        num(q["context_tokens"]),
                        num(q["usage"]["prompt_tokens"]),
                        num(q["usage"]["completion_tokens"]),
                        num(q["llm_calls"]),
                    )
                )
    source_columns = (
        "Input",
        "Tokens",
        "Turns",
        "Ingest wall s",
        "Ingest CPU-s",
        "Query median s",
        "Peak RAM GiB",
    )
    query_columns = (
        "Input",
        "System",
        "Question",
        "Reference",
        "Answer and citations",
        "Outcome",
        "Cited evidence",
        "Wall s",
        "CPU-s",
        "Evidence tokens",
        "Prompt tokens",
        "Output tokens",
        "Calls",
    )
    return (
        table("Scale and format ingestion", source_columns, sources, "mid"),
        table("Scale question outcomes and resources", query_columns, entries, "wide"),
        counts,
    )


def historical():
    entries = (
        ("Phase 3 held-out", "results/phase3/scores.json", ()),
        ("Phase 4 initial", "results/phase4/scores.json", ("fresh",)),
        ("Phase 4 release", "results/phase4/release/scores.json", ()),
    )
    rows = []
    for title, path, keys in entries:
        results = load(ROOT / path)
        cases = [results[s] for s in SYSTEMS]
        for key in keys:
            cases = [r[key] for r in cases]
        rows.append(
            (
                f'<a href="{path}">{title}</a>',
                num(cases[0]["questions"]),
                pair(pct(r["answer_correctness"]) for r in cases),
                pair(pct(r["evidence_recall"]) for r in cases),
                pair(pct(r["unsupported_claim_rate"]) for r in cases),
                pair(num(r["cold_p95_s"], 2) for r in cases),
            )
        )
    return table(
        "Historical benchmark cohorts",
        (
            "Benchmark",
            "Questions",
            "F1",
            "Evidence recall",
            "Unsupported claims",
            "Fresh P95 s",
        ),
        rows,
        "mid",
    )


def render():
    score = load(RESULTS / "scores.json")
    topic = [load(RESULTS / f"topic-{s}.json") for s in SYSTEMS]
    scale = [load(RESULTS / f"scale-{s}.json") for s in SYSTEMS]
    assert all(r["done"] for r in topic + scale)
    profile = load(RESULTS / "fragment-profile.json")["runs"]
    a, b = (score[s] for s in SYSTEMS)
    topic_sources, topic_rows = topic_tables(topic, score)
    scale_sources, scale_rows, counts = scale_tables(
        scale, load(RESULTS / "scale-reviews.json")
    )
    base, proposed = (counts[s] for s in SYSTEMS)
    fastest = profile[-1]["speedup"]
    cards = (
        indicator(
            "Real topic F1",
            pct(b["answer_correctness"]),
            f"{pct(a['answer_correctness'])} standard RAG · 10 paired questions",
        ),
        indicator(
            "Synthetic decisions correct",
            f"{proposed['correct']}/{sum(proposed.values())}",
            f"{base['correct']}/{sum(base.values())} standard RAG · 9 inputs",
        ),
        indicator(
            "Longest transcript tested",
            f"{scale[1]['records'][-1]['ingestion']['tokens']:,}",
            "Normalized tokens across 20,000 speaker turns",
        ),
        indicator(
            "Long-turn splitter speedup",
            f"{fastest:.2f}×",
            "Pinned Qwen tokenizer · 29,840-token turn",
        ),
    )
    topic_metrics = (
        (
            "Fresh median / P95 wall (s)",
            [f"{r['median_s']:.2f} / {r['cold_p95_s']:.2f}" for r in (a, b)],
        ),
        ("Exact-cache P95 (ms)", [num(1000 * r["warm_p95_s"], 3) for r in (a, b)]),
        ("Fresh query CPU-s (total)", [num(r["cpu_s"], 2) for r in (a, b)]),
        ("Mean cores during queries", [num(r["cpu_mean_cores"], 2) for r in (a, b)]),
        ("Ingest throughput (tokens/s)", [num(r["ingest_tokens_s"]) for r in (a, b)]),
        ("Peak process RAM (GiB)", [num(r["peak_rss_mib"] / 1024, 2) for r in (a, b)]),
        ("Mean evidence tokens", [num(r["context_tokens"], 1) for r in (a, b)]),
        (
            "Total prompt / output tokens",
            [
                f"{num(r['prompt_tokens'])} / {num(r['generated_tokens'])}"
                for r in (a, b)
            ],
        ),
        ("Fresh model calls", [num(r["llm_calls"]) for r in (a, b)]),
    )
    scale_scores = [score["scale"][s] for s in SYSTEMS]
    scale_queries = [[q for r in d["records"] for q in r["queries"]] for d in scale]
    scale_metrics = [
        (status.capitalize(), [counts[s][status] for s in SYSTEMS])
        for status in OUTCOMES
    ]
    for title, key in (
        ("Total query wall seconds", "query_wall_s"),
        ("Total query CPU seconds", "query_cpu_s"),
        ("Total ingestion CPU seconds", "ingest_cpu_s"),
    ):
        scale_metrics.append((title, [num(r[key], 3) for r in scale_scores]))
    scale_metrics.extend(
        (
            (
                "Fresh model calls",
                [num(sum(q["llm_calls"] for q in rows)) for rows in scale_queries],
            ),
            (
                "Total prompt / output tokens",
                [
                    f"{num(sum(q['usage']['prompt_tokens'] for q in rows))} / "
                    f"{num(sum(q['usage']['completion_tokens'] for q in rows))}"
                    for rows in scale_queries
                ],
            ),
        )
    )
    tokenizer = table(
        "Long-turn tokenizer comparison",
        (
            "Source tokens",
            "Turns",
            "Old wall s",
            "New wall s",
            "Old CPU-s",
            "New CPU-s",
            "Speedup",
        ),
        [
            (
                num(r["new"]["source_tokens"]),
                num(r["new"]["turns"]),
                num(r["old"]["wall_s"], 3),
                num(r["new"]["wall_s"], 3),
                num(r["old"]["cpu_s"], 3),
                num(r["new"]["cpu_s"], 3),
                f"{r['speedup']:.2f}×",
            )
            for r in profile
        ],
        "mid",
    )
    cpu = score["hardware"]
    return Template(
        (ROOT / "scripts/dashboard_template.html").read_text(encoding="utf-8")
    ).substitute(
        indicators="".join(cards),
        bars="".join(
            bar_group(title, [a[k], b[k]])
            for title, k in (
                ("Factual-unit F1", "answer_correctness"),
                ("Curated evidence recall", "evidence_recall"),
                ("Official QMSum span recall", "official_span_recall"),
                ("Unsupported claims · lower is better", "unsupported_claim_rate"),
                ("Supported claims by citation", "citation_support_rate"),
            )
        ),
        topic_summary=comparison(
            "Real topic latency and resource use", [(n, *v) for n, v in topic_metrics]
        ),
        topic_finding=(
            f"F1 was {pct(a['answer_correctness'])} for standard RAG and {pct(b['answer_correctness'])} for MeetAI. "
            f"Curated evidence recall was {pct(a['evidence_recall'])} and {pct(b['evidence_recall'])}, respectively. "
            "The ten-question cohort is too small to establish a general accuracy gain."
        ),
        host_note=f"{escape(cpu['cpu'])} · {cpu['threads']} configured threads, {cpu['cpus']} logical CPUs visible.",
        topic_rows=topic_rows,
        topic_sources=topic_sources,
        scale_summary=comparison(
            "Controlled result outcomes and resources",
            [(n, *v) for n, v in scale_metrics],
        ),
        scale_finding=(
            "At 20,000 turns, MeetAI returned the revised owner and deadline. Standard RAG returned the former owner. "
            "Across the three 20,019-token formats, each system reproduced its own output and delivered evidence IDs."
        ),
        scale_sources=scale_sources,
        scale_rows=scale_rows,
        tokenizer=tokenizer,
        history=historical(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "dashboard.html"
    report = render()
    if args.check:
        if path.read_text(encoding="utf-8") != report:
            parser.exit(1, "dashboard.html differs from recorded benchmark results\n")
    else:
        path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
