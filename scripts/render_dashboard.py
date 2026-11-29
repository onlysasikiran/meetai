"""Build the static report from the committed performance measurements."""

import argparse
import json
from html import escape
from pathlib import Path
from statistics import mean, median
from string import Template

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/performance"
SYSTEMS = ("baseline", "meetai")
NAMES = ("Standard RAG", "MeetAI")
COHORTS = {
    "followup": "Final follow-up · 14 questions",
    "topics": "Real topic questions · 10 questions",
    "scale": "Controlled decisions · 18 questions",
}


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def number(value, digits=0):
    return f"{value:,.{digits}f}"


def seconds(value):
    if value < 1:
        return f"{value * 1000:.2f} ms"
    return f"{value:,.2f} s"


def cpu_seconds(value):
    return f"{value:,.3f} CPU-s" if value < 10 else f"{value:,.2f} CPU-s"


def gib(mib):
    return f"{mib / 1024:.2f} GiB"


def format_metrics(data, metrics):
    return [(label, formatter(data[key])) for label, key, formatter in metrics]


def metrics_pair(scores, metrics):
    return [format_metrics(s, metrics) for s in scores]


def row(title, value):
    return f'<div class="metric-row"><dt>{escape(title)}</dt><dd>{escape(str(value))}</dd></div>'


def block(title, pairs, host=None):
    cards = []
    for key, name, metrics in zip(SYSTEMS, NAMES, pairs, strict=True):
        rows = "".join(row(label, v) for label, v in metrics)
        cards.append(f'<div class="column {key}"><h4>{name}</h4><dl>{rows}</dl></div>')
    note = f'<p class="hardware">{escape(host_note(host))}</p>' if host else ""
    return f'<div class="block"><h3>{escape(title)}</h3>{note}<div class="comparison">{"".join(cards)}</div></div>'


def table(label, columns, rows):
    headers = "".join(f'<th scope="col">{escape(col)}</th>' for col in columns)
    body = []
    for first, *cells in rows:
        values = "".join(f"<td>{escape(str(cell))}</td>" for cell in cells)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{values}</tr>')
    return (
        f'<div class="table-wrap" role="region" tabindex="0" aria-label="{escape(label)}">'
        f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def pair(data, scope, field):
    return [data[scope][s][field] for s in SYSTEMS]


def host_note(host):
    ram = host["host_ram_mib"]
    memory = f" · {gib(ram)} total host RAM" if ram is not None else ""
    return (
        f"{host['cpu']} · {host['cpus']} visible logical CPUs · "
        f"{host['threads']} model threads{memory} · GPU offload {host['llama_cpp_gpu_layers']} layers"
    )


def indexed_metrics(row, reopened=False):
    scope = "loaded" if reopened else "source"
    return [
        ("Wall time", seconds(row["wall_s"])),
        ("CPU work", cpu_seconds(row["cpu_s"])),
        ("Mean equivalent CPU cores", number(row["cpu_s"] / row["wall_s"], 2)),
        ("Resident RAM at return", gib(row["rss_mib"])),
        (f"Turns/s · {scope}", number(row["turns"] / row["wall_s"], 1)),
        (f"Tokens/s · {scope}", number(row["tokens"] / row["wall_s"])),
        ("Turns / source tokens", f"{row['turns']:,} / {row['tokens']:,}"),
        (
            "Chunks embedded / reused",
            f"{row['embedded_chunks']:,} / {row['reused_embedding_chunks']:,}",
        ),
    ]


def quality_sections(score):
    sections = []
    for scope, title in COHORTS.items():
        queries = pair(score, scope, "query")
        rows = []
        for q in queries:
            metrics = [("Evidence recall", percent(q["evidence_recall"]))]
            if scope != "scale":
                metrics.insert(0, ("Factual-unit F1", percent(q["answer_correctness"])))
                metrics.extend(
                    [
                        (
                            "Unsupported claims",
                            f"{q['unsupported']}/{q['atomic_claims']}",
                        ),
                        ("Citation support", percent(q["citation_support_rate"])),
                    ]
                )
                if scope == "followup":
                    metrics.extend(
                        [
                            (
                                "Real-question F1",
                                percent(q["real"]["answer_correctness"]),
                            ),
                            (
                                "Controlled-question F1",
                                percent(q["controlled"]["answer_correctness"]),
                            ),
                        ]
                    )
                else:
                    metrics.append(
                        (
                            "Official QMSum span recall",
                            percent(q["official_span_recall"]),
                        )
                    )
            else:
                metrics.append(
                    ("Cited evidence completeness", percent(q["cited_evidence"]))
                )
            metrics.extend(
                [
                    (
                        "Fully correct",
                        f"{q['outcomes'].get('correct', 0)}/{q['questions']}",
                    ),
                    (
                        "Partial / incorrect / abstained",
                        " / ".join(
                            str(q["outcomes"].get(v, 0))
                            for v in (
                                "partial",
                                "incorrect",
                                "abstained",
                            )
                        ),
                    ),
                ]
            )
            rows.append(metrics)
        sections.append(block(title, rows, score["hardware"][scope]))
    return "".join(sections)


def ingestion_sections(scale):
    target = "scale-turns.txt"
    stages = {
        "first": "First ingestion · largest transcript",
        "disk": "Unchanged reingestion · SQLite index reload",
        "memory": "Unchanged reingestion · index already in memory",
        "append_10_turns": "Edited reingestion · ten turns appended",
    }
    return "".join(
        block(
            title,
            [
                indexed_metrics(d[target][stage], stage in {"disk", "memory"})
                for d in scale
            ],
        )
        for stage, title in stages.items()
    )


def all_ingestion(score):
    rows = []
    labels = {
        "first": "First build",
        "disk": "SQLite reopen",
        "memory": "Memory reopen",
        "append_10_turns": "Ten-turn append",
    }
    for scope in COHORTS:
        a, b = pair(score, scope, "index")
        for stage, rates in a.items():
            other = b[stage]
            rows.append(
                (
                    f"{scope.capitalize()} · {labels[stage]}",
                    rates["files"],
                    number(rates["turns"]),
                    seconds(rates["wall_s"]),
                    seconds(other["wall_s"]),
                    cpu_seconds(rates["cpu_s"]),
                    cpu_seconds(other["cpu_s"]),
                    number(rates["turns_per_s"], 1),
                    number(other["turns_per_s"], 1),
                )
            )
    return table(
        "Ingestion totals by workload",
        (
            "Stage",
            "Files",
            "Turns",
            "Standard wall",
            "MeetAI wall",
            "Standard CPU",
            "MeetAI CPU",
            "Standard turns/s",
            "MeetAI turns/s",
        ),
        rows,
    )


def query_sections(score):
    results = []
    for scope, title in COHORTS.items():
        queries = pair(score, scope, "query")
        metrics = (
            ("Fresh median response", "fresh_median_s", seconds),
            ("Fresh P95 response", "cold_p95_s", seconds),
            ("Fresh wall time · all questions", "fresh_wall_s", seconds),
            ("Fresh CPU work · all questions", "fresh_cpu_s", cpu_seconds),
            ("Mean equivalent CPU cores", "query_mean_cores", lambda v: number(v, 2)),
            ("Exact replay P95", "warm_p95_s", seconds),
            ("Exact replay CPU work · all repeats", "warm_cpu_s", cpu_seconds),
            ("Max RAM at query return", "query_end_rss_mib", gib),
            ("Run peak process RAM", "process_peak_mib", gib),
            ("Mean evidence tokens / question", "context_tokens_mean", number),
            ("Total prompt tokens", "prompt_tokens", number),
            ("Total generated tokens", "output_tokens", number),
            ("Fresh generator calls", "llm_calls", number),
        )
        groups = metrics_pair(queries, metrics)
        for q, group, cases in zip(
            queries, groups, pair(score, scope, "cases"), strict=True
        ):
            timings = [c["components_s"] for c in cases]
            retrieval = mean(
                sum(
                    t.get(key, 0)
                    for key in (
                        "retrieval_s",
                        "rerank_s",
                        "assembly_s",
                    )
                )
                for t in timings
            )
            generation = mean(t.get("generation_s", 0) for t in timings)
            group.extend(
                (
                    ("Mean retrieval and evidence assembly", seconds(retrieval)),
                    ("Mean generation time", seconds(generation)),
                    (
                        "Model startup · wall / CPU",
                        f"{seconds(q['startup']['wall_s'])} / {cpu_seconds(q['startup']['cpu_s'])}",
                    ),
                )
            )
        results.append(block(title, groups, score["hardware"][scope]))
    return "".join(results)


def scale_sections(scale):
    names = list(scale[0])
    rows = []
    for name in names:
        a, b = (d[name] for d in scale)
        data = [a["first"], b["first"]]
        turns = data[0]["turns"]
        rows.append(
            (
                name.removeprefix("scale-"),
                number(data[0]["tokens"]),
                number(turns),
                *(seconds(r["wall_s"]) for r in data),
                *(number(turns / r["wall_s"], 1) for r in data),
                *(
                    seconds(median(q["fresh"]["wall_s"] for q in d["queries"]))
                    for d in (a, b)
                ),
            )
        )
    columns = (
        "Input",
        "Tokens",
        "Turns",
        "Standard build",
        "MeetAI build",
        "Standard turns/s",
        "MeetAI turns/s",
        "Standard query median",
        "MeetAI query median",
    )
    html = table("First ingestion and query time by file", columns, rows)
    edit_columns = (
        "Original input",
        "Standard wall",
        "MeetAI wall",
        "Standard CPU",
        "MeetAI CPU",
        "Standard chunks reused",
        "MeetAI chunks reused",
    )
    edits = []
    for name in names:
        a, b = (d[name]["append_10_turns"] for d in scale)
        if a is not None:
            edits.append(
                (
                    name.removeprefix("scale-"),
                    seconds(a["wall_s"]),
                    seconds(b["wall_s"]),
                    cpu_seconds(a["cpu_s"]),
                    cpu_seconds(b["cpu_s"]),
                    number(a["reused_embedding_chunks"]),
                    number(b["reused_embedding_chunks"]),
                )
            )
    return (
        html
        + '<p class="caption">Ten-turn append probes</p>'
        + table("Edited reingestion", edit_columns, edits)
    )


def case_result(q):
    text = (
        f"{q['outcome'].capitalize()} · Evidence recall {percent(q['evidence_recall'])}"
    )
    if "correctness" in q:
        text += f" · F1 {percent(q['correctness'])}"
    if "cited_evidence" in q:
        text += f" · Cited evidence {percent(q['cited_evidence'])}"
    parts = [
        text,
        f"{seconds(q['fresh']['wall_s'])} wall · {cpu_seconds(q['fresh']['cpu_s'])}",
        f"{q['context_tokens']:,} evidence tokens · {q['prompt_tokens']:,} prompt · "
        f"{q['completion_tokens']:,} output · {q['llm_calls']} calls",
    ]
    if q.get("claims"):
        for claim in q["claims"]:
            citations = ", ".join("T" + ref for ref in claim["cites"])
            parts.append(f"{claim['text']} [{citations}]")
    return "\n".join(parts)


def case_sections(score):
    sections = []
    for scope, title in COHORTS.items():
        rows = []
        for a, b in zip(*pair(score, scope, "cases"), strict=True):
            assert a["id"] == b["id"] and a["source"] == b["source"]
            label = f"{a['id']} · {a['source']}"
            if "expected" in a:
                label += "\n" + (", ".join(a["expected"]) or "Unanswerable")
            rows.append((label, case_result(a), case_result(b)))
        details = table(title, ("Case / expected answer when public", *NAMES), rows)
        sections.append(
            f'<details class="cases"><summary>Per-case results · {escape(title)}</summary>{details}</details>'
        )
    return "".join(sections)


def history():
    prior = load(Path("results/phase4/release/scores.json"))
    topics = load(Path("results/enhancements/scores.json"))
    profile = load(Path("results/enhancements/fragment-profile.json"))["runs"][-1]
    sections = []
    for title, previous, median_key in (
        ("Earlier final follow-up · 14 questions", prior, "cold_p50_s"),
        ("Earlier real-topic audit · 10 questions", topics, "median_s"),
    ):
        row_defs = (
            ("Answer F1", "answer_correctness", percent),
            ("Evidence recall", "evidence_recall", percent),
            ("Fresh median", median_key, seconds),
            ("Fresh P95", "cold_p95_s", seconds),
        )
        sections.append(
            block(title, metrics_pair([previous[s] for s in SYSTEMS], row_defs))
        )
    preceding = load(Path("results/phase3/scores.json"))
    initial = load(Path("results/phase4/scores.json"))
    sections.append(
        "<details><summary>Phase 3 and initial Phase 4 comparisons</summary>"
    )
    for title, data in (
        ("Phase 3 held-out · 19 questions", [preceding[s] for s in SYSTEMS]),
        ("Phase 4 initial · 35 questions", [initial[s]["fresh"] for s in SYSTEMS]),
    ):
        sections.append(
            block(
                title,
                metrics_pair(
                    data,
                    (
                        ("Answer F1", "answer_correctness", percent),
                        ("Evidence recall", "evidence_recall", percent),
                        ("Unsupported claim rate", "unsupported_claim_rate", percent),
                        ("Fresh P95", "cold_p95_s", seconds),
                    ),
                ),
            )
        )
    sections.append("</details>")
    old_scale = topics["scale"]
    old_labels = load(Path("results/enhancements/scale-reviews.json"))
    old_correct = {
        s: sum(
            x["outcome"] == "correct"
            for rows in old_labels[s].values()
            for x in rows.values()
        )
        for s in SYSTEMS
    }
    sections.append(
        block(
            "Earlier controlled scale audit · 18 decisions",
            [
                [
                    ("Fully correct", f"{old_correct[s]}/18"),
                    ("Query CPU work", cpu_seconds(old_scale[s]["query_cpu_s"])),
                ]
                for s in SYSTEMS
            ],
        )
    )
    sections.append(
        f'<p class="note">An earlier isolated 29,840-token turn went from '
        f"{profile['old']['wall_s']:.2f} s to {profile['new']['wall_s']:.2f} s in the tokenizer "
        f"after an {profile['speedup']:.2f}× splitter improvement.</p>"
    )
    return "".join(sections)


def render():
    score = load(RESULTS / "scores.json")
    scale = [load(RESULTS / f"scale-{s}.json")["records"] for s in SYSTEMS]
    a, b = (d["scale-turns.txt"]["append_10_turns"]["wall_s"] for d in scale)
    hardware = score["hardware"]
    outcome = score["scale"]["meetai"]["query"]
    highlights = (
        ("Edited reingestion · 20,000-turn original", f"{seconds(a)} → {seconds(b)}"),
        (
            "Controlled decisions fully correct",
            f"{outcome['outcomes'].get('correct', 0)}/{outcome['questions']} with MeetAI",
        ),
    )
    return Template(
        (ROOT / "scripts/dashboard_template.html").read_text(encoding="utf-8")
    ).substitute(
        hardware=table(
            "Hardware by cohort",
            ("Cohort", "CPU and capacity"),
            [(COHORTS[scope], host_note(hardware[scope])) for scope in COHORTS],
        ),
        scale_hardware=escape(host_note(hardware["scale"])),
        highlights="".join(
            f'<div class="highlight"><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>'
            for k, v in highlights
        ),
        quality=quality_sections(score),
        ingestion=ingestion_sections(scale)
        + "<details><summary>Ingestion and reingestion totals for every workload</summary>"
        + all_ingestion(score)
        + "</details>",
        query=query_sections(score),
        scale=scale_sections(scale),
        case_details=case_sections(score),
        history=history(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "dashboard.html"
    page = render()
    if args.check:
        if path.read_text(encoding="utf-8") != page:
            parser.exit(1, "dashboard.html differs from the saved benchmark results\n")
    else:
        path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
