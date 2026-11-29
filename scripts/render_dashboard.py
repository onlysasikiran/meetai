"""Build the static report from the committed performance measurements."""

import argparse
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path
from statistics import mean, median
from string import Template

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/performance"
REFERENCE = ROOT / "results/reference"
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


@dataclass(frozen=True)
class Preferred:
    text: str


def value_html(value):
    if isinstance(value, Preferred):
        return f'<strong class="metric-winner" title="Better in this pair">{escape(value.text)}</strong>'
    if isinstance(value, tuple):
        return "".join(map(value_html, value))
    return escape(str(value))


def comparison(values, formatter=str, *, higher=False, labels=None):
    """Highlight one numeric winner, keeping missing and displayed ties neutral."""
    left, right = values
    shown = (
        tuple("—" if value is None else formatter(value) for value in (left, right))
        if labels is None
        else tuple(labels)
    )
    if (
        higher is None
        or left is None
        or right is None
        or left == right
        or shown[0] == shown[1]
    ):
        return shown
    left_wins = left > right if higher else left < right
    return (
        (Preferred(shown[0]), shown[1])
        if left_wins
        else (shown[0], Preferred(shown[1]))
    )


def metric_columns(rows):
    rows = list(rows)
    return [[(label, values[i]) for label, values in rows] for i in range(len(SYSTEMS))]


def metrics_pair(scores, metrics):
    return metric_columns(
        (label, comparison((data[key] for data in scores), formatter, higher=higher))
        for label, key, formatter, higher in metrics
    )


def row(title, value):
    return f'<div class="metric-row"><dt>{escape(title)}</dt><dd>{value_html(value)}</dd></div>'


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
        values = "".join(f"<td>{value_html(cell)}</td>" for cell in cells)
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


def indexed_metrics(inputs, reopened=False):
    scope = "loaded" if reopened else "source"
    return metrics_pair(
        [
            dict(
                row,
                equivalent_cores=row["cpu_s"] / row["wall_s"],
                turns_per_s=row["turns"] / row["wall_s"],
                input_tokens_per_s=row["tokens"] / row["wall_s"],
                size=f"{row['turns']:,} / {row['tokens']:,}",
            )
            for row in inputs
        ],
        (
            ("Wall time", "wall_s", seconds, False),
            ("CPU work", "cpu_s", cpu_seconds, False),
            (
                "Mean equivalent CPU cores",
                "equivalent_cores",
                lambda x: number(x, 2),
                None,
            ),
            ("Resident RAM at return", "rss_mib", gib, False),
            (f"Turns/s · {scope}", "turns_per_s", lambda x: number(x, 1), True),
            (f"Tokens/s · {scope}", "input_tokens_per_s", number, True),
            ("Turns / source tokens", "size", str, None),
            ("Chunks embedded", "embedded_chunks", number, False),
            ("Chunks reused", "reused_embedding_chunks", number, True),
        ),
    )


def quality_sections(score):
    sections = []
    for scope, title in COHORTS.items():
        queries = pair(score, scope, "query")
        a, b = queries
        rows = [
            (
                "Evidence recall",
                comparison(
                    (q["evidence_recall"] for q in queries), percent, higher=True
                ),
            )
        ]
        if scope == "scale":
            rows.append(
                (
                    "Cited evidence completeness",
                    comparison(
                        (q["cited_evidence"] for q in queries), percent, higher=True
                    ),
                )
            )
        else:
            rows.insert(
                0,
                (
                    "Factual-unit F1",
                    comparison(
                        (q["answer_correctness"] for q in queries), percent, higher=True
                    ),
                ),
            )
            rows.extend(
                (
                    (
                        "Unsupported claims",
                        comparison(
                            (q["unsupported_claim_rate"] for q in queries),
                            labels=[
                                f"{q['unsupported']}/{q['atomic_claims']}"
                                for q in queries
                            ],
                        ),
                    ),
                    (
                        "Citation support",
                        comparison(
                            (q["citation_support_rate"] for q in queries),
                            percent,
                            higher=True,
                        ),
                    ),
                )
            )
            if scope == "followup":
                for key, label in (
                    ("real", "Real-question F1"),
                    ("controlled", "Controlled-question F1"),
                ):
                    rows.append(
                        (
                            label,
                            comparison(
                                (
                                    a[key]["answer_correctness"],
                                    b[key]["answer_correctness"],
                                ),
                                percent,
                                higher=True,
                            ),
                        )
                    )
            else:
                rows.append(
                    (
                        "Official QMSum span recall",
                        comparison(
                            (q["official_span_recall"] for q in queries),
                            percent,
                            higher=True,
                        ),
                    )
                )
        counts = [q["outcomes"].get("correct", 0) for q in queries]
        rows.append(
            (
                "Fully correct",
                comparison(
                    counts,
                    higher=True,
                    labels=[
                        f"{n}/{q['questions']}"
                        for n, q in zip(counts, queries, strict=True)
                    ],
                ),
            )
        )
        for key, title_label, higher in (
            ("partial", "Partially correct", None),
            ("incorrect", "Incorrect", False),
            ("abstained", "Abstained on answerable cases", False),
        ):
            rows.append(
                (
                    title_label,
                    comparison(
                        (q["outcomes"].get(key, 0) for q in queries),
                        number,
                        higher=higher,
                    ),
                )
            )
        sections.append(block(title, metric_columns(rows), score["hardware"][scope]))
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
            indexed_metrics(
                [d[target][stage] for d in scale], stage in {"disk", "memory"}
            ),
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
                    *comparison((rates["wall_s"], other["wall_s"]), seconds),
                    *comparison((rates["cpu_s"], other["cpu_s"]), cpu_seconds),
                    *comparison(
                        (rates["turns_per_s"], other["turns_per_s"]),
                        lambda x: number(x, 1),
                        higher=True,
                    ),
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
    metrics = (
        ("Fresh median response", "fresh_median_s", seconds, False),
        ("Fresh P95 response", "cold_p95_s", seconds, False),
        ("Fresh wall time · all questions", "fresh_wall_s", seconds, False),
        ("Fresh CPU work · all questions", "fresh_cpu_s", cpu_seconds, False),
        ("Mean equivalent CPU cores", "query_mean_cores", lambda v: number(v, 2), None),
        ("Exact replay P95", "warm_p95_s", seconds, False),
        ("Exact replay CPU work · all repeats", "warm_cpu_s", cpu_seconds, False),
        ("Max RAM at query return", "query_end_rss_mib", gib, False),
        ("Run peak process RAM", "process_peak_mib", gib, False),
        ("Mean evidence tokens / question", "context_tokens_mean", number, None),
        ("Total prompt tokens", "prompt_tokens", number, False),
        ("Total generated tokens", "output_tokens", number, False),
        ("Fresh generator calls", "llm_calls", number, False),
        ("Mean retrieval and evidence assembly", "mean_retrieval", seconds, False),
        ("Mean generation time", "mean_generation", seconds, False),
        ("Model startup wall time", "startup_wall", seconds, False),
        ("Model startup CPU work", "startup_cpu", cpu_seconds, False),
    )
    for scope, title in COHORTS.items():
        queries = []
        for q, cases in zip(
            pair(score, scope, "query"), pair(score, scope, "cases"), strict=True
        ):
            timings = [case["components_s"] for case in cases]
            retrieval = mean(
                sum(t.get(key, 0) for key in ("retrieval_s", "rerank_s", "assembly_s"))
                for t in timings
            )
            queries.append(
                dict(
                    q,
                    mean_retrieval=retrieval,
                    mean_generation=mean(t.get("generation_s", 0) for t in timings),
                    startup_wall=q["startup"]["wall_s"],
                    startup_cpu=q["startup"]["cpu_s"],
                )
            )
        results.append(
            block(title, metrics_pair(queries, metrics), score["hardware"][scope])
        )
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
                *comparison((r["wall_s"] for r in data), seconds),
                *comparison(
                    (turns / r["wall_s"] for r in data),
                    lambda x: number(x, 1),
                    higher=True,
                ),
                *comparison(
                    (
                        median(q["fresh"]["wall_s"] for q in d["queries"])
                        for d in (a, b)
                    ),
                    seconds,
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
                    *comparison((a["wall_s"], b["wall_s"]), seconds),
                    *comparison((a["cpu_s"], b["cpu_s"]), cpu_seconds),
                    *comparison(
                        (a["reused_embedding_chunks"], b["reused_embedding_chunks"]),
                        number,
                        higher=True,
                    ),
                )
            )
    return (
        html
        + '<p class="caption">Ten-turn append probes</p>'
        + table("Edited reingestion", edit_columns, edits)
    )


def case_results(a, b):
    examples = (a, b)
    outcome_rank = {"correct": 2, "partial": 1, "incorrect": 0, "abstained": 0}
    outcome = comparison(
        (outcome_rank[q["outcome"]] for q in examples),
        higher=True,
        labels=[q["outcome"].capitalize() for q in examples],
    )
    recall = comparison((q["evidence_recall"] for q in examples), percent, higher=True)
    answer_quality = [(" · Evidence recall ", recall)]
    for key, label in (
        ("correctness", " · F1 "),
        ("cited_evidence", " · Cited evidence "),
    ):
        if key in a and key in b:
            answer_quality.append(
                (label, comparison((q[key] for q in examples), percent, higher=True))
            )
    wall = comparison((q["fresh"]["wall_s"] for q in examples), seconds)
    cpu = comparison((q["fresh"]["cpu_s"] for q in examples), cpu_seconds)
    prompt = comparison((q["prompt_tokens"] for q in examples), number)
    output = comparison((q["completion_tokens"] for q in examples), number)
    calls = comparison((q["llm_calls"] for q in examples), number)
    cells = []
    for i, q in enumerate(examples):
        parts = [outcome[i]]
        for label, values in answer_quality:
            parts.extend((label, values[i]))
        parts.extend(
            (
                "\n",
                wall[i],
                " wall · ",
                cpu[i],
                "\n",
                f"{q['context_tokens']:,} evidence tokens · ",
                prompt[i],
                " prompt · ",
                output[i],
                " output · ",
                calls[i],
                " calls",
            )
        )
        for claim in q.get("claims", []):
            citations = ", ".join("T" + ref for ref in claim["cites"])
            parts.append(f"\n{claim['text']} [{citations}]")
        cells.append(tuple(parts))
    return cells


def case_sections(score):
    sections = []
    for scope, title in COHORTS.items():
        rows = []
        for a, b in zip(*pair(score, scope, "cases"), strict=True):
            assert a["id"] == b["id"] and a["source"] == b["source"]
            label = f"{a['id']} · {a['source']}"
            if "expected" in a:
                label += "\n" + (", ".join(a["expected"]) or "Unanswerable")
            rows.append((label, *case_results(a, b)))
        details = table(title, ("Case / expected answer when public", *NAMES), rows)
        sections.append(
            f'<details class="cases"><summary>Per-case results · {escape(title)}</summary>{details}</details>'
        )
    return "".join(sections)


def history():
    prior = load(REFERENCE / "phase4/release/scores.json")
    topics = load(REFERENCE / "enhancements/scores.json")
    profile = load(REFERENCE / "enhancements/fragment-profile.json")["runs"][-1]
    sections = []
    for title, previous, median_key in (
        ("Earlier final follow-up · 14 questions", prior, "cold_p50_s"),
        ("Earlier real-topic audit · 10 questions", topics, "median_s"),
    ):
        row_defs = (
            ("Answer F1", "answer_correctness", percent, True),
            ("Evidence recall", "evidence_recall", percent, True),
            ("Fresh median", median_key, seconds, False),
            ("Fresh P95", "cold_p95_s", seconds, False),
        )
        sections.append(
            block(title, metrics_pair([previous[s] for s in SYSTEMS], row_defs))
        )
    preceding = load(REFERENCE / "phase3/scores.json")
    initial = load(REFERENCE / "phase4/scores.json")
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
                        ("Answer F1", "answer_correctness", percent, True),
                        ("Evidence recall", "evidence_recall", percent, True),
                        (
                            "Unsupported claim rate",
                            "unsupported_claim_rate",
                            percent,
                            False,
                        ),
                        ("Fresh P95", "cold_p95_s", seconds, False),
                    ),
                ),
            )
        )
    sections.append("</details>")
    old_scale = topics["scale"]
    old_labels = load(REFERENCE / "enhancements/scale-reviews.json")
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
            metric_columns(
                (
                    (
                        "Fully correct",
                        comparison(
                            (old_correct[s] for s in SYSTEMS),
                            lambda n: f"{n}/18",
                            higher=True,
                        ),
                    ),
                    (
                        "Query CPU work",
                        comparison(
                            (old_scale[s]["query_cpu_s"] for s in SYSTEMS), cpu_seconds
                        ),
                    ),
                )
            ),
        )
    )
    old_time, new_time = comparison(
        (profile["old"]["wall_s"], profile["new"]["wall_s"]), seconds
    )
    sections.append(
        f'<p class="note">An earlier isolated 29,840-token turn went from '
        f"{value_html(old_time)} to {value_html(new_time)} in the tokenizer "
        f"after an {profile['speedup']:.2f}× splitter improvement.</p>"
    )
    return "".join(sections)


def render():
    score = load(RESULTS / "scores.json")
    scale = [load(RESULTS / f"scale-{s}.json")["records"] for s in SYSTEMS]
    a, b = (d["scale-turns.txt"]["append_10_turns"]["wall_s"] for d in scale)
    hardware = score["hardware"]
    edited = comparison((a, b), seconds)
    outcomes = pair(score, "scale", "query")
    counts = [q["outcomes"].get("correct", 0) for q in outcomes]
    correct = comparison(
        counts,
        higher=True,
        labels=[f"{n}/{q['questions']}" for n, q in zip(counts, outcomes, strict=True)],
    )
    highlights = (
        ("Edited reingestion · 20,000-turn original", (edited[0], " vs ", edited[1])),
        ("Controlled decisions fully correct", (correct[0], " vs ", correct[1])),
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
            f'<div class="highlight"><dt>{escape(k)}</dt><dd>{value_html(v)}</dd></div>'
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
