"""Measure the shipped routing on fresh topic QA and collect CPU profiles by scale tier."""

import argparse
import os
import resource
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from urllib.request import urlopen

from meetai.interface import answer_request, system_settings
from meetai.models import Models
from meetai.retrieval import Cache, Index
from meetai.text import read_turns

from .data import RAW, ROOT, WORK, save_transcript
from .metrics import evidence_score, fingerprint, rollup
from .phase3_score import review
from .phase4 import SCALE, hardware, read, scale_work, sha, write

RESULTS = ROOT / "results/enhancements"
PRIVATE = WORK / "improvements"
CONFIG = ROOT / "configs/topic-audit-gold.json"
ASSETS = ROOT / "configs/topic-audit-assets.json"
FREEZE = ROOT / "configs/enhancements-freeze.json"
PACKAGE_FILES = (
    "meetai/interface.py",
    "meetai/topic_qa.py",
    "meetai/text.py",
    "meetai/retrieval.py",
    "meetai/pipeline.py",
    "meetai/models.py",
    "configs/meetai-current.json",
    "configs/baseline.json",
    "configs/topic-audit-gold.json",
    "configs/topic-audit-assets.json",
    "bench/enhancements.py",
    "requirements.lock",
    "configs/enhancements-parser-correction.json",
)


def inputs():
    return {filename: sha(ROOT / filename) for filename in PACKAGE_FILES}


def protocol():
    frozen = read(FREEZE)
    if frozen["inputs"] != inputs():
        raise ValueError("This checkout differs from the frozen enhancement benchmark")
    return sha(FREEZE)


def hydrate():
    RAW.mkdir(exist_ok=True, parents=True)
    for name, info in read(ASSETS).items():
        dest = RAW / (name + ".json")
        if dest.exists() and sha(dest) == info["sha256"]:
            continue
        temp = dest.with_suffix(".download")
        try:
            with urlopen(info["url"], timeout=60) as remote:
                temp.write_bytes(remote.read())
            if sha(temp) != info["sha256"]:
                raise ValueError(f"Source checksum changed for {name}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


def topic_meetings():
    for name, labels in read(CONFIG).items():
        source = read(RAW / (name + ".json"))
        path = save_transcript(
            "topic-test-" + name,
            [
                (turn["speaker"], turn["content"] or "[pause]")
                for turn in source["meeting_transcripts"]
            ],
        )
        cases = []
        for number, label in labels.items():
            query = source["specific_query_list"][int(number) - 1]
            cases.append(
                dict(
                    label,
                    id=f"topic-{name}-{number}",
                    question=query["query"],
                    reference=query["answer"],
                    official=query["relevant_text_span"],
                )
            )
        expected = [
            (x["speaker"], " ".join((x["content"] or "[pause]").split()))
            for x in source["meeting_transcripts"]
        ]
        if (
            read_turns(path) != expected
            or [r[:2] for r in read_turns(path, timestamps=True)] != expected
        ):
            raise ValueError(f"Parsed turns differ from source labels for {name}")
        yield name, path, cases, None, len(expected)


def large_meetings(models):
    for batch in SCALE:
        for name, _, path, cases, _, tokens, turns in scale_work(batch, models):
            yield name, path, cases, tokens, turns


def run(scope, system):
    frozen = protocol()
    cfg = system_settings(system)
    env = hardware()
    env["omp_threads"] = os.environ.get("OMP_NUM_THREADS")
    env["openblas_threads"] = os.environ.get("OPENBLAS_NUM_THREADS")
    env["threads"] = min(cfg["threads"], env["cpus"])
    result_path = RESULTS / f"{scope}-{system}.json"
    private_path = PRIVATE / f"{scope}-{system}-review.json"
    task = dict(system=system, scope=scope, protocol=frozen, hardware=env)
    if result_path.exists():
        result = read(result_path)
        if any(result[key] != value for key, value in task.items()):
            raise ValueError(
                f"Existing run uses a different checkout or host: {result_path}"
            )
        if result.get("done"):
            print("Reusing", result_path)
            return
    else:
        result = dict(task, records=[], done=False)
    private = read(private_path) if private_path.exists() else {}
    loaded, cpu = perf_counter(), process_time()
    models = Models(ROOT / ".assets/models", env["threads"], cfg["window"])
    if system == "meetai":
        _ = models.nli
    result["startup"] = {
        "wall_s": perf_counter() - loaded,
        "cpu_s": process_time() - cpu,
    }
    work = topic_meetings() if scope == "topic" else large_meetings(models)
    for name, path, cases, tokens, turns in work:
        if any(
            record["name"] == name and record["source_sha256"] == sha(path)
            for record in result["records"]
        ):
            continue
        if any(record["name"] == name for record in result["records"]):
            raise ValueError(f"Source changed since checkpoint {name}")
        with TemporaryDirectory() as folder:
            cache = Cache(Path(folder) / "index.sqlite")
            try:
                at, cpu = perf_counter(), process_time()
                index = Index.build(path, models, cfg, cache)
                ingest = dict(
                    index.ingest,
                    wall_s=perf_counter() - at,
                    cpu_s=process_time() - cpu,
                    fragments=len(index.lines),
                    speakers=len({line.speaker for line in index.lines}),
                )
                assert not ingest["cache_hit"]
                if turns is not None:
                    assert ingest["turns"] == turns
                if tokens is not None:
                    assert ingest["tokens"] == tokens
                queries = []
                sources = {line.id: line for line in index.lines}
                for case in cases:
                    at, cpu = perf_counter(), process_time()
                    answer = answer_request(index, case["question"], models, cfg, cache)
                    elapsed, consumed = perf_counter() - at, process_time() - cpu
                    exact = fingerprint(answer["claims"])
                    assert (
                        not answer["cache_hit"]
                        and answer["context_tokens"] <= cfg["budget"]
                    )
                    assert answer["llm_calls"] in (
                        {1} if system == "baseline" else {0, 1}
                    )
                    assert all(
                        set(c["cites"]) <= set(answer["ids"]) for c in answer["claims"]
                    )
                    warm = []
                    for _ in range(5):
                        at = perf_counter()
                        hit = answer_request(
                            index, case["question"], models, cfg, cache
                        )
                        warm.append(perf_counter() - at)
                        assert hit["cache_hit"] and hit["llm_calls"] == 0
                        assert fingerprint(hit["claims"]) == exact
                    row = dict(
                        id=case["id"],
                        gold_units=len(case["facts"]),
                        claim_lines=len(answer["claims"]),
                        answer_digest=exact,
                        abstained=answer["abstained"],
                        context_tokens=answer["context_tokens"],
                        usage=answer["usage"],
                        evidence_ids=answer["ids"],
                        llm_calls=answer["llm_calls"],
                        route=answer.get("trace", {}).get("route", "standard"),
                        timings=answer["timings"],
                        evidence_recall=evidence_score(
                            case["evidence"], answer["complete_turns"]
                        ),
                        cold_repeats_s=[elapsed],
                        warm_s=warm,
                        cpu_s=consumed,
                        cpu_per_wall=consumed / elapsed,
                        extra_fragments=answer.get("trace", {}).get(
                            "extra_fragments", 0
                        ),
                    )
                    if "official" in case:
                        official = {
                            n
                            for lo, hi in case["official"]
                            for n in range(int(lo) + 1, int(hi) + 2)
                        }
                        row["official_span_recall"] = len(
                            official.intersection(answer["complete_turns"])
                        ) / len(official)
                        private[case["id"]] = dict(
                            case,
                            meeting=name,
                            answer=answer["claims"],
                            fingerprint=exact,
                            citations={
                                ref: sources[ref].render()
                                for c in answer["claims"]
                                for ref in c["cites"]
                            },
                        )
                    else:
                        cited = {
                            sources[r].turn
                            for c in answer["claims"]
                            for r in c["cites"]
                        }
                        row.update(
                            question=case["question"],
                            expected=case["facts"],
                            claims=answer["claims"],
                            cited_evidence=evidence_score(case["evidence"], cited),
                        )
                    queries.append(row)
                    print(
                        scope,
                        system,
                        name,
                        case["id"],
                        round(elapsed, 3),
                        answer["llm_calls"],
                        flush=True,
                    )
            finally:
                cache.close()
        result["records"].append(
            dict(
                name=name,
                source_sha256=sha(path),
                ingestion=ingest,
                queries=queries,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
        )
        if private:
            write(private_path, private)
        write(result_path, result)
    if scope == "topic":
        order = {name: pos for pos, name in enumerate(read(CONFIG))}
        result["records"].sort(key=lambda row: order[row["name"]])
    result["done"] = True
    write(result_path, result)


def paired(scope):
    a, b = [
        read(RESULTS / (scope + "-" + system + ".json"))
        for system in ("baseline", "meetai")
    ]
    assert a["done"] and b["done"] and a["protocol"] == b["protocol"] == protocol()
    assert a["hardware"] == b["hardware"]

    def signature(snapshot):
        return [
            (
                r["name"],
                r["source_sha256"],
                r["ingestion"]["tokens"],
                r["ingestion"]["turns"],
                [q["id"] for q in r["queries"]],
            )
            for r in snapshot["records"]
        ]

    assert signature(a) == signature(b)
    return a, b


def score():
    labels = read(RESULTS / "topic-reviews.json")
    report = {}
    for d in paired("topic"):
        questions = [review(q, labels) for r in d["records"] for q in r["queries"]]
        assert len(questions) == 10
        assert d["system"] != "meetai" or all(
            r["route"] == "topic_context" for r in questions
        )
        throughput = sum(r["ingestion"]["tokens"] for r in d["records"]) / sum(
            r["ingestion"]["wall_s"] for r in d["records"]
        )
        report[d["system"]] = dict(
            rollup(questions),
            by_question={
                q["id"]: {
                    k: q[k]
                    for k in (
                        "correctness",
                        "evidence_recall",
                        "official_span_recall",
                        "matched",
                        "gold_units",
                        "abstained",
                        "atom_count",
                        "unsupported",
                        "citations_supported",
                        "cpu_s",
                        "context_tokens",
                        "llm_calls",
                    )
                }
                for q in questions
            },
            official_span_recall=mean(r["official_span_recall"] for r in questions),
            median_s=median(r["cold_repeats_s"][0] for r in questions),
            cpu_s=sum(r["cpu_s"] for r in questions),
            cpu_mean_cores=sum(r["cpu_s"] for r in questions)
            / sum(r["cold_repeats_s"][0] for r in questions),
            context_tokens=mean(r["context_tokens"] for r in questions),
            prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in questions),
            generated_tokens=sum(r["usage"]["completion_tokens"] for r in questions),
            llm_calls=sum(r["llm_calls"] for r in questions),
            ingest_tokens_s=throughput,
            peak_rss_mib=max(r["rss_mib"] for r in d["records"]),
        )
    report["hardware"] = paired("topic")[0]["hardware"]
    scale = {}
    for d in paired("scale"):
        variants = [r for r in d["records"] if r["name"].startswith("scale-20000.")]
        assert len(d["records"]) == 9 and len(variants) == 3
        assert all(
            [(r["answer_digest"], r["evidence_ids"]) for r in variants[0]["queries"]]
            == [(r["answer_digest"], r["evidence_ids"]) for r in probe["queries"]]
            for probe in variants
        )
        assert (
            next(r for r in d["records"] if r["name"] == "scale-turns.txt")[
                "ingestion"
            ]["turns"]
            == 20000
        )
        scale[d["system"]] = {
            "cases": sum(len(r["queries"]) for r in d["records"]),
            "query_cpu_s": sum(q["cpu_s"] for r in d["records"] for q in r["queries"]),
            "query_wall_s": sum(
                q["cold_repeats_s"][0] for r in d["records"] for q in r["queries"]
            ),
            "ingest_cpu_s": sum(r["ingestion"]["cpu_s"] for r in d["records"]),
            "maximum_rss_mib": max(r["rss_mib"] for r in d["records"]),
        }
    report["scale"] = scale
    report["format_parity"] = ["TXT", "Markdown", "text-layer PDF"]
    write(RESULTS / "scores.json", report)


def main():
    command = argparse.ArgumentParser(description=__doc__)
    action = command.add_mutually_exclusive_group(required=True)
    action.add_argument("--hydrate", action="store_true")
    action.add_argument("--input-hashes", action="store_true")
    action.add_argument("--score", action="store_true")
    action.add_argument("--run", choices=("topic", "scale"))
    command.add_argument("--system", choices=("baseline", "meetai"))
    args = command.parse_args()
    if args.hydrate:
        hydrate()
    elif args.input_hashes:
        import json

        print(json.dumps(inputs(), indent=2))
    elif args.score:
        score()
    elif args.system:
        if args.run == "topic":
            hydrate()
        run(args.run, args.system)
    else:
        command.error("--system is required when measuring")


if __name__ == "__main__":
    main()
