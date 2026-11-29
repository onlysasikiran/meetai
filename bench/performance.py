"""Replay all three released QA cohorts and measure the full index lifecycle."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

from meetai.interface import answer_request, public_result, system_settings
from meetai.models import Models
from meetai.retrieval import Cache, Index

from .data import ROOT, WORK
from .enhancements import hydrate as hydrate_topics
from .enhancements import large_meetings, topic_meetings
from .metrics import evidence_score, fingerprint
from .phase4 import hardware, read, sha, write
from .phase4_release import hydrate as hydrate_release
from .phase4_release import workload as release_meetings

OUT = ROOT / "results/performance"
PRIVATE = WORK / "performance"
ROSTERS = {"followup": 14, "topics": 10, "scale": 18}
SYSTEMS = ("baseline", "meetai")
EDIT_ROWS = {"scale-20000.txt", "scale-turns.txt"}
FILES = (
    *sorted((ROOT / "meetai").glob("*.py")),
    ROOT / "bench/performance.py",
    ROOT / "bench/enhancements.py",
    ROOT / "bench/phase4.py",
    ROOT / "bench/phase4_release.py",
    ROOT / "bench/phase3_scale.py",
    ROOT / "requirements.lock",
    *(
        ROOT / "configs" / name
        for name in (
            "baseline.json",
            "meetai-current.json",
            "assets.json",
            "meetai-assets.json",
            "topic-audit-assets.json",
            "topic-audit-gold.json",
            "phase4-release-assets.json",
            "phase4-release-gold.json",
        )
    ),
)


def freeze():
    return {str(path.relative_to(ROOT)): sha(path) for path in FILES}


def ram():
    keys = {"VmRSS": "rss_mib", "VmHWM": "process_peak_mib"}
    result = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            result[keys[key]] = int(value.split()[0]) / 1024
    return result


def measure(call):
    start, cpu = perf_counter(), process_time()
    value = call()
    elapsed, consumed = perf_counter() - start, process_time() - cpu
    return value, {"wall_s": elapsed, "cpu_s": consumed, **ram()}


def workloads(scope, models):
    if scope == "followup":
        for name, dataset, path, cases in release_meetings():
            yield name, dataset, path, cases, None, None
    elif scope == "topics":
        for name, path, cases, tokens, turns in topic_meetings():
            yield name, "QMSum", path, cases, tokens, turns
    else:
        for name, path, cases, tokens, turns in large_meetings(models):
            yield name, "MeetAI-Stress", path, cases, tokens, turns


def ingest(path, models, cfg, cache, previous=None):
    index, timing = measure(
        lambda: Index.build(path, models, cfg, cache, previous=previous)
    )
    return index, {**index.ingest, **timing}


def edited(path, models, cfg, cache, first, folder):
    changed = Path(folder) / path.name
    add = "".join(
        f"Clerk: The additional minutes list was filed as addendum {n}.\n"
        for n in range(1, 11)
    )
    changed.write_text(path.read_text().rstrip() + "\n" + add, encoding="utf-8")
    updated, row = ingest(changed, models, cfg, cache, first)
    assert updated.key != first.key and row["mode"] == "build"
    assert row["turns"] == first.ingest["turns"] + 10
    assert row["embedded_chunks"] + row["reused_embedding_chunks"] == row["chunks"]
    return row


def question(index, models, cfg, cache, case, synthetic):
    def get_result():
        answer = answer_request(index, case["question"], models, cfg, cache)
        return answer, public_result(answer, index)

    (ans, view), timing = measure(get_result)
    digest = fingerprint(view["claims"])
    assert not ans["cache_hit"] and ans["context_tokens"] <= cfg["budget"]
    assert all(set(c["cites"]) <= set(ans["ids"]) for c in view["claims"])
    replay = []
    for _ in range(5):
        (hit, public), warm = measure(get_result)
        assert (
            hit["cache_hit"]
            and hit["llm_calls"] == 0
            and fingerprint(public["claims"]) == digest
        )
        replay.append(warm)
    usage = ans["usage"]
    row = {
        "id": case["id"],
        "answer_digest": digest,
        "claim_lines": len(view["claims"]),
        "gold_units": len(case["facts"]),
        "abstained": ans["abstained"],
        "evidence_recall": evidence_score(case["evidence"], ans["complete_turns"]),
        "evidence_ids": ans["ids"],
        "context_tokens": ans["context_tokens"],
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "llm_calls": ans["llm_calls"],
        "route": ans.get("trace", {}).get("route", "standard"),
        "fresh": timing,
        "replays": replay,
        "components_s": ans["timings"],
        "cold_repeats_s": [timing["wall_s"]],
        "warm_s": [x["wall_s"] for x in replay],
    }
    if "official" in case:
        official = {
            t for lo, hi in case["official"] for t in range(int(lo) + 1, int(hi) + 2)
        }
        row["official_span_recall"] = len(
            official.intersection(ans["complete_turns"])
        ) / len(official)
    if synthetic:
        row.update(
            question=case["question"],
            expected=case["facts"],
            claims=ans["claims"],
            cited_evidence=evidence_score(
                case["evidence"], {v["turn"] for v in view["evidence"].values()}
            ),
        )
    private = {
        **case,
        "answer_digest": digest,
        "claims": view["claims"],
        "cited": view["evidence"],
    }
    return row, private


def load_models(cfg, system, threads):
    models = Models(ROOT / ".assets/models", threads, cfg["window"])
    if system == "meetai":
        _ = models.nli
    return models


def run(scope, system):
    cfg = system_settings(system)
    env = hardware()
    env["threads"] = min(cfg["threads"], env["cpus"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
        env[name] = os.environ.get(name)
    protocol = freeze()
    path = OUT / f"{scope}-{system}.json"
    private_path = PRIVATE / f"{scope}-{system}-review.json"
    meta = {"system": system, "scope": scope, "inputs": protocol, "hardware": env}
    data = read(path) if path.is_file() else {**meta, "records": {}, "done": False}
    if any(data[key] != value for key, value in meta.items()):
        raise ValueError(f"{path} belongs to a different host or source revision")
    if data["done"]:
        print("Already completed", path.name)
        return
    reviews = read(private_path) if private_path.is_file() else {}
    models, startup = measure(lambda: load_models(cfg, system, env["threads"]))
    data["startup"] = startup
    for name, source, transcript, cases, tokens, turns in workloads(scope, models):
        source_hash = sha(transcript)
        if name in data["records"]:
            assert data["records"][name]["sha256"] == source_hash
            continue
        with TemporaryDirectory() as folder:
            cache = Cache(Path(folder) / "index.sqlite")
            try:
                index, first = ingest(transcript, models, cfg, cache)
                assert first["mode"] == "build"
                if tokens is not None:
                    assert first["tokens"] == tokens
                if turns is not None:
                    assert first["turns"] == turns
                # Persistent disk and living process reopens are distinct user paths.
                on_disk, reopened = ingest(transcript, models, cfg, cache)
                assert reopened["mode"] == "disk" and on_disk.key == index.key
                del on_disk
                memory_index, memory = ingest(transcript, models, cfg, cache, index)
                assert memory["mode"] == "memory" and memory_index.lines is index.lines
                del memory_index
                query_rows = []
                for case in cases:
                    q, private = question(
                        index, models, cfg, cache, case, source == "MeetAI-Stress"
                    )
                    query_rows.append(q)
                    reviews[case["id"] + "/" + q["answer_digest"]] = private
                    print(
                        scope,
                        system,
                        name,
                        q["id"],
                        round(q["fresh"]["wall_s"], 4),
                        flush=True,
                    )
                append = (
                    edited(transcript, models, cfg, cache, index, folder)
                    if name in EDIT_ROWS
                    else None
                )
                record = {
                    "dataset": source,
                    "sha256": source_hash,
                    "first": first,
                    "disk": reopened,
                    "memory": memory,
                    "append_10_turns": append,
                    "queries": query_rows,
                }
            finally:
                cache.close()
        print(
            scope,
            system,
            name,
            "build",
            round(first["wall_s"], 3),
            "edit",
            round(append["wall_s"], 3) if append else None,
            flush=True,
        )
        data["records"][name] = record
        write(private_path, reviews)
        write(path, data)
    assert sum(len(r["queries"]) for r in data["records"].values()) == ROSTERS[scope]
    data["done"] = True
    write(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hydrate", action="store_true")
    parser.add_argument("--scope", choices=ROSTERS)
    parser.add_argument("--system", choices=SYSTEMS)
    args = parser.parse_args()
    if args.hydrate:
        hydrate_topics()
        hydrate_release()
    elif args.scope and args.system:
        run(args.scope, args.system)
    else:
        parser.error("use --hydrate or provide --scope and --system")


if __name__ == "__main__":
    main()
