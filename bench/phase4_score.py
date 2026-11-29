"""Verify published measurements, restore blinded packets, and score completed experiments."""

import argparse
import json
import random
import subprocess
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryFile

from .metrics import fingerprint, rollup
from .phase3_score import intervals, review
from .phase4 import (
    BATCHES,
    CONFIGS,
    FRESH,
    OUT,
    PRIOR,
    ROOT,
    SCALE,
    SCRATCH,
    complete,
    protocol,
    read,
    sha,
    write,
)

RESULTS = OUT.parent


def packets(key):
    current = protocol()
    unique = {}
    for batch in [*FRESH, *PRIOR]:
        if not complete(batch, current):
            continue
        with TemporaryFile() as decrypted:
            subprocess.run(
                [
                    "openssl",
                    "cms",
                    "-decrypt",
                    "-binary",
                    "-inform",
                    "DER",
                    "-in",
                    str(OUT / batch / "review.cms"),
                    "-inkey",
                    str(key),
                ],
                stdout=decrypted,
                check=True,
            )
            decrypted.seek(0)
            with tarfile.open(fileobj=decrypted, mode="r:gz") as archive:
                for system in CONFIGS:
                    member = archive.getmember(system + ".json")
                    if not member.isfile() or member.size > 4_000_000:
                        raise ValueError("Invalid saved review member")
                    private = json.load(archive.extractfile(member))
                    raw = read(OUT / batch / (system + ".json"))
                    for row in raw["queries"]:
                        item = private[row["id"]]
                        if fingerprint(item["claims"]) != row["answer_digest"]:
                            raise ValueError(f"Review digest mismatch for {row['id']}")
                        if item["claims"]:
                            guid = row["id"] + "/" + row["answer_digest"]
                            unique[guid] = {
                                **item,
                                "key": guid,
                                "id": row["id"],
                                "category": row["category"],
                                "dataset": row["dataset"],
                                "meeting": row["meeting"],
                            }
    ordered = list(unique.values())
    random.Random(5800).shuffle(ordered)
    return ordered


def combine(rows):
    if not rows:
        return {}
    mean_latency = mean(row["cold_repeats_s"][0] for row in rows)
    timing_keys = sorted({k for row in rows for k in row["stage_s"] if k != "total_s"})
    return {
        **rollup(rows),
        "cold_p50_s": median(row["cold_repeats_s"][0] for row in rows),
        "cold_mean_s": mean_latency,
        "context_tokens_mean": mean(row["context_tokens"] for row in rows),
        "generations": sum(row["llm_calls"] for row in rows),
        "stage_mean_s": {
            k: mean(row["stage_s"].get(k, 0) for row in rows) for k in timing_keys
        },
        "routes": dict(Counter(row["route"] for row in rows)),
    }


def scores():
    current = protocol()
    missed = [b for b in BATCHES if not complete(b, current)]
    if missed:
        raise ValueError("Missing or invalid checkpoint batches: " + ", ".join(missed))
    labels = read(RESULTS / "reviews.json")
    data = {}
    unsigned = {}
    for system, config in CONFIGS.items():
        data[system] = {b: read(OUT / b / (system + ".json")) for b in BATCHES}
        unsigned[system] = [
            row for b in (*FRESH, *PRIOR) for row in data[system][b]["queries"]
        ]
        assert all(
            d["config"] == sha(ROOT / "configs" / (config + ".json"))
            for d in data[system].values()
        )
    for batch in BATCHES:
        a, b = (data[k][batch] for k in CONFIGS)
        assert (a["hardware"], a["threads"]) == (b["hardware"], b["threads"])
        assert [(q["id"], q["split"], q["meeting"]) for q in a["queries"]] == [
            (q["id"], q["split"], q["meeting"]) for q in b["queries"]
        ]
        assert a["ingestion"].keys() == b["ingestion"].keys()
        for meeting, left in a["ingestion"].items():
            right = b["ingestion"][meeting]
            assert all(
                left[field] == right[field]
                for field in ("tokens", "turns", "source_sha256")
            )
            assert not left["cache_hit"] and not right["cache_hit"]
        for run in (a, b):
            for row in run["queries"]:
                assert row["context_tokens"] <= 1024 and len(row["warm_s"]) == (
                    0 if batch in SCALE else 5
                )
                assert len(row["cold_repeats_s"]) == 1
                if batch in SCALE:
                    assert fingerprint(row["claims"]) == row["answer_digest"]

    final = {}
    reviewed = {}
    for system, rows in unsigned.items():
        reviewed[system] = [review(r, labels) for r in rows]
        new = [r for r in reviewed[system] if r["split"] == "fresh"]
        prior = [r for r in reviewed[system] if r["split"] == "prior"]
        assert len(new) == 35 and len(prior) == 19
        scale = [d for b in SCALE for d in data[system][b]["queries"]]
        assert len(scale) == 18
        for id in {r["id"] for r in scale if "scale-20000." in r["meeting"]}:
            same = [
                r for r in scale if "scale-20000." in r["meeting"] and r["id"] == id
            ]
            assert len(same) == 3
            assert len({(r["answer_digest"], tuple(r["ids"])) for r in same}) == 1
        assert (
            data[system]["scale-turns"]["ingestion"]["scale-turns.txt"]["turns"]
            == 20000
        )
        assert (
            data[system]["scale-500000"]["ingestion"]["scale-500000.txt"]["tokens"]
            >= 500000
        )
        fresh_ingestion = [
            v
            for item in [*FRESH, "bank"]
            for v in data[system][item]["ingestion"].values()
        ]
        tokens = sum(d["tokens"] for d in fresh_ingestion)
        seconds = sum(d["seconds"] for d in fresh_ingestion)
        real = [r for r in new if r["dataset"] != "MeetAI-Stress"]
        final[system] = {
            "fresh": combine(new),
            "fresh_real": combine(real),
            "fresh_real_without_attendance": combine(
                [r for r in real if r["category"] != "attendance"]
            ),
            "fresh_by_dataset": {
                k: combine([r for r in new if r["dataset"] == k])
                for k in sorted({r["dataset"] for r in new})
            },
            "fresh_by_category": {
                k: combine([r for r in new if r["category"] == k])
                for k in sorted({r["category"] for r in new})
            },
            "prior": combine(prior),
            "ingestion_tokens": tokens,
            "ingestion_tokens_s": tokens / seconds,
            "peak_primary_rss_mib": max(
                data[system][b]["peak_rss_mib"] for b in [*FRESH, "bank"]
            ),
            "peak_scale_rss_mib": max(data[system][b]["peak_rss_mib"] for b in SCALE),
        }
    final["fresh_paired_intervals"] = intervals(
        *[[r for r in reviewed[system] if r["split"] == "fresh"] for system in CONFIGS]
    )
    final["verification"] = {
        "valid_pairs": len(BATCHES),
        "fresh_questions": 35,
        "regression_questions": 19,
        "matched_cold_qa": 108,
        "matching_cache_replays": 540,
        "scale_answers": 36,
        "recorded_cpu_models": sorted(
            {run["hardware"]["cpu"] for run in data["meetai"].values()}
        ),
        "format_parity": ["TXT", "MD", "text-layer PDF"],
        "frozen_inputs": len(read(ROOT / "configs/phase4-freeze.json")["files"]),
        "reviewed_output_digests": len(labels),
    }
    write(RESULTS / "scores.json", final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--review-key", type=Path, help="Restore completed blinded review packets"
    )
    a = p.parse_args()
    if a.review_key:
        recovered = packets(a.review_key)
        write(SCRATCH / "blind.json", recovered)
        print(len(recovered), "distinct released answers restored")
    else:
        scores()


if __name__ == "__main__":
    main()
