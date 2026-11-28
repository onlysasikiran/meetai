"""Run or restore paired Phase 4 measurements. Real answer text stays in encrypted packets."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tarfile
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .data import ROOT, WORK
from .phase4_data import ELITR, QMSUM, STRESS, panel

OUT = ROOT / "results/phase4/checkpoints"
SCRATCH = WORK / "phase4"
FRESH = [*("el-" + n for n in ELITR), *QMSUM, *("fresh-" + str(n) for n in STRESS)]
PRIOR = [
    "prior-" + n
    for n in [
        "meeting_en_test2_001",
        "meeting_en_test2_002",
        "meeting_en_test2_003",
        "Bed003",
        "Bmr006",
        "ES2004a",
        "test-s81037",
        "test-s24911",
    ]
]
SCALE = [
    "scale-" + str(n) for n in (5000, 20000, 50000, 100000, 250000, 500000, "turns")
]
BATCHES = [*FRESH, *PRIOR, "bank", *SCALE]
CONFIGS = {"baseline": "baseline", "meetai": "meetai-final"}
RESULTS = ["baseline.json", "meetai.json"]
WARM_REPEATS = 5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def inputs():
    configs = [
        "baseline",
        "meetai-final",
        "assets",
        "meetai-assets",
        "phase3-assets",
        "phase4-assets",
        "phase3-gold",
        "phase3-protocol",
        "phase4-gold",
        "phase4-protocol",
    ]
    paths = [
        *(f"configs/{k}.json" for k in configs),
        "requirements.lock",
        "scripts/assets.py",
        "bench/data.py",
        "bench/metrics.py",
        "bench/phase3_data.py",
        "bench/phase3_scale.py",
        "bench/phase4_data.py",
        "bench/phase4.py",
        "configs/phase3-review-public.pem",
    ]
    paths += [
        "meetai/" + p.name
        for p in sorted((ROOT / "meetai").glob("*.py"))
        if p.name not in {"web.py", "interface.py", "__main__.py"}
    ]
    return {p: sha(ROOT / p) for p in paths}


def protocol():
    freeze = read(ROOT / "configs/phase4-freeze.json")
    current = inputs()
    if current != freeze["files"]:
        raise ValueError("Phase 4 experiment inputs changed after freezing")
    return hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()


def complete(batch, fingerprint):
    output = OUT / batch
    try:
        meta = read(output / "done.json")
        expected = set(RESULTS) | (
            {"review.cms"} if batch != "bank" and batch not in SCALE else set()
        )
        return (
            meta["protocol"] == fingerprint
            and meta["batch"] == batch
            and set(meta["files"]) == expected
            and all(
                sha(output / name) == digest for name, digest in meta["files"].items()
            )
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def hardware():
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return dict(
        cpu=cpu,
        cpus=len(os.sched_getaffinity(0)),
        system=platform.platform(),
        python=platform.python_version(),
        packages={
            p: version(p)
            for p in ("llama-cpp-python", "onnxruntime", "numpy", "tokenizers", "pypdf")
        },
    )


def scale_work(batch, models):
    from .data import save_transcript
    from .phase3_scale import pdf_transcript, tier

    label = batch.removeprefix("scale-")
    target = "turns" if label == "turns" else int(label)
    if target == "turns":
        rows, cases, count = tier(models, turns=20000)
    else:
        rows, cases, count = tier(models, target=target)
    txt = save_transcript(batch, rows)
    paths = [txt]
    if target == 20000:
        md, pdf = txt.with_suffix(".md"), txt.with_suffix(".pdf")
        md.write_text(
            "# Dispatch meeting\n\n"
            + "\n".join(f"- **{s}:** {text}" for s, text in rows)
            + "\n"
        )
        pdf_transcript(pdf, txt.read_text().splitlines())
        paths += [md, pdf]
    for path in paths:
        from meetai.text import read_turns

        assert read_turns(path) == rows
        yield path.name, "Scale", path, [cases[2], cases[3]], "scale", count, len(rows)


def measurement(system, batch, directory):
    from meetai.models import Models
    from meetai.pipeline import answer
    from meetai.retrieval import Cache, Index

    from .metrics import evidence_score, fingerprint

    cfg_file = ROOT / "configs" / (CONFIGS[system] + ".json")
    cfg = read(cfg_file)
    h = hardware()
    threads = min(cfg["threads"], h["cpus"])
    before = perf_counter()
    models = Models(ROOT / ".assets/models", threads, cfg["window"])
    if system == "meetai":
        _ = models.nli
    startup = perf_counter() - before
    data = dict(
        system=system,
        config=sha(cfg_file),
        hardware=h,
        threads=threads,
        startup_s=startup,
        queries=[],
        ingestion={},
        warm_repeats=WARM_REPEATS,
    )
    private = {}
    if batch in SCALE:
        workload = scale_work(batch, models)
    else:
        workload = ((*w, None, None) for w in panel(batch))
    with TemporaryDirectory(dir=directory) as temp:
        cache = Cache(Path(temp) / "index.sqlite")
        try:
            for (
                meeting,
                dataset,
                path,
                cases,
                split,
                expected_tokens,
                expected_turns,
            ) in workload:
                idx = Index.build(path, models, cfg, cache)
                # Size variants use fresh isolated indexes even if their normalized contents agree.
                assert not idx.ingest["cache_hit"]
                if expected_tokens is not None:
                    assert (
                        idx.tokens == expected_tokens
                        and len(idx.turn_parts) == expected_turns
                    )
                data["ingestion"][meeting] = dict(
                    idx.ingest, source_sha256=sha(path), dataset=dataset
                )
                lookup = {line.id: line.render() for line in idx.lines}
                signatures = {}
                for q in cases:
                    now = perf_counter()
                    ans = answer(idx, q["question"], models, cfg, cache)
                    cold = perf_counter() - now
                    assert (
                        not ans["cache_hit"] and ans["context_tokens"] <= cfg["budget"]
                    )
                    assert ans["llm_calls"] in ({1} if system == "baseline" else {0, 1})
                    assert all(
                        set(c["cites"]) <= set(ans["ids"]) for c in ans["claims"]
                    )
                    digest = fingerprint(ans["claims"])
                    warm = []
                    if split != "scale":
                        for _ in range(WARM_REPEATS):
                            now = perf_counter()
                            hit = answer(idx, q["question"], models, cfg, cache)
                            warm.append(perf_counter() - now)
                            assert (
                                hit["cache_hit"]
                                and hit["llm_calls"] == 0
                                and fingerprint(hit["claims"]) == digest
                            )
                    signature = dict(ids=ans["ids"], answer_digest=digest)
                    row = dict(
                        id=q["id"],
                        meeting=meeting,
                        dataset=dataset,
                        split=split,
                        category=q["category"],
                        gold_units=len(q["facts"]),
                        claim_lines=len(ans["claims"]),
                        abstained=ans["abstained"],
                        context_tokens=ans["context_tokens"],
                        llm_calls=ans["llm_calls"],
                        usage=ans["usage"],
                        evidence_recall=evidence_score(
                            q["evidence"], ans["complete_turns"]
                        ),
                        stage_s=ans["timings"],
                        cold_repeats_s=[cold],
                        warm_s=warm,
                        route=ans.get("trace", {}).get("route", "standard"),
                        **signature,
                    )
                    if split == "scale":
                        row.update(claims=ans["claims"], gold=q["facts"])
                        signatures[q["id"]] = signature
                    else:
                        private[q["id"]] = dict(
                            question=q["question"],
                            reference=q["reference"],
                            facts=q["facts"],
                            evidence=q["evidence"],
                            claims=ans["claims"],
                            cited={
                                r: lookup[r] for c in ans["claims"] for r in c["cites"]
                            },
                        )
                    data["queries"].append(row)
                    print(
                        system,
                        meeting,
                        q["id"],
                        ans["llm_calls"],
                        round(cold, 3),
                        flush=True,
                    )
                if batch == "scale-20000":
                    if path.suffix == ".txt":
                        reference = signatures
                    elif signatures != reference:
                        raise ValueError(
                            "Input format changed the exact answers or evidence IDs"
                        )
        finally:
            cache.close()
    assert data["ingestion"]
    data["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    write(directory / (system + ".json"), data)
    if private:
        write(directory / "private" / (system + ".json"), private)


def pair(batch):
    from .metrics import fingerprint

    fingerprint_value = protocol()
    if complete(batch, fingerprint_value):
        print("Reusing", batch)
        return
    SCRATCH.mkdir(parents=True, exist_ok=True)
    output = OUT / batch
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SCRATCH) as folder:
        directory = Path(folder)
        order = list(CONFIGS)
        if int(hashlib.sha256(batch.encode()).hexdigest(), 16) % 2:
            order.reverse()
        for name in order:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.phase4",
                    "--batch",
                    batch,
                    "--system",
                    name,
                    "--output",
                    folder,
                ],
                check=True,
            )
        left, right = [read(directory / p) for p in RESULTS]
        assert (
            left["hardware"] == right["hardware"]
            and left["threads"] == right["threads"]
        )
        assert [(r["id"], r["meeting"]) for r in left["queries"]] == [
            (r["id"], r["meeting"]) for r in right["queries"]
        ]
        for name, src in left["ingestion"].items():
            other = right["ingestion"][name]
            assert all(src[k] == other[k] for k in ("source_sha256", "tokens", "turns"))
        for result in (left, right):
            for row in result["queries"]:
                if row["split"] == "scale":
                    assert fingerprint(row["claims"]) == row["answer_digest"]
        files = RESULTS.copy()
        if (directory / "private").is_dir():
            with tarfile.open(directory / "review.tar.gz", "w:gz") as archive:
                for p in sorted((directory / "private").glob("*.json")):
                    archive.add(p, arcname=p.name)
            envelope = "review.cms"
            subprocess.run(
                [
                    "openssl",
                    "cms",
                    "-encrypt",
                    "-binary",
                    "-aes-256-cbc",
                    "-outform",
                    "DER",
                    "-in",
                    str(directory / "review.tar.gz"),
                    "-out",
                    str(directory / envelope),
                    str(ROOT / "configs/phase3-review-public.pem"),
                ],
                check=True,
            )
            files.append(envelope)
        for filename in files:
            (directory / filename).replace(output / filename)
        write(
            output / "done.json",
            dict(
                batch=batch,
                protocol=fingerprint_value,
                order=order,
                workflow=os.getenv("GITHUB_RUN_ID"),
                source_commit=os.getenv("GITHUB_SHA"),
                files={f: sha(output / f) for f in files},
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--pending", action="store_true")
    action.add_argument("--batch", choices=BATCHES)
    action.add_argument("--input-hashes", action="store_true")
    p.add_argument("--system", choices=CONFIGS)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.input_hashes:
        print(json.dumps(inputs(), indent=2))
    elif a.pending:
        current = protocol()
        print(json.dumps([batch for batch in BATCHES if not complete(batch, current)]))
    elif a.system and a.output:
        measurement(a.system, a.batch, a.output)
    elif not a.system and not a.output:
        pair(a.batch)
    else:
        p.error("--system and --output must be used together")


if __name__ == "__main__":
    main()
