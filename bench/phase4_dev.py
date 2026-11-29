"""Measure open-question context alternatives using the original development roster."""

import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from meetai.evidence_qa import broad_context, claimed_fields, explicit
from meetai.linked_index import names
from meetai.models import Models
from meetai.retrieval import Cache, Index

from .data import ROOT, WORK, load
from .metrics import evidence_score
from .phase3_dev import config
from .run import write

PROBES = {"el-001-3", "el-001-5", "qm-Bed004-2", "qm-Bed004-3", "qm-ES2002a-5"}


def main():
    destination = WORK / "phase4"
    destination.mkdir(parents=True, exist_ok=True)
    baseline, final = config("baseline"), config("meetai-final")
    variants = {
        "baseline": baseline,
        **{
            f"{kind}-{pool}": dict(final, qa_pack=kind, qa_pool=pool)
            for kind in ("parent", "windows")
            for pool in (12, 24, 36)
        },
    }
    models = Models(
        ROOT / ".assets/models",
        baseline["threads"],
        baseline["window"],
        vocab_only=True,
    )
    rows = {name: [] for name in variants}
    checks = []
    with TemporaryDirectory(dir=destination) as folder:
        cache = Cache(Path(folder) / "index.sqlite")
        try:
            for meeting, dataset, path, cases in load("tune"):
                idx = Index.build(path, models, final, cache)
                for case in cases:
                    q = case["question"]
                    if case["id"] in PROBES:
                        print(meeting, case["id"], q, case["facts"], flush=True)
                    direct = explicit(
                        idx,
                        q,
                        claimed_fields(q),
                        (idx.focus(q) & names(q)) or idx.focus(q),
                    )
                    if direct:
                        checks.append({"id": case["id"], "matches": direct})
                    for name, cfg in variants.items():
                        if name == "baseline":
                            rank, times = idx.rank(q, models, cfg)
                            ctx, ids = idx.pack(rank, cfg, models)
                        else:
                            ctx, ids, times, _ = broad_context(idx, q, models, cfg)
                        score = evidence_score(
                            case["evidence"], idx.complete_turns(ids)
                        )
                        rows[name].append(
                            {
                                "id": case["id"],
                                "dataset": dataset,
                                "recall": score,
                                "tokens": len(models.tokens(ctx)),
                                "seconds": sum(times.values()),
                            }
                        )
                print("Completed", meeting, flush=True)
        finally:
            cache.close()
    summary = {}
    for name, trials in rows.items():
        paired = [
            t
            for t in trials
            if t["recall"] is not None and t["dataset"] != "MeetAI-Stress"
        ]
        summary[name] = {
            "real_recall": mean(r["recall"] for r in paired),
            "qmsum_recall": mean(
                r["recall"] for r in paired if r["dataset"] == "QMSum"
            ),
            "tokens": mean(r["tokens"] for r in trials),
            "retrieval_s": mean(r["seconds"] for r in trials),
        }
    print(json.dumps(summary, indent=2))
    write(
        destination / "development.json",
        dict(summary=summary, rows=rows, explicit_checks=checks),
    )


if __name__ == "__main__":
    main()
