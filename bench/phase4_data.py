"""New QA meetings and deterministic stress scenarios for the final comparison."""

import json
import random
import re
from zipfile import ZipFile

from .data import RAW, ROOT, save_transcript
from .phase3_data import bank_test, heldout

ELITR = ("004", "005", "006", "007", "008")
QMSUM = ("Bed008", "Bmr014", "Bro004", "ES2011a", "IS1003a")
STRESS = (314159, 273211, 90733)


def elitr(meeting):
    ident = "meeting_en_test2_" + meeting
    with ZipFile(RAW / "elqa.zip") as qa, ZipFile(RAW / "elcorpus.zip") as corp:
        rows = json.loads(qa.read("data/elitr-bench-qa_test2.json", pwd=b"utter"))[
            "meetings"
        ]
        (name,) = [
            p for p in corp.namelist() if f"en/test2/{ident}/transcript_MAN" in p
        ]
        speaker, turns = "Transcript", []
        for line in corp.read(name).decode("utf-8-sig").splitlines():
            match = re.match(r"^\(([^)]+)\)\s*(.*)$", line)
            if match:
                speaker, line = match.groups()
            turns.append((speaker, line.strip() or "[pause]"))
        questions = sorted(
            next(m["questions"] for m in rows if m["id"] == ident),
            key=lambda q: int(q["id"]),
        )[:3]
    return turns, questions


def stress(seed, length=None):
    rng = random.Random(seed)
    project, alias, first, final, gate, before, due, other = {
        314159: (
            "Harbor",
            "Firefly",
            "Mina",
            "Victor",
            "Onyx",
            "October 4",
            "November 7",
            "Harbor West",
        ),
        273211: (
            "Summit",
            "Compass",
            "Renee",
            "Caleb",
            "Jasper",
            "March 1",
            "April 16",
            "Summit North",
        ),
        90733: (
            "Orchard",
            "Backbeat",
            "Noah",
            "Zara",
            "Amber",
            "June 2",
            "August 19",
            "Orchard South",
        ),
    }[seed]
    length = length or {314159: 343, 273211: 911, 90733: 1399}[seed]
    staff = ("Mel", "Jordan", "Avery", "Kai")
    desks = ("licensing", "support", "graphics", "scheduling", "stock", "printing")
    verbs = (
        "closed the file",
        "logged three calls",
        "received a form",
        "checked a receipt",
        "made a copy",
    )
    turns = [
        (
            rng.choice(staff),
            f"Update {i + 1}: the {rng.choice(desks)} group {rng.choice(verbs)} during the morning round.",
        )
        for i in range(length)
    ]
    first_id, alias_id, preview_id, gate_id, handover_id, due_id, shadow_id = (
        round(length * f) for f in (0.05, 0.18, 0.36, 0.56, 0.74, 0.88, 0.96)
    )
    if seed == 314159:
        record = [
            f"The original plan assigned {project} to {first}. The target date was {before}.",
            f"The internal name {alias} refers to {project}.",
            f"The draft to keep {first} in charge of {project} is rejected.",
            f"{alias} must pass the {gate} gate ahead of rollout.",
            f"Confirmed: {final} now owns {project}.",
            f"The revised deadline for {project} is {due}.",
            f"{other} is due {before} and {first} is handling that separate job.",
        ]
    elif seed == 273211:
        record = [
            f"The first operational plan assigned {project} to {first}. Its initial due date was {before}.",
            f"{project} is also known as {alias} on the rollout calendar.",
            f"Someone suggested moving {project} to May 17. The chair declined the proposal.",
            f"Before release, {alias} requires the {gate} clearance.",
            f"{final} takes over as owner for {project} under the approved plan.",
            f"{project}'s approved due date is {due}.",
            f"The owner for {other} is {first}. It follows the earlier deadline.",
        ]
    else:
        record = [
            f"{first} was named in the first plan as the owner of {project}. The original date was {before}.",
            f"The code name {alias} refers to {project}.",
            f"Could {first} take the work back? No decision was made on that idea.",
            f"The release gate for {alias} is {gate}.",
            f"Okay, it is official. {final} is now the delivery owner for {project}.",
            f"Calendar correction. The deadline for {project} has changed from {before} to {due}.",
            f"{other} is a different rollout. Its release gate is Pearl.",
        ]
    for i, body in zip(
        (first_id, alias_id, preview_id, gate_id, handover_id, due_id, shadow_id),
        record,
        strict=True,
    ):
        turns[i - 1] = ("Chair", body)
    cases = [
        (
            "old",
            f"Who was the original owner for {project}?",
            [first],
            [[[first_id]]],
            "historical",
        ),
        (
            "owner",
            f"Who took over ownership for {project}?",
            [final],
            [[[handover_id]]],
            "temporal",
        ),
        (
            "now",
            f"Give the current owner and revised deadline for {project}.",
            [final, due],
            [[[handover_id]], [[due_id]]],
            "temporal",
        ),
        (
            "gate",
            f"Which release gate applies to {project}?",
            [gate],
            [[[alias_id]], [[gate_id]]],
            "multi-hop",
        ),
        (
            "absent",
            f"What approved travel allowance was set for {project}?",
            [],
            [],
            "unanswerable",
        ),
    ]
    return turns, [
        dict(
            id=f"f{seed}-{name}",
            question=q,
            reference=", ".join(facts) or "UNKNOWN",
            facts=facts,
            evidence=groups,
            category=cat,
        )
        for name, q, facts, groups, cat in cases
    ]


def panel(batch):
    gold = json.loads((ROOT / "configs/phase4-gold.json").read_text())
    if batch.startswith("el-"):
        suffix = batch[3:]
        turns, queries = elitr(suffix)
        cases = []
        for q in queries:
            ref = q["groundtruth-answer"]
            key = f"el4-{suffix}-{q['id']}"
            label = gold[key]
            speakers = (
                re.findall(r"\[PERSON\d+\]", ref) if label.get("attendance") else []
            )
            facts = label.get("facts") or speakers or [ref]
            evidence = label.get("evidence")
            if speakers:
                evidence = [
                    [
                        [i]
                        for i, (who, _) in enumerate(turns, 1)
                        if who.strip("[]") == person.strip("[]")
                    ]
                    for person in speakers
                ]
                if any(not group for group in evidence):
                    evidence = None
            cases.append(
                dict(
                    id=key,
                    question=q["question"],
                    reference=ref,
                    facts=facts,
                    evidence=evidence or [],
                    category=label.get("category", "simple"),
                )
            )
        yield (
            batch,
            "ELITR-Bench",
            save_transcript("final-" + suffix, turns),
            cases,
            "fresh",
        )
    elif batch in QMSUM:
        data = json.loads((RAW / (batch + ".json")).read_text())
        q = data["specific_query_list"][0]
        turns = [
            (r["speaker"], r["content"] or "[pause]")
            for r in data["meeting_transcripts"]
        ]
        key = "qm4-" + batch
        label = gold[key]
        case = dict(
            id=key,
            question=q["query"],
            reference=q["answer"],
            facts=label["facts"],
            evidence=label["evidence"],
            category="topic-summary",
            official_ranges=[
                [int(a) + 1, int(b) + 1] for a, b in q["relevant_text_span"]
            ],
        )
        yield batch, "QMSum", save_transcript("final-" + batch, turns), [case], "fresh"
    elif batch.startswith("fresh-"):
        turns, cases = stress(int(batch[6:]))
        yield batch, "MeetAI-Stress", save_transcript(batch, turns), cases, "fresh"
    elif batch.startswith("prior-"):
        for name, ds, path, cases in heldout():
            if batch == f"prior-{name}":
                yield name, ds, path, cases, "prior"
    elif batch == "bank":
        for name, _, path in bank_test():
            yield name, "MeetingBank", path, [], "operational"
    else:
        raise ValueError(f"Unknown batch {batch}")
