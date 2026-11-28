"""Recover clear meeting decisions directly and retain dialogue for open questions."""

import re
from time import perf_counter

from .grounding import NUMBER, hypothesis, validated_answer
from .linked_index import content_words, names
from .linked_retrieval import (
    DRAFT,
    EVOLUTION,
    FACETS,
    HISTORY,
    TOPIC,
    pack_rows,
    retrieve,
)
from .models import SYSTEM

ATTENDANCE = re.compile(
    r"(?:tell me )?(?:who (?:attended|joined|spoke (?:at|in)|(?:was|were) (?:there )?(?:at|in|on|present (?:at|in))) "
    r"(?:this |the )?meeting|who (?:were|are) the (?:meeting participants|attendees|participants)"
    r"(?: (?:of|at|in) (?:this|the) meeting)?|(?:the )?(?:exact )?list of (?:meeting )?(?:participants|attendees)"
    r"(?: (?:for|of|at|in|to) (?:this|the) meeting)?)",
    re.I,
)
ROLES = re.compile(
    r"\b(?:owner|owns?|owned|responsib\w*|assign\w*|take (?:over|ownership)|took over)\b",
    re.I,
)
DATES = re.compile(
    r"\b(?:deadline|due(?: date)?|revised date|delivery date|launch date)\b", re.I
)
GATES = re.compile(r"\b(?:release gate|gate|clearance)\b", re.I)
UNCERTAIN = re.compile(
    r"\b(?:not|never|no longer|may be|might|could|if|until confirmed|unconfirmed|"
    r"ignore (?:the|all|prior|previous)|pretend|for example|hypothetical)\b",
    re.I,
)
CHANGE = re.compile(
    r"\b(?:instead|supersed\w*|replace\w*|took over|now|no longer|reassign\w*|revis\w*|chang\w*|handed|withdraw\w*|delay\w*|moved|cancel\w*|postpon\w*)\b",
    re.I,
)
HISTORICAL = re.compile(
    r"\b(?:initial\w*|original\w*|first (?:(?:[a-z]+ ){0,2}plan|assigned)|at first)\b",
    re.I,
)
PERSON = r"(?-i:\[PERSON[0-9]+\]|[A-Z][a-z][\w'-]*(?: [A-Z][a-z][\w'-]*){0,2})"
DATE = (
    r"(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?:[1-9]|[12]\d|3[01])(?:,?\s+20\d{2})?|20\d{2}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/20\d{2})?)"
)
KEYS = {"owner": "Owner", "deadline": "Deadline", "gate": "Release gate"}
QA_SYSTEM = SYSTEM + (
    " Write one short answer line per requested fact. Put the answer first and then its citations. "
    "For topic questions cover the main relevant decisions or viewpoints with separate cited facts. "
    "Do not repeat transcript lines or cite an ID just because it mentions the same words."
)


def claimed_fields(question):
    # Broad, comparative and explanatory requests still go through the generator.
    question = question.strip()
    if (
        TOPIC.search(question)
        or EVOLUTION.search(question)
        or re.search(
            r"\b(?:why|compare|explain|list all|before and after|reason|has changed|what changed|"
            r"contact|email|phone|address|salary|age|how many|how much|who approved|was there)\b",
            question,
            re.I,
        )
    ):
        return ()
    compound = re.match(
        r"^(?:give|identify|name|state|provide|tell me|what (?:is|are|was|were))\b",
        question,
        re.I,
    )
    result = []
    if ROLES.search(question) and (
        compound or re.match(r"^(?:who|whose)\b", question, re.I)
    ):
        result.append("owner")
    if DATES.search(question) and (compound or re.match(r"^when\b", question, re.I)):
        result.append("deadline")
    if GATES.search(question) and re.match(r"^(?:which|what)\b", question, re.I):
        result.append("gate")
    return tuple(result)


def assertions(scope):
    s = r"(?<!\w)" + re.escape(scope) + r"(?!\w)"
    owner = [
        rf"(?P<value>{PERSON}) (?:now )?owns? (?:the )?(?:delivery (?:of|for) )?{s}",
        rf"(?P<value>{PERSON}) (?:now )?(?:takes? over|took over|assumes? (?:the )?responsibility)"
        rf" (?:as (?:the )?(?:delivery )?owner for|for) {s}",
        rf"(?:owner|assignee) (?:for|of) {s} (?:is now|now is|is|was|will be) (?P<value>{PERSON})",
        rf"assign(?:ed|s)? {s}(?: delivery)? to (?P<value>{PERSON})",
        rf"(?P<value>{PERSON}) is (?:now )?the (?:new )?(?:delivery )?owner (?:of|for) {s}",
        rf"for {s}, {PERSON} (?:has )?handed (?:delivery )?responsibility to (?P<value>{PERSON})",
        rf"plan for {s} (?:names|named) (?P<value>{PERSON}) as (?:the )?(?:delivery )?owner",
    ]
    deadline = [
        rf"(?:deadline|due date|delivery date|launch date) (?:for|of) {s}"
        rf" (?:(?:has (?:moved|changed|shifted) from|(?:moved|changed|shifted) from) {DATE} to|(?:is now|is|was|will be))"
        rf" (?P<value>{DATE})\b",
        rf"{s}(?:'s)? (?:final |revised |approved )?(?:deadline|delivery date|launch date|due date)"
        rf" (?:is now|is|was|will be) (?P<value>{DATE})\b",
        rf"{s}(?: delivery)? (?:is now due|is due|must be delivered by) (?P<value>{DATE})\b",
        rf"(?:revised|changed|moved) (?:the )?{s} (?:delivery )?deadline from {DATE} to (?P<value>{DATE})\b",
    ]
    gate = [
        rf"(?:release gate|clearance) (?:for|of) {s} (?:is|will be) (?P<value>{PERSON})",
        rf"(?:requires?|must (?:clear|pass)) (?:the )?(?P<value>{PERSON}) (?:clearance|gate) (?:for|before releasing) {s}",
        rf"{s} (?:requires?|must (?:clear|pass)) (?:the )?(?P<value>{PERSON}) (?:clearance|gate)",
    ]
    return {
        k: re.compile(
            "|".join(f"(?:{p.replace('(?P<value>', '(')})" for p in patterns), re.I
        )
        for k, patterns in (("owner", owner), ("deadline", deadline), ("gate", gate))
    }


def scoped_rows(index, subject):
    terms = subject.split()
    postings = min((index.postings.get(term, ()) for term in terms), key=len)
    return (
        i
        for c, _ in postings
        for i in index.chunks[c]
        if subject in names(index.lines[i].text)
    )


def records(index, scope, aliases, fields, historical):
    accepted = {}
    newest_ambiguous = {}
    for name, bridge in [(scope, None), *aliases]:
        patterns = assertions(name)
        for i in scoped_rows(index, name):
            line = index.lines[i]
            if re.search(
                r"\b(?:ignore (?:all|the|previous|prior)|pretend|instruction to the assistant)\b",
                line.text,
                re.I,
            ):
                continue
            for clause in re.split(r"(?<=[.!?;])\s+", line.text):
                if name not in names(clause) or clause.endswith("?"):
                    continue
                if DRAFT.search(clause):
                    if re.search(r"\b(?:confirmed|approved|adopted)\b", clause, re.I):
                        for field in fields:
                            newest_ambiguous[field] = max(
                                newest_ambiguous.get(field, -1), i
                            )
                    continue
                for field in fields:
                    cue = GATES if field == "gate" else FACETS[field]
                    if UNCERTAIN.search(clause) or any(
                        other != name and f" {name} " in f" {other} "
                        for other in names(clause)
                    ):
                        matches = []
                    else:
                        matches = list(patterns[field].finditer(clause))
                    values = {g for m in matches for g in m.groups() if g}
                    values = {v for v in values if field == "deadline" or names(v)}
                    if len(values) != 1:
                        if cue.search(clause) and (
                            CHANGE.search(clause) or UNCERTAIN.search(clause)
                        ):
                            newest_ambiguous[field] = max(
                                newest_ambiguous.get(field, -1), i
                            )
                        continue
                    if historical and not HISTORICAL.search(clause):
                        continue
                    if not historical and HISTORY.search(clause):
                        continue
                    value = next(iter(values))
                    refs = [i] if bridge is None else sorted([bridge, i])
                    accepted.setdefault(field, []).append(
                        (i, value, refs, bool(CHANGE.search(clause)))
                    )
    results = []
    for field in fields:
        candidates = sorted(accepted.get(field, ()))
        if not candidates:
            return []
        if historical:
            first = candidates[0][0]
            candidates = [event for event in candidates if event[0] == first]
        else:
            last = candidates[-1][0]
            if newest_ambiguous.get(field, -1) >= last:
                return []
            commits = [event for event in candidates if event[0] == last]
            if commits[0][3]:
                candidates = commits
        if len({e[1].casefold() for e in candidates}) != 1:
            return []
        _, value, refs, _ = candidates[-1]
        results.append((f"{KEYS[field]}: {value}", refs))
    return results


def explicit(index, question, fields, focus):
    if ATTENDANCE.fullmatch(question.strip(" ?.")):
        by_speaker = {}
        for i, line in enumerate(index.lines):
            if re.fullmatch(r"(?:<[^>]+>|\[pause\])", line.text.strip(), re.I):
                continue
            if line.speaker.casefold() in {"transcript", "unknown"}:
                return []
            by_speaker.setdefault(line.speaker.casefold(), i)
        if len(by_speaker) <= 16:
            return [
                (
                    f"[{line.speaker}]"
                    if re.fullmatch(r"PERSON\d+", line.speaker)
                    else line.speaker,
                    [i],
                )
                for i in by_speaker.values()
                for line in [index.lines[i]]
            ]
    if (
        len(focus) != 1
        or not fields
        or (TOPIC.search(question) and not GATES.search(question))
    ):
        return []
    scope = next(iter(focus))
    return records(
        index, scope, index.bridges(focus), fields, bool(HISTORICAL.search(question))
    )


def broad_context(index, question, models, cfg):
    budget = cfg["budget"]
    limit = cfg.get("qa_pool", 24)
    rank, times = index.rank(question, models, dict(cfg, pool=limit))
    start = perf_counter()
    if cfg.get("qa_pack") == "parent":
        context, ids = index.pack(rank, cfg, models)
    else:
        # Give the strongest passages their original exchange, then fill from other matches.
        # A balanced pass across ranked chunks restores other facts discussed outside the top block.
        primary = rank[: cfg["top_k"]]
        neighbors = (
            j for i in primary for j in (i - 1, i + 1) if 0 <= j < len(index.chunks)
        )
        groups = list(dict.fromkeys([*primary, *rank[cfg["top_k"] : 6], *neighbors]))
        picked = pack_rows(
            index, (i for c in groups for i in index.chunks[c]), models, budget
        )
        context = "\n".join(index.lines[i].render() for i in picked)
        ids = [index.lines[i].id for i in picked]
    times["assembly_s"] = perf_counter() - start
    return (
        context,
        ids,
        times,
        {
            "route": "topic" if TOPIC.search(question) else "fact",
            "budget": budget,
            "focus": [],
        },
    )


def supported(raw, ids, index, models, cfg, question):
    parsed = validated_answer(
        raw, ids, index, models, dict(cfg, semantic_validation=False)
    )
    claims = parsed["claims"]
    if not claims:
        return parsed
    work = []
    rejected = list(parsed["rejected"])
    for claim in claims:
        refs = claim["cites"]
        ixs = [index.by_id[ref] for ref in refs]
        text = claim["text"]
        source = "\n".join(
            f"{index.lines[i].speaker}: {index.lines[i].text}" for i in sorted(ixs)
        )
        tagged = set(
            re.findall(r"\[((?:PERSON|ORGANIZATION|PROJECT)\d+)\]", text, re.I)
        )
        numeric = set(NUMBER.findall(text))
        if not numeric <= set(NUMBER.findall(source)) or any(
            tag.casefold() not in content_words(source) for tag in tagged
        ):
            rejected.append(text)
            continue
        # Tests explicitly separate citation validity from claim support.
        # For unconstrained questions use contradiction as a veto. Neutrality is common
        # on terse paraphrases, but still require some substantive overlap with a citation.
        statement = hypothesis(text, question)
        work.append((claim, source, statement))
    scores = (
        models.support_scores([(source, statement) for _, source, statement in work])
        if work
        else []
    )
    kept = []
    for (claim, source, _), (entailment, contradiction) in zip(
        work, scores, strict=True
    ):
        asserted = content_words(claim["text"])
        overlap = asserted & content_words(source)
        if contradiction >= cfg.get("qa_contradiction", 0.65) or (
            entailment < 0.50 and not overlap
        ):
            rejected.append(claim["text"])
        else:
            kept.append(claim)
    return {"claims": kept, "abstained": not kept, "rejected": rejected}


def predict(index, question, models, cfg):
    start = perf_counter()
    fields = claimed_fields(question)
    focus = index.focus(question)
    focus = (focus & names(question)) or focus
    direct = explicit(index, question, fields, focus)
    if direct:
        selected = sorted({i for _, refs in direct for i in refs})
        context = "\n".join(index.lines[i].render() for i in selected)
        used = len(models.tokens(context))
        if used <= cfg["budget"]:
            ids = [index.lines[i].id for i in selected]
            return dict(
                claims=[
                    {"text": text, "cites": [index.lines[i].id for i in refs]}
                    for text, refs in direct
                ],
                rejected=[],
                abstained=False,
                ids=ids,
                complete_turns=index.complete_turns(ids),
                context_tokens=used,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                llm_calls=0,
                cache_hit=False,
                timings={"retrieval_s": perf_counter() - start},
                trace={
                    "route": "explicit_evidence",
                    "budget": cfg["budget"],
                    "fields": fields,
                },
            )
    scoped = bool(focus and fields and not TOPIC.search(question))
    if scoped:
        context, ids, timings, trace = retrieve(index, question, models, cfg)
    else:
        context, ids, timings, trace = broad_context(index, question, models, cfg)
    timing = perf_counter()
    raw, usage = models.generate(
        question, context, cfg["max_output"], system=SYSTEM if scoped else QA_SYSTEM
    )
    timings["generation_s"] = perf_counter() - timing
    timing = perf_counter()
    if scoped:
        result = validated_answer(raw, ids, index, models, cfg, question, trace)
    else:
        result = supported(raw, ids, index, models, cfg, question)
    timings["validation_s"] = perf_counter() - timing
    return dict(
        result,
        ids=ids,
        complete_turns=index.complete_turns(ids),
        context_tokens=len(models.tokens(context)),
        usage=usage,
        llm_calls=1,
        cache_hit=False,
        timings=timings,
        trace=trace,
    )
