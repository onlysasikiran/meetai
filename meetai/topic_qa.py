"""Preserve standard evidence and recover adjacent dialogue for topic questions."""

import re
from time import perf_counter

from .models import validate

TOPIC = re.compile(
    r"^(?:summari[sz]e|give (?:an? )?(?:summary|overview)|"
    r"(?:what|how)\b.{0,110}\b(?:discuss\w*|talk\w* about|said about|say about|main (?:topic|purpose)))\b",
    re.I,
)


def is_topic(question):
    return TOPIC.search(question.strip()) is not None


def select_topic_evidence(index, question, models, cfg):
    """Keep every standard source fragment, then fill remaining token room."""
    ranking, timings = index.rank(question, models, cfg)
    start = perf_counter()
    context, original_ids = index.pack(ranking, cfg, models)
    budget = cfg["budget"]
    size = len(models.tokens(context))
    seeds = ranking[: cfg["top_k"]]
    adjacent = [j for i in seeds for j in (i - 1, i + 1) if 0 <= j < len(index.chunks)]
    candidates = list(dict.fromkeys(adjacent + ranking))
    positions = {line.id: i for i, line in enumerate(index.lines)}
    keep = {positions[ref] for ref in original_ids}
    seen = {(index.lines[i].speaker, index.lines[i].text.casefold()) for i in keep}
    added = []
    for child in candidates[: cfg["pool"]]:
        for i in index.chunks[child]:
            if i in keep:
                continue
            line = index.lines[i]
            key = line.speaker, line.text.casefold()
            if key in seen:
                continue
            cost = len(models.tokens(line.render() + "\n"))
            if size + cost <= budget:
                added.append(i)
                seen.add(key)
                size += cost

    while added:
        ordered = sorted(keep.union(added))
        text = "\n".join(index.lines[i].render() for i in ordered)
        if len(models.tokens(text)) <= budget:
            context = text
            ids = [index.lines[i].id for i in ordered]
            break
        added.pop()
    else:
        ids = original_ids
    timings["assembly_s"] = perf_counter() - start
    return context, ids, timings, len(ids) - len(original_ids)


def predict(index, question, models, cfg):
    context, ids, timings, added = select_topic_evidence(index, question, models, cfg)
    at = perf_counter()
    raw, usage = models.generate(question, context, cfg["max_output"])
    timings["generation_s"] = perf_counter() - at
    at = perf_counter()
    result = validate(raw, set(ids))
    claims = [
        c for c in result["claims"] if c["text"].strip(". ").casefold() != "unknown"
    ]
    result.update(claims=claims, abstained=not claims)
    timings["validation_s"] = perf_counter() - at
    return dict(
        result,
        ids=ids,
        complete_turns=index.complete_turns(ids),
        context_tokens=len(models.tokens(context)),
        usage=usage,
        llm_calls=1,
        cache_hit=False,
        timings=timings,
        trace={
            "route": "topic_context",
            "budget": cfg["budget"],
            "extra_fragments": added,
        },
    )
