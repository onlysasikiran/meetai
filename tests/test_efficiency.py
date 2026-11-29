from meetai.retrieval import Index
from meetai.text import split_turns


def test_large_turn_preserves_text_and_bounds_tokenizer_work():
    text = " ".join(["long source turn with punctuation."] * 2000)
    scanned = 0

    def tokens(value):
        nonlocal scanned
        scanned += len(value)
        return value.split()

    parts = split_turns([("Chair", text, "00:02")], tokens, 80)
    assert len(parts) > 100
    assert " ".join(part.text for part in parts) == text
    assert all(part.turn == 1 and part.timestamp == "00:02" for part in parts)
    assert all(len(part.text.split()) <= 80 for part in parts)
    assert scanned < 20 * len(text)


def test_complete_turns_checks_all_fragments_and_returns_source_order():
    index = object.__new__(Index)
    index.turn_parts = {1: {"1"}, 2: {"2.1", "2.2"}, 20_000: {"20000"}}
    assert index.complete_turns(["20000", "2.1", "1", "bad", "2.1"]) == [1, 20_000]
    assert index.complete_turns(["2.2", "2.1", "800"]) == [2]


def test_topic_context_extends_evidence_within_the_same_limit(tmp_path):
    from test_linked import ModelsDouble, build

    from meetai.interface import answer_request, system_settings
    from meetai.topic_qa import select_topic_evidence

    cfg = dict(system_settings("meetai"), chunk_tokens=25, budget=125)
    models = ModelsDouble()
    body = "\n".join(
        f"Lee: Discussed launch schedule and revised testing slot {i} for this project."
        for i in range(28)
    )
    idx = build(tmp_path / "launch.txt", body, cfg, models)
    question = "Summarize the discussion about the launch schedule."
    ranked, _ = idx.rank(question, models, cfg)
    _, prior = idx.pack(ranked, cfg, models)
    context, ids, _, added = select_topic_evidence(idx, question, models, cfg)
    assert added > 0 and set(prior) < set(ids)
    assert len(models.tokens(context)) <= cfg["budget"]
    assert ids == sorted(ids, key=lambda ref: idx.by_id[ref])
    output = answer_request(idx, question, models, cfg)
    assert output["trace"]["route"] == "topic_context"
    assert output["ids"] == ids and output["llm_calls"] == 1


def test_public_hearing_speaker_labels_preserve_turn_ids(tmp_path):
    from meetai.text import read_turns

    path = tmp_path / "hearing.txt"
    people = [
        "Ms. Jane Verne (City Office, Ind.)",
        "Hon. Alex Bai (Minister of Transit, Infrastructure, Housing, Community and Economic Development)",
    ]
    path.write_text(
        f"{people[0]}: Can you clarify the cost?\n{people[1]}: It is 5 million euros.\n"
    )
    assert read_turns(path) == [
        (people[0], "Can you clarify the cost?"),
        (people[1], "It is 5 million euros."),
    ]


def test_reingestion_reuses_only_identical_encoder_batches(tmp_path):
    import numpy as np
    from test_linked import Encoder, ModelsDouble

    from meetai.interface import system_settings
    from meetai.retrieval import Cache

    class RecordingEncoder(Encoder):
        batch_size = 8

        def __init__(self):
            self.calls = []

        def run(self, items, pair=False):
            self.calls += items
            return super().run(items, pair)

    cfg = dict(system_settings("meetai"), chunk_tokens=11)
    models = ModelsDouble()
    models.dense = RecordingEncoder()
    path = tmp_path / "meeting.txt"
    path.write_text(
        "\n".join(
            f"Sam: Agenda item {i} was reported and discussed." for i in range(24)
        )
    )
    cache = Cache(tmp_path / "indexes.sqlite")
    try:
        initial = Index.build(path, models, cfg, cache)
        models.dense.calls.clear()
        identical = Index.build(path, models, cfg, cache, previous=initial)
        assert identical.ingest["mode"] == "memory" and not models.dense.calls
        assert initial.ingest["mode"] == "build" and identical.lines is initial.lines
        assert Index.build(path, models, cfg, cache).ingest["mode"] == "disk"

        path.write_text(
            path.read_text() + "\nSam: The next discussion will begin tomorrow."
        )
        update = Index.build(path, models, cfg, cache, previous=initial)
        embedded = update.ingest["embedded_chunks"]
        assert 0 < embedded == len(models.dense.calls) < len(update.chunks)
        assert update.ingest["reused_embedding_chunks"] + embedded == len(update.chunks)
        rebuilt = Index.build(path, models, cfg)
        np.testing.assert_array_equal(update.vectors, rebuilt.vectors)
        assert update.key == rebuilt.key and update.links == rebuilt.links
        changed_asset = dict(cfg, asset_id="new-weights")
        changed = Index.build(path, models, changed_asset, previous=initial)
        assert not changed.ingest["reused_embedding_chunks"]
    finally:
        cache.close()
