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
