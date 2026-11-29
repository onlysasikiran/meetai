import json

import pytest
from test_linked import ModelsDouble, build

from bench.data import ROOT
from meetai.evidence_qa import claimed_fields, explicit
from meetai.linked_index import names
from meetai.pipeline import answer
from meetai.retrieval import Cache


def candidate():
    return json.loads((ROOT / "configs/meetai-final.json").read_text())


def run_explicit(index, question):
    return explicit(
        index,
        question,
        claimed_fields(question),
        index.focus(question) & names(question),
    )


def test_decisions_and_alias_are_cited_without_generation(tmp_path):
    cfg = candidate()
    idx = build(
        tmp_path / "meeting.txt",
        (
            "Moderator: The original plan assigned Linden to Saul.\n"
            "Moderator: Linden is also known as Arrow.\n"
            "Moderator: Declined a draft claiming Sky owned Linden.\n"
            "Moderator: The release gate for Arrow is Silver.\n"
            "Moderator: Nat now owns Linden.\n"
            "Moderator: The revised deadline for Linden is May 19.\n"
            "Moderator: Saul owns Linden East.\n"
        ),
        cfg,
    )
    with_query = "Give the current owner and revised deadline for Linden."
    cache = Cache(tmp_path / "answers.sqlite")
    try:
        result = answer(idx, with_query, ModelsDouble(), cfg, cache)
        assert [(c["text"], c["cites"]) for c in result["claims"]] == [
            ("Owner: Nat", ["5"]),
            ("Deadline: May 19", ["6"]),
        ]
        assert result["llm_calls"] == 0 and not result["cache_hit"]
        again = answer(idx, with_query, ModelsDouble(), cfg, cache)
        assert again["cache_hit"] and again["claims"] == result["claims"]
        gate = answer(
            idx, "Which release gate applies to Linden?", ModelsDouble(), cfg, cache
        )
        assert gate["claims"] == [{"text": "Release gate: Silver", "cites": ["2", "4"]}]
        historical = run_explicit(idx, "Who was the original owner for Linden?")
        assert historical == [("Owner: Saul", [0])]
    finally:
        cache.close()


@pytest.mark.parametrize(
    "late",
    [
        "Pat now owns Linden. Kai now owns Linden.",
        "Nat no longer owns Linden.",
        "The revised deadline for Linden faces potential delay.",
        "Linden's owner has been reassigned. We will confirm the name tomorrow.",
    ],
)
def test_ambiguous_changes_go_back_to_retrieval(tmp_path, late):
    cfg = candidate()
    idx = build(
        tmp_path / "meeting.txt",
        f"Moderator: Nat owns Linden.\nModerator: The deadline for Linden is May 12.\nModerator: {late}\n",
        cfg,
    )
    assert not run_explicit(
        idx, "Give the current owner and revised deadline for Linden."
    )


def test_attendance_needs_observed_speakers_and_tasks_need_explicit_intent(tmp_path):
    cfg = candidate()
    idx = build(
        tmp_path / "meeting.txt",
        "Transcript: <another_language/>\nLee: Start. Priya is absent.\nKai: Ready.\nLee: Okay.\n",
        cfg,
    )
    assert run_explicit(idx, "Who attended this meeting?") == [
        ("Lee", [1]),
        ("Kai", [2]),
    ]
    assert not claimed_fields("Who approved the release gate for Linden?")
    assert not claimed_fields("What is the owner’s phone number for Linden?")
    assert not claimed_fields("How much did the owner spend for Linden?")


def test_web_input_validation_and_rendering(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from meetai import web

    received = []

    def fake_service(path, operation, question, system, trace):
        received.append((path, operation, question, system, trace, path.read_text()))
        return {"claims": [], "abstained": True, "llm_calls": 0, "evidence": {}}

    monkeypatch.setattr(web.service, "analyze", fake_service)
    client = TestClient(web.app)

    def post(filename, body, **fields):
        return client.post(
            "/analyze", files={"transcript": (filename, body)}, data=fields
        )

    assert post("script.exe", b"example", question="Who?").status_code == 415
    assert post("blank.txt", b"", question="Who?").status_code == 422
    assert post("meeting.txt", b"Lee: Begin.").status_code == 422
    assert (
        post(
            "meeting.md", b"Lee: Begin.", operation="extract", system="baseline"
        ).status_code
        == 422
    )
    assert post(
        "../meeting.txt", b"Lee: Begin.", question=" Who? ", trace="true"
    ).json()["abstained"]
    path, *other = received[0]
    assert path.name == "transcript.txt" and not path.exists()
    assert other == ["ask", "Who?", "meetai", True, "Lee: Begin."]
    monkeypatch.setattr(web, "MAX_UPLOAD", 2)
    assert post("large.txt", b"large", question="Who?").status_code == 413


def test_release_preserves_the_open_question_call(tmp_path):
    from meetai.interface import answer_request, system_settings

    cfg = system_settings("meetai")
    baseline = system_settings("baseline")
    models = ModelsDouble()
    calls = []

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return "Silver [T1]", {}

    models.generate = capture
    body = "Lee: The prototype was silver.\nTerry: It went to the design group.\n"
    normal = build(tmp_path / "normal.txt", body, baseline, models)
    release = build(tmp_path / "release.txt", body, cfg, models)
    query = "What color was the prototype?"
    a = answer_request(normal, query, models, baseline)
    b = answer_request(release, query, models, cfg)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert a["claims"] == b["claims"] and a["ids"] == b["ids"]
    assert b["trace"]["route"] == "standard_open_answer"
