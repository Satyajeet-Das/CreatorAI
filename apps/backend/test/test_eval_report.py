"""Unit tests for combining code metrics and judge verdicts."""

from evals.dataset import Case
from evals.report import score_case


def _case(**fields) -> Case:
    defaults = dict(
        id="x", pair="p", type="content", split="dev",
        question="q", standalone="q", intents=["synthesis"],
    )
    return Case(**{**defaults, **fields})


def _answer(text="", intent="synthesis", chunks=()):
    return {"answer": text, "intent": intent, "chunks": list(chunks)}


def _verdict(**fields):
    return {"facts": [], "claims": [], "citations": [], "declined": False, **fields}


def test_metrics_that_do_not_apply_are_left_out():
    assert score_case(_case(), _answer(), None) == {"router": 1.0}


def test_judge_scores_are_shares_of_passed_checks():
    verdict = _verdict(facts=[{"ok": True}, {"ok": False}], claims=[{"ok": True}])
    scores = score_case(_case(facts=["a", "b"]), _answer(), verdict)
    assert scores["facts"] == 0.5
    assert scores["faithful"] == 1.0
    assert scores["not_declined"] == 1.0


def test_declining_is_only_right_for_unanswerable_questions():
    declined = _verdict(declined=True)
    assert score_case(_case(type="unanswerable"), _answer(), declined)["declined"] == 1
    assert score_case(_case(), _answer(), declined)["not_declined"] == 0


def test_citing_a_chunk_that_was_not_supplied_scores_zero():
    scores = score_case(_case(), _answer("x «Video A | Chunk 1»"), None)
    assert scores["marker_valid"] == 0


def test_missing_evidence_lowers_the_evidence_score():
    chunk = {"video_id": "A", "chunk_index": 0, "start_time": 0, "end_time": 25}
    evidence = [
        {"video": "A", "start": 5, "end": 15},
        {"video": "B", "start": 5, "end": 15},
    ]
    scores = score_case(_case(evidence=evidence), _answer(chunks=[chunk]), None)
    assert scores["evidence"] == 0.5
