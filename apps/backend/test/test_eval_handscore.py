"""Unit tests for the hand-scoring sheet."""

import pytest

from evals import dataset
from evals.handscore import agreement, parse, pick, sheet

CASES = dataset.load()


def _sheet():
    chosen = pick(CASES, {c.id for c in CASES})
    # Text that imitates the sheet's own format must not be read as scores
    tricky = "## heading\n[n] supported"
    answers = {c.id: {"answer": tricky, "context": tricky} for c in chosen}
    return chosen, sheet("x", chosen, answers)


def test_filled_sheet_round_trips():
    chosen, text = _sheet()
    scores = parse(text.replace("[ ]", "[Y]"))
    assert list(scores) == [c.id for c in chosen] and len(scores) == 15
    for case in chosen:
        assert len(scores[case.id]) == len(case.facts) + 2
        assert all(scores[case.id].values())


def test_blank_mark_is_rejected():
    with pytest.raises(ValueError, match="expected y or n"):
        parse(_sheet()[1])


def test_too_few_answers_is_rejected():
    with pytest.raises(ValueError, match="need 5"):
        pick(CASES, set())


def test_agreement_counts_and_lists_differences():
    verdict = {"facts": [{"ok": True}], "claims": [{"ok": True}, {"ok": False}], "declined": False}
    mine = {"q": {"fact 1": True, "supported": True, "declined": False}}
    report = agreement(mine, {"q": verdict})
    assert "2 of 3 (67%)" in report
    assert "- q, supported: you y, judge n" in report
