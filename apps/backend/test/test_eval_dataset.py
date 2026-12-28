"""Checks that dataset.jsonl is consistent with the videos it asks about."""

import json
from collections import Counter

import pytest

from evals import dataset
from evals.fetch_fixtures import LOCK, VIDEOS

CASES = dataset.load()
VIDEO_INFO = json.loads(LOCK.read_text(encoding="utf-8"))


def test_ids_are_unique():
    assert len({c.id for c in CASES}) == len(CASES)


def test_planned_mix_of_questions():
    assert Counter(c.type for c in CASES) == {
        "metadata": 12, "temporal": 12, "content": 16, "followup": 5, "unanswerable": 5,
    }
    assert Counter(c.split for c in CASES) == {"dev": 35, "test": 15}
    assert {c.type for c in CASES if c.split == "test"} == {c.type for c in CASES}
    assert Counter(c.pair for c in CASES) == {pair: 10 for pair in VIDEOS}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_case_is_complete(case):
    for e in case.evidence:
        duration = VIDEO_INFO[f"{case.pair}_{e.video}"]["metadata"]["duration_seconds"]
        assert 0 <= e.start < e.end <= duration + 1
        # Longer than this and one 25-second chunk could not cover half of it
        assert e.end - e.start <= 25

    if case.type == "metadata":
        assert case.values and not case.evidence
    elif case.type == "unanswerable":
        assert not (case.evidence or case.facts or case.values)
    else:
        assert case.evidence and case.facts
    assert bool(case.history) == (case.type == "followup")
