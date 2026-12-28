"""Hand-worked examples for the eval metrics and run storage."""

import pytest

from evals import metrics, store
from evals.dataset import Evidence


def _chunk(video, index, start, end):
    return {"video_id": video, "chunk_index": index, "start_time": start, "end_time": end}


# Listed best first within each video
RESULTS = [
    _chunk("A", 5, 100, 125),
    _chunk("A", 1, 20, 45),
    _chunk("B", 0, 0, 25),
]


@pytest.mark.parametrize(
    "start, end, found",
    [(25, 35, True), (40, 50, True), (41, 51, False), (60, 70, False)],
)
def test_covers_needs_half_of_the_evidence(start, end, found):
    evidence = Evidence(video="A", start=start, end=end)
    assert metrics.covers(_chunk("A", 1, 20, 45), evidence) is found


def test_rank_counts_only_the_same_video():
    assert metrics.rank_of(RESULTS, Evidence(video="A", start=25, end=35)) == 2
    assert metrics.rank_of(RESULTS, Evidence(video="B", start=5, end=15)) == 1
    assert metrics.rank_of(RESULTS, Evidence(video="B", start=100, end=110)) is None


def test_recall_and_reciprocal_rank():
    evidence = [
        Evidence(video="A", start=25, end=35),  # rank 2
        Evidence(video="B", start=5, end=15),  # rank 1
        Evidence(video="B", start=100, end=110),  # missing
        Evidence(video="A", start=100, end=110),  # rank 1
    ]
    assert metrics.recall_at(RESULTS, evidence, 1) == 0.5
    assert metrics.recall_at(RESULTS, evidence, 5) == 0.75
    assert metrics.reciprocal_rank(RESULTS, evidence) == pytest.approx(2.5 / 4)


@pytest.mark.parametrize(
    "answer, score",
    [
        ("It has **452,324,009** views.", 1),
        ("It has 452\u202f324\u202f009 views", 1),
        ("It has 1,452,324,009 views", 0),
        ("It has 452,324,0091 views", 0),
        ("About 452 million", 0),
    ],
)
def test_values_correct(answer, score):
    assert metrics.values_correct(answer, [["452324009"]]) == score


def test_values_accept_alternatives_and_partial_credit():
    values = [["6.6776", "6.68"], ["1.1897", "1.19"]]
    assert metrics.values_correct("B is at 6.68%.", values) == 0.5
    assert metrics.values_correct("A 1.1897% vs B 6.6776%", values) == 1


def test_values_accept_no_break_hyphens_in_dates():
    assert metrics.values_correct("Uploaded 2016\u201104\u201106.", [["2016-04-06"]]) == 1


def test_citation_markers():
    answer = (
        "a «Video A | Chunk 5 | 1:40–2:05» b «Video A | Chunk\u202f1» "
        "c «Video B | Metadata» d «Video B | Chunk 9» e «the intro»"
    )
    assert metrics.citation_markers(answer, RESULTS) == {"valid": 2, "invalid": 2}


def test_mean_ci_is_repeatable_and_brackets_the_mean():
    values = [1.0] * 30 + [0.0] * 20
    mean, low, high = metrics.mean_ci(values)
    assert mean == 0.6
    assert 0.4 < low < mean < high < 0.8
    assert metrics.mean_ci(values) == (mean, low, high)


def test_store_survives_a_half_written_line(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    store.append("r", "answers", {"id": "one"})
    with (tmp_path / "r" / "answers.jsonl").open("a", encoding="utf-8") as f:
        f.write('\n{"id": "tw')
    store.append("r", "answers", {"id": "three"})
    assert list(store.read("r", "answers")) == ["one", "three"]
