"""
Turn a run into a scorecard, or compare two runs question by question.

    python -m evals.report baseline
    python -m evals.report baseline phase3
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from evals import dataset, metrics, store
from evals.dataset import Case

LABELS = {
    "router": "Router picks an accepted route",
    "evidence": "Evidence reached the LLM",
    "values": "Stats correct",
    "facts": "Key facts covered (judge)",
    "faithful": "Claims supported by context (judge)",
    "declined": "Declines unanswerable questions (judge)",
    "not_declined": "Answers answerable questions (judge)",
    "marker_valid": "Citation markers valid",
    "cite_supports": "Citations support the claim (judge)",
}


def _share(checks: list[dict]) -> float:
    return sum(c["ok"] for c in checks) / len(checks)


def score_case(case: Case, answer: dict, verdict: dict | None) -> dict[str, float]:
    """0–1 per metric. Metrics that don't apply to this question are left out."""
    scores: dict[str, float] = {"router": float(answer["intent"] in case.intents)}
    if case.evidence:
        found = [metrics.rank_of(answer["chunks"], e) for e in case.evidence]
        scores["evidence"] = sum(r is not None for r in found) / len(found)
    if case.values:
        scores["values"] = metrics.values_correct(answer["answer"], case.values)

    markers = metrics.citation_markers(answer["answer"], answer["chunks"])
    if total := sum(markers.values()):
        scores["marker_valid"] = markers["valid"] / total

    if verdict:
        if verdict["facts"]:
            scores["facts"] = _share(verdict["facts"])
        if verdict["claims"]:
            scores["faithful"] = _share(verdict["claims"])
        if verdict["citations"]:
            scores["cite_supports"] = _share(verdict["citations"])
        if case.type == "unanswerable":
            scores["declined"] = float(verdict["declined"])
        else:
            scores["not_declined"] = float(not verdict["declined"])
    return scores


def score_run(run: str) -> dict[str, dict[str, float]]:
    answers, verdicts = store.read(run, "answers"), store.read(run, "verdicts")
    return {
        c.id: score_case(c, answers[c.id], verdicts.get(c.id))
        for c in dataset.load()
        if c.id in answers
    }


def _row(label: str, values: list[float]) -> str:
    mean, low, high = metrics.mean_ci(values)
    return f"| {label} | {mean:.0%} | {low:.0%}–{high:.0%} | {len(values)} |"


def retrieval_table(run: str) -> str:
    records = store.read(run, "retrieval")
    cases = {c.id: c for c in dataset.load()}
    by_mode: dict[str, list[tuple[Case, list[dict]]]] = {}
    for record in records.values():
        for mode, chunks in record["results"].items():
            by_mode.setdefault(mode, []).append((cases[record["id"]], chunks))

    lines = ["| Search | Recall@3 | Recall@5 | MRR | Questions |", "|---|---|---|---|---|"]
    for mode, results in by_mode.items():
        r3, r5, rr = (
            sum(values) / len(results)
            for values in (
                [metrics.recall_at(ch, c.evidence, 3) for c, ch in results],
                [metrics.recall_at(ch, c.evidence, 5) for c, ch in results],
                [metrics.reciprocal_rank(ch, c.evidence) for c, ch in results],
            )
        )
        lines.append(f"| {mode} | {r3:.0%} | {r5:.0%} | {rr:.2f} | {len(results)} |")
    return "\n".join(lines)


def _parse_failed(answer: dict) -> bool:
    try:
        json.loads(answer["calls"][0]["output"])
        return False
    except (json.JSONDecodeError, TypeError):
        return True


def scorecard(run: str) -> str:
    out = [f"# Eval run: {run}"]
    if store.read(run, "retrieval"):
        out += ["", "## Retrieval only", "", retrieval_table(run)]

    answers = store.read(run, "answers")
    if not answers:
        return "\n".join(out)
    cases = {c.id: c for c in dataset.load()}
    scores = score_run(run)

    out += ["", "## Full pipeline", "", "| Metric | Score | 95% CI | Questions |", "|---|---|---|---|"]
    for key, label in LABELS.items():
        if values := [s[key] for s in scores.values() if key in s]:
            out.append(_row(label, values))

    out += ["", "## Key facts and stats by question type", "", "| Type | Score | 95% CI | Questions |", "|---|---|---|---|"]
    for kind in ("metadata", "temporal", "content", "followup"):
        values = [
            s.get("values", s.get("facts"))
            for i, s in scores.items()
            if cases[i].type == kind and ("values" in s or "facts" in s)
        ]
        if values:
            out.append(_row(kind, values))

    routes = Counter(("/".join(cases[i].intents), answers[i]["intent"]) for i in scores)
    out += ["", "## Routing", "", "| Accepted | Chosen | Questions |", "|---|---|---|"]
    out += [f"| {want} | {got} | {n} |" for (want, got), n in sorted(routes.items())]
    failures = sum(_parse_failed(answers[i]) for i in scores)
    out += ["", f"Router replies that were not valid JSON: {failures} of {len(scores)}"]

    calls = [answers[i]["calls"] for i in scores]
    seconds = [sum(c["seconds"] for c in cs) for cs in calls]
    tokens = [
        sum((c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0) for c in cs)
        for cs in calls
    ]
    out += [
        "",
        "## Cost",
        "",
        f"- LLM time per question: p50 {metrics.percentile(seconds, 0.5):.1f}s, "
        f"p95 {metrics.percentile(seconds, 0.95):.1f}s",
        f"- Tokens per question: average {sum(tokens) / len(tokens):,.0f}",
    ]
    return "\n".join(out)


def comparison(before: str, after: str) -> str:
    """Only questions scored in both runs, so the averages are like for like."""
    a, b = score_run(before), score_run(after)
    out = [
        f"# {before} → {after}",
        "",
        f"| Metric | {before} | {after} | Change | 95% CI of change | Questions |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in LABELS.items():
        pairs = [(a[i][key], b[i][key]) for i in a if i in b and key in a[i] and key in b[i]]
        if not pairs:
            continue
        diff, low, high = metrics.mean_ci([y - x for x, y in pairs])
        mean_a, mean_b = (sum(col) / len(pairs) for col in zip(*pairs))
        out.append(
            f"| {label} | {mean_a:.0%} | {mean_b:.0%} | {diff * 100:+.0f} pts "
            f"| {low * 100:+.0f} to {high * 100:+.0f} | {len(pairs)} |"
        )
    out += ["", "A change whose interval includes 0 may just be noise."]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("other", nargs="?", help="compare with this run")
    args = parser.parse_args()
    print(comparison(args.run, args.other) if args.other else scorecard(args.run))
