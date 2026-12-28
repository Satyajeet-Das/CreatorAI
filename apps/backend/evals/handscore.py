"""
Check the LLM judge against a person.

    python -m evals.handscore --run baseline            # writes the sheet
    python -m evals.handscore --run baseline --compare  # after filling it in

The sheet never shows the judge's scores. Below 80% agreement, fix the judge's
instructions and rescore before using its numbers.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import defaultdict

from evals import dataset, store
from evals.dataset import Case

# 15 answers. Metadata is left out: its stats are checked by code, not the judge.
SAMPLE = {"content": 5, "temporal": 4, "followup": 3, "unanswerable": 3}

INTRO = """# Hand scoring: {run}

Put y or n between the brackets, for example [y]. Leave nothing blank.

- **fact**: the answer states this fact. Different wording is fine; vague or partial is n.
- **supported**: everything the answer says about the videos is in the context shown. One unsupported claim makes it n.
- **declined**: the answer says the information is not available instead of giving it.
"""
MARK = re.compile(r"^\[(.*?)\] (fact \d+|supported|declined)\b", re.M)


def pick(cases: list[Case], answered: set[str]) -> list[Case]:
    rng = random.Random(0)
    chosen = []
    for kind, count in SAMPLE.items():
        pool = [c for c in cases if c.type == kind and c.id in answered]
        if len(pool) < count:
            raise ValueError(f"only {len(pool)} {kind} answers, need {count}")
        chosen += rng.sample(pool, count)
    return chosen


def sheet(run: str, cases: list[Case], answers: dict[str, dict]) -> str:
    parts = [INTRO.format(run=run)]
    for case in cases:
        answer = answers[case.id]
        lines = [f"## {case.id}", "", f"**Question:** {case.question}"]
        if case.history:
            lines += ["", f"**Meaning:** {case.standalone}"]
        lines += ["", "**Answer:**", ""]
        # Quoted, so nothing in the text can look like a heading or a score line
        lines += [f"> {line}" for line in answer["answer"].splitlines()]
        lines += ["", "**Your scores:**", ""]
        lines += [f"[ ] fact {i}: {f}\n" for i, f in enumerate(case.facts, start=1)]
        lines += ["[ ] supported\n", "[ ] declined\n"]
        lines += ["<details><summary>Context given to the assistant</summary>", ""]
        lines += [f"> {line}" for line in answer["context"].splitlines()]
        lines += ["", "</details>", ""]
        parts.append("\n".join(lines))
    return "\n".join(parts)


def parse(text: str) -> dict[str, dict[str, bool]]:
    """{case ID: {check: yes/no}}. Raises if a mark is missing or unclear."""
    scores = {}
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        case_id = section.split("\n", 1)[0].strip()
        scores[case_id] = {}
        for mark, check in MARK.findall(section):
            if mark.strip().lower() not in ("y", "n"):
                raise ValueError(f"{case_id}, {check}: expected y or n, got '{mark}'")
            scores[case_id][check] = mark.strip().lower() == "y"
    return scores


def judge_scores(verdict: dict) -> dict[str, bool]:
    return {
        **{f"fact {i}": c["ok"] for i, c in enumerate(verdict["facts"], start=1)},
        "supported": all(c["ok"] for c in verdict["claims"]),
        "declined": verdict["declined"],
    }


def agreement(person: dict, verdicts: dict[str, dict]) -> str:
    tally: dict[str, list[bool]] = defaultdict(list)
    differences = []
    for case_id, checks in person.items():
        judged = judge_scores(verdicts[case_id])
        for check, mine in checks.items():
            same = judged[check] == mine
            tally[check.split()[0]].append(same)
            if not same:
                differences.append(
                    f"- {case_id}, {check}: you {'y' if mine else 'n'}, "
                    f"judge {'y' if judged[check] else 'n'}"
                )
    every = [s for group in tally.values() for s in group]
    lines = [f"Agreement: {sum(every)} of {len(every)} ({sum(every) / len(every):.0%})"]
    lines += [f"- {kind}: {sum(g)} of {len(g)}" for kind, g in tally.items()]
    return "\n".join(lines + (["", "Differences:", *differences] if differences else []))


def main(args: argparse.Namespace) -> None:
    path = store.RUNS / args.run / "handscore.md"
    if args.compare:
        print(agreement(parse(path.read_text("utf-8")), store.read(args.run, "verdicts")))
        return
    if path.exists():
        sys.exit(f"{path} already exists and may hold scores. Delete it to start over.")
    answers = store.read(args.run, "answers")
    path.write_text(
        sheet(args.run, pick(dataset.load(), set(answers)), answers), encoding="utf-8"
    )
    print(f"Fill in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--compare", action="store_true")
    main(parser.parse_args())
