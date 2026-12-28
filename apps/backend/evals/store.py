"""Run folders: evals/runs/<name>/<file>.jsonl, one record per case."""

from __future__ import annotations

import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def read(run: str, file: str) -> dict[str, dict]:
    """Records by case ID. A half-written last line (a killed run) is ignored."""
    path = RUNS / run / f"{file}.jsonl"
    records: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[record["id"]] = record
    return records


def append(run: str, file: str, record: dict) -> None:
    path = RUNS / run / f"{file}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    # The leading newline keeps a half-written line from corrupting this one
    with path.open("a", encoding="utf-8") as f:
        f.write("\n" + json.dumps(record, ensure_ascii=False))
