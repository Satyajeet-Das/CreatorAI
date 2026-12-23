"""Schema and loader for dataset.jsonl."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

PATH = Path(__file__).resolve().parent / "dataset.jsonl"

CaseType = Literal["metadata", "temporal", "content", "followup", "unanswerable"]


class Evidence(BaseModel):
    """Where the answer is. Times, not chunk numbers, so re-chunking is safe."""

    model_config = ConfigDict(extra="forbid")

    video: Literal["A", "B"]
    start: float
    end: float


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    pair: str
    type: CaseType
    split: Literal["dev", "test"]  # "test" is held out from prompt tuning
    question: str
    history: list[Turn] = []
    standalone: str  # the question with references resolved
    intents: list[Literal["metadata", "temporal", "synthesis"]]  # any is correct
    evidence: list[Evidence] = []
    facts: list[str] = []  # what a correct answer must say
    values: list[list[str]] = []  # exact stats; each inner list is alternatives

    @property
    def session_id(self) -> str:
        return f"eval_{self.pair}"


def load(path: Path = PATH) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case.model_validate_json(line) for line in lines if line.strip()]
