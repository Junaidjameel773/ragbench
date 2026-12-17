"""Labeled question sets stored as JSONL, one question per line.

{"id": "q1", "question": "...", "expected_sources": ["bike-care.pdf"], "answerable": true}

`reference_answer` is optional. Blank lines are skipped; unknown fields are ignored.
"""

import json
from dataclasses import dataclass
from pathlib import Path

FIELDS = {"id": str, "question": str, "expected_sources": list, "answerable": bool}


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected_sources: list[str]
    answerable: bool
    reference_answer: str | None = None


def load_questions(path: str | Path) -> list[Question]:
    """Read and validate a JSONL question set. Raises ValueError naming the bad line."""
    questions: list[Question] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"line {lineno}: invalid JSON: {e.msg}") from None
            questions.append(_parse(data, lineno, seen))
    return questions


def _parse(data: object, lineno: int, seen: set[str]) -> Question:
    def fail(msg: str) -> ValueError:
        return ValueError(f"line {lineno}: {msg}")

    if not isinstance(data, dict):
        raise fail("expected a JSON object")
    for name, kind in FIELDS.items():
        if name not in data:
            raise fail(f"missing field {name!r}")
        if not isinstance(data[name], kind):
            raise fail(f"field {name!r} must be {kind.__name__}")
    if not all(isinstance(s, str) for s in data["expected_sources"]):
        raise fail("field 'expected_sources' must be a list of strings")
    ref = data.get("reference_answer")
    if ref is not None and not isinstance(ref, str):
        raise fail("field 'reference_answer' must be str")
    if data["answerable"] and not data["expected_sources"]:
        raise fail("answerable question needs at least one expected source")
    if not data["answerable"] and data["expected_sources"]:
        raise fail("unanswerable question must have empty expected_sources")
    if data["id"] in seen:
        raise fail(f"duplicate id {data['id']!r}")
    seen.add(data["id"])
    return Question(
        id=data["id"],
        question=data["question"],
        expected_sources=data["expected_sources"],
        answerable=data["answerable"],
        reference_answer=ref,
    )
