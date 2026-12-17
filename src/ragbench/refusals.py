"""Refusal checks: does the system refuse exactly the questions it cannot answer?"""

from collections.abc import Iterable
from typing import Any

from ragbench.questions import Question


def check_refusal(response: dict[str, Any], question: Question) -> dict[str, bool]:
    """`refusal_correct` is True when the answer was refused if and only if not answerable."""
    refused = bool(response.get("refused"))
    return {"refused": refused, "refusal_correct": refused != question.answerable}


def refusal_rates(outcomes: Iterable[tuple[bool, bool]]) -> dict[str, float | None]:
    """Summarize (answerable, refused) pairs.

    `correct_refusal_rate`: share of unanswerable questions that were refused.
    `false_refusal_rate`: share of answerable questions that were refused.
    A rate is None when there are no questions of that kind.
    """
    unanswerable: list[bool] = []
    answerable: list[bool] = []
    for is_answerable, refused in outcomes:
        (answerable if is_answerable else unanswerable).append(refused)
    return {
        "correct_refusal_rate": sum(unanswerable) / len(unanswerable) if unanswerable else None,
        "false_refusal_rate": sum(answerable) / len(answerable) if answerable else None,
    }
