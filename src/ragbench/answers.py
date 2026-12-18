"""Answer evaluation: run every question through an ask callable and check refusals, citations
and, optionally, faithfulness."""

import time
from collections.abc import Callable, Iterable
from statistics import mean
from typing import Any

from ragbench.citations import check_citations
from ragbench.questions import Question
from ragbench.refusals import check_refusal, refusal_rates
from ragbench.retrieval import _since

Ask = Callable[[str, int], dict[str, Any]]
JudgeScore = Callable[[str, dict[str, Any]], dict[str, Any]]


def run_answers(
    questions: Iterable[Question], ask: Ask, k: int, judge: JudgeScore | None = None
) -> dict[str, Any]:
    """Return {"results": [...], "summary": {...}}.

    `judge(question, response)` returns {"score", "reason", "raw"} like `Judge.score`. A question
    whose ask or judge raises gets an `error` result and is left out of the metrics.
    """
    questions = list(questions)
    results: list[dict[str, Any]] = []
    for q in questions:
        start = time.perf_counter()
        try:
            results.append(_evaluate(q, ask(q.question, k), judge) | {"seconds": _since(start)})
        except Exception as e:
            results.append(
                {"id": q.id, "error": f"{type(e).__name__}: {e}", "seconds": _since(start)}
            )
    ok = [r for r in results if "error" not in r]
    judged = [r["faithfulness"] for r in ok if r["faithfulness"] is not None]
    summary = {
        "k": k,
        "questions": len(questions),
        "errors": len(results) - len(ok),
        "citation_precision": _mean(r["citation_precision"] for r in ok),
        "citation_recall": _mean(r["citation_recall"] for r in ok),
        "uncited": sum(r["uncited"] for r in ok),
        **refusal_rates((r["answerable"], r["refused"]) for r in ok),
        "judged": len(judged),
        "faithfulness": mean(judged) if judged else None,
    }
    return {"results": results, "summary": summary}


def _evaluate(q: Question, response: dict[str, Any], judge: JudgeScore | None) -> dict[str, Any]:
    verdict = judge(q.question, response) if judge else {"score": None, "reason": None}
    record = {
        "id": q.id,
        "answerable": q.answerable,
        "answer": response.get("answer"),
        "cited": [c["filename"] for c in response.get("citations") or []],
        **check_refusal(response, q),
        **check_citations(response, q),
        "faithfulness": verdict["score"],
        "faithfulness_reason": verdict["reason"],
    }
    if verdict.get("raw") is not None:
        record["judge_raw"] = verdict["raw"]
    return record


def _mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return mean(present) if present else None
