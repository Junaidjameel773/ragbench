"""Retrieval evaluation: run each answerable question through a search callable and score it."""

import time
from collections.abc import Callable, Iterable
from statistics import mean
from typing import Any

from ragbench.metrics import hit_at_k, hit_rate_at_k, recall_at_k
from ragbench.questions import Question

Search = Callable[[str, int], list[str]]


def run_retrieval(questions: Iterable[Question], search: Search, k: int) -> dict[str, Any]:
    """Return {"results": [...], "summary": {...}}.

    Unanswerable questions are skipped. A question whose search raises gets an `error`
    result and is left out of the metrics, which cover only successfully searched questions.
    """
    questions = list(questions)
    results: list[dict[str, Any]] = []
    runs: list[tuple[list[str], list[str]]] = []
    for q in questions:
        if not q.answerable:
            continue
        start = time.perf_counter()
        try:
            retrieved = list(search(q.question, k))
        except Exception as e:
            results.append(
                {"id": q.id, "error": f"{type(e).__name__}: {e}", "seconds": _since(start)}
            )
            continue
        runs.append((retrieved, q.expected_sources))
        results.append(
            {
                "id": q.id,
                "retrieved": retrieved,
                "hit": hit_at_k(retrieved, q.expected_sources, k),
                "recall": recall_at_k(retrieved, q.expected_sources, k),
                "seconds": _since(start),
            }
        )
    scored = [r["recall"] for r in results if "error" not in r]
    summary = {
        "k": k,
        "questions": len(questions),
        "skipped": sum(not q.answerable for q in questions),
        "errors": len(results) - len(scored),
        f"hit_rate@{k}": hit_rate_at_k(runs, k) if runs else None,
        f"recall@{k}": mean(scored) if scored else None,
    }
    return {"results": results, "summary": summary}


def _since(start: float) -> float:
    return round(time.perf_counter() - start, 4)
