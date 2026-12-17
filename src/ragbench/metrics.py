"""Retrieval metrics over source identifiers (for citerag: file names).

`retrieved` is the ranked list a retriever returned, best first. It may repeat a
source when several chunks come from the same file; repeats count once.
`relevant` is the labeled set of sources that answer the question.
"""

from collections.abc import Iterable, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant sources present in the top k retrieved results."""
    if k < 1:
        raise ValueError("k must be >= 1")
    relevant = set(relevant)
    if not relevant:
        raise ValueError("relevant must not be empty")
    return len(relevant & set(retrieved[:k])) / len(relevant)


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> bool:
    """True when at least one relevant source is in the top k."""
    return recall_at_k(retrieved, relevant, k) > 0


def hit_rate_at_k(runs: Iterable[tuple[Sequence[str], Iterable[str]]], k: int) -> float:
    """Share of (retrieved, relevant) pairs with a hit in the top k."""
    runs = list(runs)
    if not runs:
        raise ValueError("runs must not be empty")
    return sum(hit_at_k(retrieved, relevant, k) for retrieved, relevant in runs) / len(runs)
