import pytest

from ragbench import hit_at_k, hit_rate_at_k, recall_at_k

RETRIEVED = ["a.md", "b.pdf", "a.md", "c.txt"]


def test_recall_at_k_counts_relevant_in_top_k():
    assert recall_at_k(RETRIEVED, {"a.md", "c.txt"}, k=2) == 0.5
    assert recall_at_k(RETRIEVED, {"a.md", "c.txt"}, k=4) == 1.0


def test_recall_ignores_duplicate_sources():
    assert recall_at_k(["a.md", "a.md"], {"a.md", "b.pdf"}, k=2) == 0.5


def test_hit_at_k():
    assert hit_at_k(RETRIEVED, {"b.pdf"}, k=2)
    assert not hit_at_k(RETRIEVED, {"c.txt"}, k=3)


def test_hit_rate_at_k():
    runs = [(RETRIEVED, {"a.md"}), (RETRIEVED, {"c.txt"}), (RETRIEVED, {"z.md"})]
    assert hit_rate_at_k(runs, k=4) == pytest.approx(2 / 3)
    assert hit_rate_at_k(runs, k=1) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("relevant", "k"),
    [({"a.md"}, 0), (set(), 3)],
)
def test_invalid_input_raises(relevant, k):
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, relevant, k)


def test_hit_rate_empty_runs_raises():
    with pytest.raises(ValueError):
        hit_rate_at_k([], k=1)
