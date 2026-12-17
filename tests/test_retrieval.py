import pytest

from ragbench import Question, run_retrieval

QUESTIONS = [
    Question("q1", "brakes?", ["bike-care.pdf"], True),
    Question("q2", "tires?", ["tires.md", "bike-care.pdf"], True),
    Question("q3", "mars?", [], False),
    Question("q4", "chain?", ["chain.md"], True),
]
INDEX = {
    "brakes?": ["bike-care.pdf", "faq.md"],
    "tires?": ["faq.md", "tires.md", "faq.md"],
    "chain?": ["faq.md", "faq.md", "chain.md"],
}


def fake_search(query, k):
    return INDEX[query][:k]


def test_scores_answerable_questions_and_skips_unanswerable():
    out = run_retrieval(QUESTIONS, fake_search, k=2)
    results = {r["id"]: r for r in out["results"]}
    assert set(results) == {"q1", "q2", "q4"}
    assert results["q1"]["retrieved"] == ["bike-care.pdf", "faq.md"]
    assert (results["q1"]["hit"], results["q1"]["recall"]) == (True, 1.0)
    assert (results["q2"]["hit"], results["q2"]["recall"]) == (True, 0.5)
    assert (results["q4"]["hit"], results["q4"]["recall"]) == (False, 0.0)
    assert all(r["seconds"] >= 0 for r in out["results"])

    summary = out["summary"]
    assert summary["k"] == 2
    assert (summary["questions"], summary["skipped"], summary["errors"]) == (4, 1, 0)
    assert summary["hit_rate@2"] == pytest.approx(2 / 3)
    assert summary["recall@2"] == pytest.approx(0.5)


def test_failed_search_is_recorded_and_run_continues():
    def flaky(query, k):
        if query == "tires?":
            raise ConnectionError("target down")
        return fake_search(query, k)

    out = run_retrieval(QUESTIONS, flaky, k=3)
    errored = [r for r in out["results"] if "error" in r]
    assert errored == [
        {"id": "q2", "error": "ConnectionError: target down", "seconds": errored[0]["seconds"]}
    ]
    assert out["summary"]["errors"] == 1
    assert out["summary"]["hit_rate@3"] == 1.0
    assert out["summary"]["recall@3"] == 1.0


def test_no_scored_questions_gives_none_metrics():
    out = run_retrieval([QUESTIONS[2]], fake_search, k=1)
    assert out["results"] == []
    assert out["summary"]["hit_rate@1"] is None
    assert out["summary"]["recall@1"] is None
