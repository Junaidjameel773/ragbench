import pytest

from ragbench import Question, run_answers

QUESTIONS = [
    Question("q1", "brakes?", ["bike-care.pdf"], True),
    Question("q2", "weekly jobs?", ["sourdough.md", "bike-care.pdf"], True),
    Question("q3", "mars?", [], False),
    Question("q4", "pluto?", [], False),
]


def cite(n, filename):
    return {"n": n, "filename": filename, "page": None, "text": f"text of {filename}"}


RESPONSES = {
    "brakes?": {
        "answer": "At 1.5 mm [1].",
        "refused": False,
        "citations": [cite(1, "bike-care.pdf")],
    },
    "weekly jobs?": {
        "answer": "Feed the starter [1] and oil the chain [2].",
        "refused": False,
        "citations": [cite(1, "sourdough.md"), cite(2, "faq.md")],
    },
    "mars?": {"answer": "I don't know.", "refused": True, "citations": []},
    "pluto?": {"answer": "It is cold.", "refused": False, "citations": []},
}


def fake_ask(question, k):
    return RESPONSES[question]


def fake_judge(question, response):
    if response["refused"]:
        return {"score": None, "reason": "skipped: refused answer", "raw": None}
    if question == "pluto?":
        return {"score": None, "reason": "invalid judge output", "raw": "maybe?"}
    return {"score": 1.0 if question == "brakes?" else 0.5, "reason": "ok", "raw": None}


def test_one_record_per_question_with_all_fields():
    out = run_answers(QUESTIONS, fake_ask, k=3, judge=fake_judge)
    results = {r["id"]: r for r in out["results"]}
    assert list(results) == ["q1", "q2", "q3", "q4"]

    q2 = results["q2"]
    assert q2["answer"] == "Feed the starter [1] and oil the chain [2]."
    assert q2["cited"] == ["sourdough.md", "faq.md"]
    assert (q2["refused"], q2["refusal_correct"]) == (False, True)
    assert (q2["citation_precision"], q2["citation_recall"]) == (0.5, 0.5)
    assert (q2["faithfulness"], q2["faithfulness_reason"]) == (0.5, "ok")
    assert "judge_raw" not in q2
    assert q2["seconds"] >= 0

    assert (results["q3"]["refused"], results["q3"]["refusal_correct"]) == (True, True)
    assert results["q3"]["faithfulness"] is None
    assert (results["q4"]["refusal_correct"], results["q4"]["uncited"]) == (False, True)
    assert results["q4"]["judge_raw"] == "maybe?"


def test_summary_means_rates_and_judged_only_faithfulness():
    summary = run_answers(QUESTIONS, fake_ask, k=3, judge=fake_judge)["summary"]
    assert summary == {
        "k": 3,
        "questions": 4,
        "errors": 0,
        "citation_precision": pytest.approx(0.75),  # q1 1.0, q2 0.5
        "citation_recall": pytest.approx(0.75),  # q1 1.0, q2 0.5
        "uncited": 1,
        "correct_refusal_rate": 0.5,  # q3 refused, q4 answered
        "false_refusal_rate": 0.0,
        "judged": 2,
        "faithfulness": pytest.approx(0.75),
    }


def test_without_judge_faithfulness_is_none():
    out = run_answers(QUESTIONS, fake_ask, k=3)
    assert all(r["faithfulness"] is None for r in out["results"])
    assert (out["summary"]["judged"], out["summary"]["faithfulness"]) == (0, None)


def test_failed_ask_is_recorded_and_run_continues():
    def flaky(question, k):
        if question == "brakes?":
            raise RuntimeError("POST /ask failed with status 502")
        return fake_ask(question, k)

    out = run_answers(QUESTIONS, flaky, k=3)
    first = out["results"][0]
    assert first["id"] == "q1"
    assert first["error"] == "RuntimeError: POST /ask failed with status 502"
    assert len(out["results"]) == 4
    assert out["summary"]["errors"] == 1
    assert out["summary"]["citation_precision"] == 0.5  # only q2 left with citations
