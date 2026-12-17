import pytest

from ragbench import Question, check_citations

TWO_SOURCES = Question("q1", "weekly jobs?", ["sourdough.md", "bike-care.pdf"], True)
UNANSWERABLE = Question("q2", "mars?", [], False)


def cite(n, filename):
    return {"n": n, "filename": filename, "page": None, "text": "...", "score": 0.5}


def test_precision_and_recall_against_expected_sources():
    response = {
        "answer": "Feed the starter [1]. Check tires weekly [2][3].",
        "refused": False,
        "citations": [cite(1, "sourdough.md"), cite(2, "faq.md"), cite(3, "sourdough.md")],
    }
    out = check_citations(response, TWO_SOURCES)
    assert out["citation_precision"] == pytest.approx(1 / 2)  # distinct files: sourdough, faq
    assert out["citation_recall"] == pytest.approx(1 / 2)
    assert out["uncited"] is False
    assert out["dangling_markers"] == []


def test_refused_answer_has_no_precision_or_recall():
    refusal = "I don't know based on the provided documents."
    response = {"answer": refusal, "refused": True, "citations": []}
    assert check_citations(response, UNANSWERABLE) == {
        "citation_precision": None,
        "citation_recall": None,
        "uncited": False,
        "dangling_markers": [],
    }


def test_answer_without_citations_is_uncited():
    response = {"answer": "Once a week.", "refused": False, "uncited": True, "citations": []}
    out = check_citations(response, TWO_SOURCES)
    assert out["uncited"] is True
    assert out["citation_precision"] is None
    assert out["citation_recall"] == 0.0


def test_dangling_markers_including_comma_variant():
    response = {
        "answer": "Feed it weekly [1, 4]. Check tires [2][7]. Not a marker: [x].",
        "refused": False,
        "citations": [cite(1, "sourdough.md"), cite(2, "bike-care.pdf")],
    }
    out = check_citations(response, TWO_SOURCES)
    assert out["dangling_markers"] == [4, 7]
    assert (out["citation_precision"], out["citation_recall"]) == (1.0, 1.0)


def test_answered_unanswerable_question_scores_zero_precision():
    response = {"answer": "Elon [1].", "refused": False, "citations": [cite(1, "solar.md")]}
    out = check_citations(response, UNANSWERABLE)
    assert out["citation_precision"] == 0.0
    assert out["citation_recall"] is None
