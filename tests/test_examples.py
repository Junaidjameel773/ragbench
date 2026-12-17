from pathlib import Path

from ragbench import load_questions

CITERAG = Path(__file__).resolve().parent.parent / "examples/citerag/questions.jsonl"
CITERAG_DOCS = {"bike-care.pdf", "solar.md", "sourdough.md"}


def test_citerag_question_set_loads_and_covers_required_cases():
    questions = load_questions(CITERAG)
    assert 10 <= len(questions) <= 15
    assert sum(not q.answerable for q in questions) >= 2
    assert sum(len(q.expected_sources) > 1 for q in questions) >= 2
    assert {s for q in questions for s in q.expected_sources} <= CITERAG_DOCS
