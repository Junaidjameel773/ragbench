import pytest

from ragbench import Question, check_refusal, refusal_rates

ANSWERABLE = Question("q1", "brakes?", ["bike-care.pdf"], True)
UNANSWERABLE = Question("q2", "mars?", [], False)


@pytest.mark.parametrize(
    ("question", "refused", "correct"),
    [
        (ANSWERABLE, False, True),  # answered an answerable question
        (ANSWERABLE, True, False),  # false refusal
        (UNANSWERABLE, True, True),  # correct refusal
        (UNANSWERABLE, False, False),  # answered what it should have refused
    ],
)
def test_refusal_correct_for_all_combinations(question, refused, correct):
    response = {"answer": "...", "refused": refused, "citations": []}
    assert check_refusal(response, question) == {"refused": refused, "refusal_correct": correct}


def test_missing_refused_field_counts_as_answered():
    assert check_refusal({"answer": "..."}, UNANSWERABLE)["refusal_correct"] is False


def test_rates_split_by_answerable():
    outcomes = [(False, True), (False, False), (False, True), (True, True), (True, False)]
    out = refusal_rates(outcomes)
    assert out["correct_refusal_rate"] == pytest.approx(2 / 3)
    assert out["false_refusal_rate"] == pytest.approx(1 / 2)


def test_rates_are_none_without_questions_of_that_kind():
    assert refusal_rates([(True, False)]) == {
        "correct_refusal_rate": None,
        "false_refusal_rate": 0.0,
    }
    assert refusal_rates([(False, True)]) == {
        "correct_refusal_rate": 1.0,
        "false_refusal_rate": None,
    }
    assert refusal_rates([]) == {"correct_refusal_rate": None, "false_refusal_rate": None}
