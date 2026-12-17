import json

import pytest

from ragbench import Question, load_questions

Q1 = {"id": "q1", "question": "Brakes?", "expected_sources": ["bike-care.pdf"], "answerable": True}
Q2 = {"id": "q2", "question": "Mars?", "expected_sources": [], "answerable": False}


def write(tmp_path, *lines):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines) + "\n")
    return path


def test_loads_valid_file_and_skips_blank_lines(tmp_path):
    path = write(tmp_path, Q1, "", "   ", {**Q2, "reference_answer": "No idea."})
    assert load_questions(path) == [
        Question("q1", "Brakes?", ["bike-care.pdf"], True),
        Question("q2", "Mars?", [], False, reference_answer="No idea."),
    ]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("{not json", "line 2: invalid JSON"),
        ('["a list"]', "line 2: expected a JSON object"),
        ({k: v for k, v in Q2.items() if k != "question"}, "line 2: missing field 'question'"),
        ({**Q2, "id": 2}, "line 2: field 'id' must be str"),
        ({**Q2, "answerable": "no"}, "line 2: field 'answerable' must be bool"),
        ({**Q1, "id": "q9", "expected_sources": [1]}, "line 2: field 'expected_sources'"),
        ({**Q2, "reference_answer": 3}, "line 2: field 'reference_answer' must be str"),
        ({**Q1, "id": "q9", "expected_sources": []}, "line 2: answerable question needs"),
        ({**Q2, "expected_sources": ["a.md"]}, "line 2: unanswerable question must"),
        (Q1, "line 2: duplicate id 'q1'"),
    ],
)
def test_invalid_lines_raise_with_line_number(tmp_path, bad, message):
    with pytest.raises(ValueError, match=message):
        load_questions(write(tmp_path, Q1, bad))
