from pathlib import Path

import pytest

from ragbench import cli, read_results, to_markdown
from ragbench.report import cell

DATA = Path(__file__).parent / "data"


def test_markdown_snapshot():
    """tests/data/report.md is the expected output; regenerate it with `ragbench report`."""
    results, header = read_results(DATA / "report_results.jsonl")
    text = to_markdown(results, header["summary"], header["target_url"], header["date"])
    assert text == (DATA / "report.md").read_text()


def test_retrieval_results_list_misses_only():
    summary = {"k": 2, "questions": 3, "skipped": 1, "errors": 0, "hit_rate@2": 0.5}
    results = [
        {"id": "q1", "retrieved": ["a.md", "b.md"], "hit": True, "recall": 1.0},
        {"id": "q2", "retrieved": ["c.md"], "hit": False, "recall": 0.0},
    ]
    text = to_markdown(results, summary)
    assert "- Run: n/a\n- Target: n/a\n- k: 2\n- Questions: 3\n" in text
    assert "| hit_rate@2 | 0.500 |" in text
    assert "| skipped | 1 |" in text
    assert "| q2 | retrieval miss | retrieved: c.md |" in text
    assert "q1" not in text
    assert "## Errors" not in text


def test_no_failures():
    text = to_markdown([{"id": "q1", "hit": True}], {"k": 1, "questions": 1})
    assert text.endswith("## Failures\n\nNo failures.\n")


def test_cell_escapes_pipes_and_newlines():
    assert cell("a | b\nc\r\nd \\ e") == "a \\| b<br>c<br>d \\\\ e"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"id": "q1"}\n', "no summary line"),
        ('{"summary": {}}\n[1]\n', "line 2: expected a result with 'id' or a summary line"),
        ('{"summary": {}}\n{oops\n', "line 2: invalid JSON"),
    ],
)
def test_read_results_rejects_bad_files(tmp_path, content, message):
    path = tmp_path / "r.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_results(path)


def test_report_command_stdout_and_output_file(tmp_path, capsys):
    assert cli.main(["report", str(DATA / "report_results.jsonl")]) == 0
    expected = (DATA / "report.md").read_text()
    assert capsys.readouterr().out == expected

    out = tmp_path / "report.md"
    assert cli.main(["report", str(DATA / "report_results.jsonl"), "-o", str(out)]) == 0
    assert out.read_text() == expected


def test_report_command_missing_file_exits_2(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path / "nope.jsonl")]) == 2
    assert "No such file or directory" in capsys.readouterr().err
