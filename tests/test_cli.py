import json
import os
from datetime import datetime

import pytest

from ragbench import __version__, cli

QUESTIONS = [
    {"id": "q1", "question": "brakes?", "expected_sources": ["bike-care.pdf"], "answerable": True},
    {"id": "q2", "question": "mars?", "expected_sources": [], "answerable": False},
    {"id": "q3", "question": "chain?", "expected_sources": ["chain.md"], "answerable": True},
]
INDEX = {"brakes?": ["bike-care.pdf", "faq.md"], "chain?": ["faq.md", "faq.md", "chain.md"]}


class FakeClient:
    instances = []

    def __init__(self, base_url, api_key="", collection=""):
        self.args = (base_url, api_key, collection)
        self.calls = []
        self.closed = False
        FakeClient.instances.append(self)

    def search(self, query, k):
        self.calls.append((query, k))
        return INDEX[query][:k]

    def ask(self, question, k):
        self.calls.append((question, k))
        if question == "mars?":
            return {"answer": "I don't know.", "refused": True, "citations": []}
        cited = INDEX[question][-1]
        return {"answer": "Yes [1].", "refused": False, "citations": [{"n": 1, "filename": cited}]}

    def close(self):
        self.closed = True


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Isolated cwd (no stray .env), no RAGBENCH_* env vars, fake client, questions file."""
    monkeypatch.chdir(tmp_path)
    for name in [n for n in os.environ if n.startswith("RAGBENCH_")]:
        monkeypatch.delenv(name)
    FakeClient.instances = []
    monkeypatch.setattr(cli, "CiteragClient", FakeClient)
    (tmp_path / "q.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS) + "\n")
    return tmp_path


def test_retrieval_prints_summary_and_uses_settings(workdir, monkeypatch, capsys):
    monkeypatch.setenv("RAGBENCH_TARGET_URL", "http://rag/")
    monkeypatch.setenv("RAGBENCH_K", "2")
    assert cli.main(["retrieval", "--questions", "q.jsonl"]) == 0

    (client,) = FakeClient.instances
    assert client.args == ("http://rag", "", "eval")
    assert client.calls == [("brakes?", 2), ("chain?", 2)]
    assert client.closed
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "k             2",
        "questions     3",
        "skipped       1",
        "errors        0",
        "hit_rate@2    0.500",
        "recall@2      0.500",
    ]


def test_k_flag_overrides_setting_and_out_writes_jsonl(workdir, monkeypatch, capsys):
    monkeypatch.setenv("RAGBENCH_K", "2")
    argv = ["retrieval", "--questions", "q.jsonl", "--k", "3", "--out", "results.jsonl"]
    assert cli.main(argv) == 0

    assert FakeClient.instances[0].calls == [("brakes?", 3), ("chain?", 3)]
    header, *rows = [
        json.loads(line) for line in (workdir / "results.jsonl").read_text().splitlines()
    ]
    assert datetime.fromisoformat(header.pop("date")).tzinfo is not None
    assert header == {
        "command": "retrieval",
        "target_url": "http://localhost:8000",
        "summary": {
            "k": 3,
            "questions": 3,
            "skipped": 1,
            "errors": 0,
            "hit_rate@3": 1.0,
            "recall@3": 1.0,
        },
    }
    assert [(r["id"], r["hit"], r["recall"]) for r in rows] == [
        ("q1", True, 1.0),
        ("q3", True, 1.0),
    ]
    assert "recall@3      1.000" in capsys.readouterr().out


class FakeJudge:
    instances = []

    def __init__(self, base_url, model, api_key=""):
        self.args = (base_url, model, api_key)
        self.closed = False
        FakeJudge.instances.append(self)

    def score(self, question, response):
        if response["refused"]:
            return {"score": None, "reason": "skipped: refused answer", "raw": None}
        return {"score": 0.5, "reason": "half", "raw": None}

    def close(self):
        self.closed = True


def test_answers_prints_summary_and_writes_jsonl(workdir, capsys):
    argv = ["answers", "--questions", "q.jsonl", "--k", "4", "--out", "results.jsonl"]
    assert cli.main(argv) == 0

    (client,) = FakeClient.instances
    assert client.calls == [("brakes?", 4), ("mars?", 4), ("chain?", 4)]
    assert client.closed
    assert capsys.readouterr().out.splitlines() == [
        "k                     4",
        "questions             3",
        "errors                0",
        "citation_precision    0.500",
        "citation_recall       0.500",
        "uncited               0",
        "correct_refusal_rate  1.000",
        "false_refusal_rate    0.000",
        "judged                0",
        "faithfulness          n/a",
    ]
    header, *rows = [
        json.loads(line) for line in (workdir / "results.jsonl").read_text().splitlines()
    ]
    assert (header["command"], header["summary"]["questions"]) == ("answers", 3)
    assert [(r["id"], r["cited"], r["refused"], r["faithfulness"]) for r in rows] == [
        ("q1", ["faq.md"], False, None),
        ("q2", [], True, None),
        ("q3", ["chain.md"], False, None),
    ]


def test_answers_judge_flag_uses_judge_settings(workdir, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Judge", FakeJudge)
    FakeJudge.instances = []
    monkeypatch.setenv("RAGBENCH_JUDGE_API_KEY", "sk-judge")
    monkeypatch.setenv("RAGBENCH_JUDGE_MODEL", "grader")
    assert cli.main(["answers", "--questions", "q.jsonl", "--judge"]) == 0

    (judge,) = FakeJudge.instances
    assert judge.args == ("https://api.openai.com/v1", "grader", "sk-judge")
    assert judge.closed
    captured = capsys.readouterr()
    assert "judged                2" in captured.out
    assert "faithfulness          0.500" in captured.out
    assert captured.err == ""


def test_answers_judge_without_key_warns(workdir, monkeypatch, capsys):
    monkeypatch.setattr(cli, "Judge", FakeJudge)
    assert cli.main(["answers", "--questions", "q.jsonl", "--judge"]) == 0
    assert "RAGBENCH_JUDGE_API_KEY is not set" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "ragbench: error: q.jsonl: No such file or directory"),
        ("{not json\n", "ragbench: error: q.jsonl: line 1: invalid JSON"),
        ('{"id": "q1"}\n', "ragbench: error: q.jsonl: line 1: missing field 'question'"),
    ],
)
def test_bad_questions_file_exits_2_with_one_line_error(workdir, capsys, content, message):
    (workdir / "q.jsonl").unlink()
    if content is not None:
        (workdir / "q.jsonl").write_text(content)
    assert cli.main(["retrieval", "--questions", "q.jsonl"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(message)
    assert err.count("\n") == 1
    assert FakeClient.instances == []


def test_bad_k_setting_exits_2(workdir, monkeypatch, capsys):
    monkeypatch.setenv("RAGBENCH_K", "zero")
    assert cli.main(["retrieval", "--questions", "q.jsonl"]) == 2
    assert "RAGBENCH_K must be an integer >= 1" in capsys.readouterr().err


def test_bad_k_flag_is_a_usage_error(workdir, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["retrieval", "--questions", "q.jsonl", "--k", "0"])
    assert exc.value.code == 2
    assert "must be an integer >= 1" in capsys.readouterr().err


def test_fail_under_passes(workdir, capsys):
    argv = ["retrieval", "--questions", "q.jsonl", "--k", "2", "--fail-under", "hit_rate=0.5"]
    assert cli.main([*argv, "--fail-under", "recall=0.5"]) == 0
    assert capsys.readouterr().err == ""


def test_fail_under_fails_listing_each_metric(workdir, capsys):
    argv = ["answers", "--questions", "q.jsonl", "--out", "r.jsonl"]
    argv += ["--fail-under", "citation_precision=0.8", "--fail-under", "faithfulness=0.7"]
    argv += ["--fail-under", "correct_refusal_rate=1"]
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "citation_precision    0.500" in captured.out
    assert captured.err.splitlines() == [
        "ragbench: fail-under: citation_precision 0.500 is below 0.8",
        "ragbench: fail-under: faithfulness n/a is below 0.7",
    ]
    assert (workdir / "r.jsonl").exists()


def test_fail_under_uses_k_suffixed_retrieval_metrics(workdir, capsys):
    argv = ["retrieval", "--questions", "q.jsonl", "--k", "2", "--fail-under", "recall=0.9"]
    assert cli.main(argv) == 1
    assert capsys.readouterr().err == "ragbench: fail-under: recall 0.500 is below 0.9\n"


@pytest.mark.parametrize(
    ("command", "metric"), [("retrieval", "faithfulness"), ("answers", "hit_rate")]
)
def test_fail_under_unknown_metric_exits_2(workdir, capsys, command, metric):
    assert cli.main([command, "--questions", "q.jsonl", "--fail-under", f"{metric}=0.5"]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"ragbench: error: --fail-under: unknown metric '{metric}'; choose from")
    assert FakeClient.instances == []


@pytest.mark.parametrize("value", ["hit_rate", "hit_rate=high", "=0.5x"])
def test_fail_under_malformed_is_a_usage_error(workdir, capsys, value):
    with pytest.raises(SystemExit) as exc:
        cli.main(["retrieval", "--questions", "q.jsonl", "--fail-under", value])
    assert exc.value.code == 2
    assert "expected METRIC=MIN" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"ragbench {__version__}"
