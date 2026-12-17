import json
import os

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
    rows = [json.loads(line) for line in (workdir / "results.jsonl").read_text().splitlines()]
    assert [(r["id"], r["hit"], r["recall"]) for r in rows] == [
        ("q1", True, 1.0),
        ("q3", True, 1.0),
    ]
    assert "recall@3      1.000" in capsys.readouterr().out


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


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"ragbench {__version__}"
