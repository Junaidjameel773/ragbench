"""End to end: the real CLI against a fake citerag and judge served by httpx.MockTransport."""

import json
import os
import time
from functools import partial
from pathlib import Path

import httpx
import pytest

from ragbench import cli
from ragbench.client import CiteragClient
from ragbench.judge import Judge

QUESTIONS = Path(__file__).parent / "data" / "e2e_questions.jsonl"

# question -> ranked filenames from /search
SEARCH = {
    "When should disc brake pads be replaced?": ["bike-care.pdf", "faq.md", "solar.md"],
    "What should I do weekly for my starter and my bike?": ["sourdough.md", "faq.md"],
    "How long do solar panels last?": ["faq.md", "bike-care.pdf", "solar.md"],  # miss at k=2
}
PASSAGES = {
    "bike-care.pdf": "Replace pads thinner than 1.5 mm.",
    "sourdough.md": "Feed the starter once a week when refrigerated.",
    "solar.md": "Panels keep about 80% of output after 25 years.",
}
# question -> (answer, cited files); "weekly" cites solar.md wrongly, Mars is refused
ASK = {
    "When should disc brake pads be replaced?": ("Below 1.5 mm [1].", ["bike-care.pdf"]),
    "What should I do weekly for my starter and my bike?": (
        "Feed the starter [1] and wash the panels [2].",
        ["sourdough.md", "solar.md"],
    ),
    "How long do solar panels last?": ("About 25 years [1].", ["solar.md"]),
}
REFUSAL = "I don't know based on the provided documents."


def fake_citerag(request: httpx.Request) -> httpx.Response:
    assert request.headers["Authorization"] == "Bearer rag-key"
    body = json.loads(request.content)
    assert body["collection"] == "eval"
    if request.url.path == "/search":
        files = SEARCH[body["query"]][: body["k"]]
        return httpx.Response(
            200, json=[{"filename": f, "text": "...", "score": 0.5} for f in files]
        )
    if request.url.path == "/ask":
        if body["question"] not in ASK:
            return httpx.Response(
                200, json={"answer": REFUSAL, "refused": True, "uncited": False, "citations": []}
            )
        answer, files = ASK[body["question"]]
        citations = [
            {"n": n, "filename": f, "page": None, "text": PASSAGES[f], "score": 0.5}
            for n, f in enumerate(files, 1)
        ]
        return httpx.Response(
            200, json={"answer": answer, "refused": False, "uncited": False, "citations": citations}
        )
    return httpx.Response(404)


def fake_judge(request: httpx.Request) -> httpx.Response:
    assert request.headers["Authorization"] == "Bearer judge-key"
    prompt = json.loads(request.content)["messages"][0]["content"]
    verdict = (
        {"score": 0.25, "reason": "Washing panels is not in the passages."}
        if "wash the panels" in prompt
        else {"score": 1.0, "reason": "Supported."}
    )
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(verdict)}}]})


@pytest.fixture
def fake_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in [n for n in os.environ if n.startswith("RAGBENCH_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("RAGBENCH_API_KEY", "rag-key")
    monkeypatch.setenv("RAGBENCH_JUDGE_API_KEY", "judge-key")
    monkeypatch.setenv("RAGBENCH_K", "2")
    client = partial(CiteragClient, transport=httpx.MockTransport(fake_citerag))
    monkeypatch.setattr(cli, "CiteragClient", client)
    monkeypatch.setattr(cli, "Judge", partial(Judge, transport=httpx.MockTransport(fake_judge)))
    return tmp_path


def read_jsonl(path: Path) -> list[dict]:
    """Per-question rows, after checking the summary header line."""
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert header["target_url"] == "http://localhost:8000"
    assert header["summary"]["questions"] == 4
    for row in rows:
        assert row.pop("seconds") >= 0
    return rows


def test_retrieval_and_answers_end_to_end(fake_target, capsys):
    start = time.perf_counter()

    argv = ["retrieval", "--questions", str(QUESTIONS), "--out", "retrieval.jsonl"]
    assert cli.main(argv) == 0
    assert capsys.readouterr().out.splitlines() == [
        "k             2",
        "questions     4",
        "skipped       1",
        "errors        0",
        "hit_rate@2    0.667",
        "recall@2      0.500",
    ]
    assert read_jsonl(fake_target / "retrieval.jsonl") == [
        {"id": "brakes", "retrieved": ["bike-care.pdf", "faq.md"], "hit": True, "recall": 1.0},
        {"id": "weekly", "retrieved": ["sourdough.md", "faq.md"], "hit": True, "recall": 0.5},
        {"id": "solar", "retrieved": ["faq.md", "bike-care.pdf"], "hit": False, "recall": 0.0},
    ]

    argv = ["answers", "--questions", str(QUESTIONS), "--judge", "--out", "answers.jsonl"]
    assert cli.main(argv) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.splitlines() == [
        "k                     2",
        "questions             4",
        "errors                0",
        "citation_precision    0.833",
        "citation_recall       0.833",
        "uncited               0",
        "correct_refusal_rate  1.000",
        "false_refusal_rate    0.000",
        "judged                3",
        "faithfulness          0.750",
    ]

    def answered(qid, answer, cited, precision, recall, score, reason):
        return {
            "id": qid,
            "answerable": True,
            "answer": answer,
            "cited": cited,
            "refused": False,
            "refusal_correct": True,
            "citation_precision": precision,
            "citation_recall": recall,
            "uncited": False,
            "dangling_markers": [],
            "faithfulness": score,
            "faithfulness_reason": reason,
        }

    assert read_jsonl(fake_target / "answers.jsonl") == [
        answered("brakes", "Below 1.5 mm [1].", ["bike-care.pdf"], 1.0, 1.0, 1.0, "Supported."),
        answered(
            "weekly",
            "Feed the starter [1] and wash the panels [2].",
            ["sourdough.md", "solar.md"],
            0.5,
            0.5,
            0.25,
            "Washing panels is not in the passages.",
        ),
        answered("solar", "About 25 years [1].", ["solar.md"], 1.0, 1.0, 1.0, "Supported."),
        {
            "id": "mars",
            "answerable": False,
            "answer": REFUSAL,
            "cited": [],
            "refused": True,
            "refusal_correct": True,
            "citation_precision": None,
            "citation_recall": None,
            "uncited": False,
            "dangling_markers": [],
            "faithfulness": None,
            "faithfulness_reason": "skipped: refused answer",
        },
    ]

    assert time.perf_counter() - start < 1.0
