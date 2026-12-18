import json

import httpx
import pytest

from ragbench import Judge
from ragbench.judge import PROMPT

RESPONSE = {
    "answer": "Replace pads below 1.5 mm [1].",
    "refused": False,
    "citations": [
        {"n": 1, "filename": "bike-care.pdf", "page": 3, "text": "Pads under 1.5 mm must go."}
    ],
}


def judge_with(handler, api_key="sk-test"):
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    judge = Judge("http://judge/v1", "grader", api_key, transport=httpx.MockTransport(record))
    return judge, requests


def reply(content, status=200):
    return lambda request: httpx.Response(
        status, json={"choices": [{"message": {"role": "assistant", "content": content}}]}
    )


def test_valid_verdict_and_request_shape():
    judge, requests = judge_with(reply('{"score": 0.8, "reason": "Mostly supported."}'))
    assert judge.score("When to replace pads?", RESPONSE) == {
        "score": 0.8,
        "reason": "Mostly supported.",
        "raw": None,
    }

    (request,) = requests
    assert request.url == "http://judge/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body["model"] == "grader"
    assert body["temperature"] == 0
    prompt = body["messages"][0]["content"]
    assert prompt == PROMPT.format(
        question="When to replace pads?",
        answer="Replace pads below 1.5 mm [1].",
        passages="[1] Pads under 1.5 mm must go.",
    )
    assert "bike-care.pdf" not in prompt  # only question, answer and passage texts


def test_fenced_json_and_integer_score_are_accepted():
    judge, _ = judge_with(reply('```json\n{"score": 1, "reason": "All supported."}\n```'))
    assert judge.score("q", RESPONSE)["score"] == 1.0


@pytest.mark.parametrize(
    "content",
    [
        "I think it is faithful.",
        '{"score": 1.5, "reason": "too high"}',
        '{"score": -0.1, "reason": "too low"}',
        '{"score": "0.5", "reason": "string score"}',
        '{"score": true, "reason": "bool score"}',
        '{"score": 0.5}',
        "[0.5]",
    ],
)
def test_malformed_or_out_of_range_output_gives_none_and_raw(content):
    judge, _ = judge_with(reply(content))
    out = judge.score("q", RESPONSE)
    assert out["score"] is None
    assert out["raw"] == content
    assert out["reason"].startswith("invalid judge output")


def test_http_error_gives_none_and_does_not_raise():
    judge, _ = judge_with(lambda request: httpx.Response(500, text="upstream down"))
    out = judge.score("q", RESPONSE)
    assert out == {
        "score": None,
        "reason": "judge request failed with status 500",
        "raw": "upstream down",
    }


def test_unexpected_response_body_gives_none():
    judge, _ = judge_with(lambda request: httpx.Response(200, json={"error": "nope"}))
    out = judge.score("q", RESPONSE)
    assert out["score"] is None
    assert out["reason"] == "unexpected judge response"


def test_connection_error_gives_none():
    def boom(request):
        raise httpx.ConnectError("refused", request=request)

    judge, _ = judge_with(boom)
    out = judge.score("q", RESPONSE)
    assert out["score"] is None
    assert out["reason"].startswith("judge request failed: ConnectError")


def test_refused_answer_is_skipped_without_a_request():
    judge, requests = judge_with(reply("unused"))
    out = judge.score("q", {"answer": "I don't know.", "refused": True, "citations": []})
    assert out == {"score": None, "reason": "skipped: refused answer", "raw": None}
    assert requests == []


def test_missing_api_key_is_skipped_without_a_request():
    judge, requests = judge_with(reply("unused"), api_key="")
    assert judge.score("q", RESPONSE)["reason"] == "skipped: no judge API key"
    assert requests == []
