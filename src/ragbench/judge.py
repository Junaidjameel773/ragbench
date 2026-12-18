"""Answer faithfulness: ask an OpenAI-compatible LLM if an answer is backed by its citations."""

import json
from typing import Any

import httpx

PROMPT = """You grade answers from a retrieval-augmented system for faithfulness.

Decide whether the claims in the answer are supported by the cited passages. Judge support \
only, not completeness or style. Score 1.0 when every claim is supported, 0.0 when none is, \
and in between for partial support.

Reply with only a JSON object: {{"score": <number from 0 to 1>, "reason": "<one sentence>"}}

Question:
{question}

Answer:
{answer}

Cited passages:
{passages}"""


class Judge:
    """Faithfulness judge on an OpenAI-compatible `POST /chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.api_key = api_key
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout, transport=transport
        )

    def score(self, question: str, response: dict[str, Any]) -> dict[str, Any]:
        """Return {"score": float in [0, 1] or None, "reason": str or None, "raw": str or None}.

        Score is None when skipped (refused answer, no API key), when the request fails, and
        when the judge's reply is not the requested JSON; `raw` then holds the reply text.
        Never raises.
        """
        if response.get("refused"):
            return _none("skipped: refused answer")
        if not self.api_key:
            return _none("skipped: no judge API key")
        prompt = PROMPT.format(
            question=question,
            answer=response.get("answer") or "",
            passages=_passages(response.get("citations") or []),
        )
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        try:
            r = self._http.post("/chat/completions", json=body)
        except httpx.HTTPError as e:
            return _none(f"judge request failed: {type(e).__name__}: {e}")
        if not r.is_success:
            return _none(f"judge request failed with status {r.status_code}", r.text[:500])
        try:
            text = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            text = None
        if not isinstance(text, str):
            return _none("unexpected judge response", r.text[:500])
        return parse_verdict(text)

    def close(self) -> None:
        self._http.close()


def parse_verdict(text: str) -> dict[str, Any]:
    """Parse the judge's `{"score": ..., "reason": ...}` reply, tolerating code fences."""
    try:
        data = json.loads(text[text.find("{") : text.rfind("}") + 1])
    except ValueError:
        data = None
    score = data.get("score") if isinstance(data, dict) else None
    reason = data.get("reason") if isinstance(data, dict) else None
    valid = isinstance(score, int | float) and not isinstance(score, bool) and 0 <= score <= 1
    if not valid or not isinstance(reason, str):
        return _none("invalid judge output: expected score in [0, 1] and a reason", text)
    return {"score": float(score), "reason": reason, "raw": None}


def _passages(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return "(none)"
    return "\n\n".join(f"[{c.get('n', i)}] {c.get('text', '')}" for i, c in enumerate(citations, 1))


def _none(reason: str, raw: str | None = None) -> dict[str, Any]:
    return {"score": None, "reason": reason, "raw": raw}
