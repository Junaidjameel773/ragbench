import json

import httpx
import pytest

from ragbench.client import CiteragClient, CiteragError

ASK = {"answer": "Replace at 1.5 mm [1].", "refused": False, "uncited": False, "citations": []}


def make_client(handler, **kwargs):
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    client = CiteragClient("http://rag", transport=httpx.MockTransport(record), **kwargs)
    return client, requests


def test_search_returns_ranked_filenames_and_sends_collection():
    hits = [{"filename": "bike-care.pdf", "text": "..."}, {"filename": "faq.md", "text": "..."}]
    client, requests = make_client(lambda r: httpx.Response(200, json=hits), collection="eval")
    assert client.search("brakes?", 2) == ["bike-care.pdf", "faq.md"]
    assert requests[0].url == "http://rag/search"
    assert json.loads(requests[0].content) == {"query": "brakes?", "k": 2, "collection": "eval"}


def test_ask_returns_raw_json_without_collection_when_unset():
    client, requests = make_client(lambda r: httpx.Response(200, json=ASK))
    assert client.ask("brakes?", 3) == ASK
    assert requests[0].url == "http://rag/ask"
    assert json.loads(requests[0].content) == {"question": "brakes?", "k": 3}


def test_bearer_token_only_when_api_key_set():
    client, requests = make_client(lambda r: httpx.Response(200, json=[]), api_key="secret")
    client.search("q", 1)
    assert requests[0].headers["Authorization"] == "Bearer secret"

    client, requests = make_client(lambda r: httpx.Response(200, json=[]))
    client.search("q", 1)
    assert "Authorization" not in requests[0].headers


def test_non_2xx_raises_with_status_and_path():
    client, _ = make_client(lambda r: httpx.Response(401, json={"detail": "bad key"}))
    with pytest.raises(CiteragError, match=r"POST /ask failed with status 401.*bad key"):
        client.ask("q", 1)


def test_timeout_is_configurable():
    client, _ = make_client(lambda r: httpx.Response(200, json=[]))
    assert client._http.timeout.read == 60.0
    client, _ = make_client(lambda r: httpx.Response(200, json=[]), timeout=5)
    assert client._http.timeout.read == 5.0
