"""Small HTTP client for citerag (https://github.com/Junaidjameel773/citerag)."""

from typing import Any

import httpx


class CiteragError(RuntimeError):
    """A citerag request returned a non-2xx status."""


class CiteragClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        collection: str = "",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.collection = collection
        self._http = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout, transport=transport
        )

    def search(self, query: str, k: int) -> list[str]:
        """Ranked source filenames of the chunks `POST /search` returns, best first."""
        hits = self._post("/search", {"query": query, "k": k})
        return [hit["filename"] for hit in hits]

    def ask(self, question: str, k: int) -> dict[str, Any]:
        """Raw `POST /ask` JSON: `answer`, `refused`, `uncited`, `citations`."""
        return self._post("/ask", {"question": question, "k": k})

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        if self.collection:
            body["collection"] = self.collection
        response = self._http.post(path, json=body)
        if not response.is_success:
            raise CiteragError(
                f"POST {path} failed with status {response.status_code}: {response.text[:200]}"
            )
        return response.json()
