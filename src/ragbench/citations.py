"""Citation checks: score an `/ask` response's citations against a question's expected sources."""

import re
from typing import Any

from ragbench.questions import Question

# [1], [2][3] and the model variant [1, 2], matching citerag's own marker syntax.
MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def check_citations(response: dict[str, Any], question: Question) -> dict[str, Any]:
    """Return citation_precision, citation_recall, uncited and dangling_markers.

    Precision is the share of distinct cited files that are expected; recall the share of
    expected sources that are cited. Both are None for refused answers, and when undefined:
    precision with no citations, recall for a question with no expected sources.
    """
    refused = bool(response.get("refused"))
    citations = response.get("citations") or []
    cited = {c["filename"] for c in citations}
    numbers = {c["n"] for c in citations}
    expected = set(question.expected_sources)
    markers = {int(n) for m in MARKER.findall(response.get("answer") or "") for n in m.split(",")}

    precision = recall = None
    if not refused:
        if cited:
            precision = len(cited & expected) / len(cited)
        if expected:
            recall = len(cited & expected) / len(expected)
    return {
        "citation_precision": precision,
        "citation_recall": recall,
        "uncited": not refused and not citations,
        "dangling_markers": sorted(markers - numbers),
    }
