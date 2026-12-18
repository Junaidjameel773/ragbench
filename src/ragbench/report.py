"""Reports from a results file written by `ragbench retrieval|answers --out`."""

import json
from pathlib import Path
from typing import Any

FAITHFULNESS_FLOOR = 0.5


def read_results(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (per-question results, header). The header is the line holding `summary`."""
    results: list[dict[str, Any]] = []
    header: dict[str, Any] | None = None
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"line {lineno}: invalid JSON: {e.msg}") from None
            if isinstance(row, dict) and isinstance(row.get("summary"), dict):
                header = row
            elif isinstance(row, dict) and "id" in row:
                results.append(row)
            else:
                raise ValueError(f"line {lineno}: expected a result with 'id' or a summary line")
    if header is None:
        raise ValueError("no summary line; write results with `ragbench ... --out`")
    return results, header


def problems(result: dict[str, Any]) -> list[str]:
    """Why a result counts as a failure; empty when it does not."""
    out = []
    if result.get("hit") is False:
        out.append("retrieval miss")
    if result.get("refusal_correct") is False:
        out.append(
            "refused an answerable question"
            if result["refused"]
            else "answered an unanswerable question"
        )
    precision = result.get("citation_precision")
    if precision is not None and precision < 1:
        out.append(f"citation precision {precision:.2f}")
    faithfulness = result.get("faithfulness")
    if faithfulness is not None and faithfulness < FAITHFULNESS_FLOOR:
        out.append(f"faithfulness {faithfulness:.2f}")
    return out


def to_markdown(
    results: list[dict[str, Any]], summary: dict[str, Any], target_url: str = "", date: str = ""
) -> str:
    """Markdown report: run header, summary table, failures and errors."""
    lines = [
        "# ragbench report",
        "",
        f"- Run: {date or 'n/a'}",
        f"- Target: {target_url or 'n/a'}",
        f"- k: {summary.get('k', 'n/a')}",
        f"- Questions: {summary.get('questions', 'n/a')}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for key, value in summary.items():
        if key not in ("k", "questions"):
            lines.append(f"| {cell(key)} | {fmt(value)} |")

    failed = [(r, problems(r)) for r in results if "error" not in r]
    failed = [(r, p) for r, p in failed if p]
    lines += ["", "## Failures", ""]
    if failed:
        lines += ["| ID | Problems | Detail |", "|----|----------|--------|"]
        for r, p in failed:
            lines.append(f"| {cell(r['id'])} | {cell('; '.join(p))} | {cell(detail(r))} |")
    else:
        lines.append("No failures.")

    errors = [r for r in results if "error" in r]
    if errors:
        lines += ["", "## Errors", "", "| ID | Error |", "|----|-------|"]
        lines += [f"| {cell(r['id'])} | {cell(r['error'])} |" for r in errors]
    return "\n".join(lines) + "\n"


def detail(result: dict[str, Any]) -> str:
    if "answer" in result:
        cited = ", ".join(result.get("cited") or []) or "none"
        return f"{result['answer'] or ''}\ncited: {cited}"
    return "retrieved: " + (", ".join(result.get("retrieved") or []) or "none")


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "n/a" if value is None else str(value)


def cell(text: Any) -> str:
    """Make text safe for one Markdown table cell: escape pipes, newlines become <br>."""
    text = str(text).replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")
