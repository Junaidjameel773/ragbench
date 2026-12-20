"""Reports from a results file written by `ragbench retrieval|answers --out`."""

import html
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

    failed, errors = split(results)
    lines += ["", "## Failures", ""]
    if failed:
        lines += ["| ID | Problems | Detail |", "|----|----------|--------|"]
        for r, p in failed:
            lines.append(f"| {cell(r['id'])} | {cell('; '.join(p))} | {cell(detail(r))} |")
    else:
        lines.append("No failures.")

    if errors:
        lines += ["", "## Errors", "", "| ID | Error |", "|----|-------|"]
        lines += [f"| {cell(r['id'])} | {cell(r['error'])} |" for r in errors]
    return "\n".join(lines) + "\n"


CSS = """
body { font: 15px/1.5 system-ui, sans-serif; max-width: 960px; margin: 2em auto; padding: 0 1em;
  color: #222; }
table { border-collapse: collapse; width: 100%; margin: 0.5em 0 1.5em; }
th, td { border: 1px solid #ccc; padding: 0.35em 0.6em; text-align: left; vertical-align: top; }
th { background: #f3f3f3; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.fail td { background: #fdecea; }
tr.fail td:first-child { border-left: 4px solid #c62828; }
.detail { white-space: pre-wrap; }
"""


def to_html(
    results: list[dict[str, Any]], summary: dict[str, Any], target_url: str = "", date: str = ""
) -> str:
    """Self-contained HTML report with the same sections as `to_markdown`; no scripts."""
    e = html.escape
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        '<head><meta charset="utf-8"><title>ragbench report</title>',
        f"<style>{CSS}</style></head>",
        "<body>",
        "<h1>ragbench report</h1>",
        "<ul>",
        f"<li>Run: {e(date or 'n/a')}</li>",
        f"<li>Target: {e(target_url or 'n/a')}</li>",
        f"<li>k: {e(str(summary.get('k', 'n/a')))}</li>",
        f"<li>Questions: {e(str(summary.get('questions', 'n/a')))}</li>",
        "</ul>",
        "<h2>Summary</h2>",
        "<table><tr><th>Metric</th><th>Value</th></tr>",
    ]
    for key, value in summary.items():
        if key not in ("k", "questions"):
            parts.append(f'<tr><td>{e(str(key))}</td><td class="num">{e(fmt(value))}</td></tr>')
    parts.append("</table>")

    failed, errors = split(results)
    parts.append("<h2>Failures</h2>")
    if failed:
        parts.append("<table><tr><th>ID</th><th>Problems</th><th>Detail</th></tr>")
        for r, p in failed:
            parts.append(
                f'<tr class="fail"><td>{e(str(r["id"]))}</td><td>{e("; ".join(p))}</td>'
                f'<td class="detail">{e(detail(r))}</td></tr>'
            )
        parts.append("</table>")
    else:
        parts.append("<p>No failures.</p>")

    if errors:
        parts += ["<h2>Errors</h2>", "<table><tr><th>ID</th><th>Error</th></tr>"]
        parts += [
            f'<tr class="fail"><td>{e(str(r["id"]))}</td><td>{e(str(r["error"]))}</td></tr>'
            for r in errors
        ]
        parts.append("</table>")
    parts += ["</body>", "</html>"]
    return "\n".join(parts) + "\n"


def split(results: list[dict[str, Any]]) -> tuple[list, list]:
    """(failed results with their problems, errored results)."""
    failed = [(r, p) for r in results if "error" not in r and (p := problems(r))]
    return failed, [r for r in results if "error" in r]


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
