"""Command-line interface.

ragbench retrieval --questions FILE [--k N] [--out FILE] [--fail-under METRIC=MIN ...]
ragbench answers --questions FILE [--k N] [--judge] [--out FILE] [--fail-under METRIC=MIN ...]
ragbench report RESULTS [--format markdown|html] [-o FILE]
"""

import argparse
import json
import sys
from datetime import UTC, datetime

from ragbench import __version__
from ragbench.answers import run_answers
from ragbench.client import CiteragClient
from ragbench.judge import Judge
from ragbench.questions import load_questions
from ragbench.report import read_results, to_html, to_markdown
from ragbench.retrieval import run_retrieval
from ragbench.settings import load_settings


def positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {value!r}")
    return n


# Metrics where higher is better; retrieval names match the `name@k` summary keys.
FAIL_UNDER_METRICS = {
    "retrieval": ("hit_rate", "recall"),
    "answers": ("citation_precision", "citation_recall", "correct_refusal_rate", "faithfulness"),
}


def threshold(value: str) -> tuple[str, float]:
    name, _, minimum = value.partition("=")
    try:
        return name.strip(), float(minimum)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected METRIC=MIN, got {value!r}") from None


def below_thresholds(summary: dict, thresholds: list[tuple[str, float]], k: int) -> list[str]:
    """One line per metric below its threshold; a metric with no value (n/a) counts as below."""
    failing = []
    for name, minimum in thresholds:
        value = summary.get(f"{name}@{k}", summary.get(name))
        if value is None or value < minimum:
            shown = "n/a" if value is None else f"{value:.3f}"
            failing.append(f"{name} {shown} is below {minimum:g}")
    return failing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragbench", description="Evaluate a RAG service.")
    parser.add_argument("--version", action="version", version=f"ragbench {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    retrieval = commands.add_parser("retrieval", help="score retrieval hit rate and recall@k")
    answers = commands.add_parser("answers", help="check answers: refusals, citations, judge")
    for name, command in (("retrieval", retrieval), ("answers", answers)):
        command.add_argument("--questions", required=True, help="labeled question set (JSONL)")
        command.add_argument("--k", type=positive_int, help="results to evaluate (RAGBENCH_K)")
        command.add_argument("--out", help="write per-question results as JSONL")
        command.add_argument(
            "--fail-under",
            action="append",
            default=[],
            type=threshold,
            metavar="METRIC=MIN",
            help="exit 1 when METRIC is below MIN (repeatable): "
            + ", ".join(FAIL_UNDER_METRICS[name]),
        )
    answers.add_argument("--judge", action="store_true", help="score faithfulness with the judge")
    report = commands.add_parser("report", help="Markdown or HTML report from a results file")
    report.add_argument("results", help="results JSONL written with --out")
    report.add_argument("--format", choices=["markdown", "html"], default="markdown")
    report.add_argument("-o", "--output", help="write the report here instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        return write_report(args.results, args.output, args.format)
    known = FAIL_UNDER_METRICS[args.command]
    for name, _ in args.fail_under:
        if name not in known:
            return fail(f"--fail-under: unknown metric {name!r}; choose from {', '.join(known)}")
    try:
        settings = load_settings()
    except ValueError as e:
        return fail(str(e))
    try:
        questions = load_questions(args.questions)
    except OSError as e:
        return fail(f"{args.questions}: {e.strerror or e}")
    except ValueError as e:
        return fail(f"{args.questions}: {e}")
    k = args.k or settings.k

    started = datetime.now(UTC).isoformat(timespec="seconds")
    client = CiteragClient(settings.target_url, settings.api_key, settings.collection)
    judge = None
    try:
        if args.command == "retrieval":
            out = run_retrieval(questions, client.search, k)
        else:
            if args.judge:
                if not settings.judge_api_key:
                    warn("RAGBENCH_JUDGE_API_KEY is not set; faithfulness is skipped")
                judge = Judge(settings.judge_base_url, settings.judge_model, settings.judge_api_key)
            out = run_answers(questions, client.ask, k, judge.score if judge else None)
    finally:
        client.close()
        if judge:
            judge.close()

    if args.out:
        header = {
            "command": args.command,
            "date": started,
            "target_url": settings.target_url,
            "summary": out["summary"],
        }
        with open(args.out, "w", encoding="utf-8") as f:
            for row in [header, *out["results"]]:
                f.write(json.dumps(row) + "\n")
    print_summary(out["summary"])
    failing = below_thresholds(out["summary"], args.fail_under, k)
    for line in failing:
        print(f"ragbench: fail-under: {line}", file=sys.stderr)
    return 1 if failing else 0


def write_report(path: str, output: str | None, format: str = "markdown") -> int:
    try:
        results, header = read_results(path)
    except OSError as e:
        return fail(f"{path}: {e.strerror or e}")
    except ValueError as e:
        return fail(f"{path}: {e}")
    render = to_html if format == "html" else to_markdown
    text = render(results, header["summary"], header.get("target_url", ""), header.get("date", ""))
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


def warn(message: str) -> None:
    print(f"ragbench: warning: {message}", file=sys.stderr)


def fail(message: str) -> int:
    print(f"ragbench: error: {message}", file=sys.stderr)
    return 2


def print_summary(summary: dict) -> None:
    width = max(14, *(len(key) + 2 for key in summary))
    for key, value in summary.items():
        if isinstance(value, float):
            value = f"{value:.3f}"
        elif value is None:
            value = "n/a"
        print(f"{key:<{width}}{value}")


if __name__ == "__main__":
    sys.exit(main())
