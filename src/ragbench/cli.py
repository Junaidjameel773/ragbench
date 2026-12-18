"""Command-line interface.

ragbench retrieval --questions FILE [--k N] [--out FILE]
ragbench answers --questions FILE [--k N] [--judge] [--out FILE]
"""

import argparse
import json
import sys

from ragbench import __version__
from ragbench.answers import run_answers
from ragbench.client import CiteragClient
from ragbench.judge import Judge
from ragbench.questions import load_questions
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragbench", description="Evaluate a RAG service.")
    parser.add_argument("--version", action="version", version=f"ragbench {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    retrieval = commands.add_parser("retrieval", help="score retrieval hit rate and recall@k")
    answers = commands.add_parser("answers", help="check answers: refusals, citations, judge")
    for command in (retrieval, answers):
        command.add_argument("--questions", required=True, help="labeled question set (JSONL)")
        command.add_argument("--k", type=positive_int, help="results to evaluate (RAGBENCH_K)")
        command.add_argument("--out", help="write per-question results as JSONL")
    answers.add_argument("--judge", action="store_true", help="score faithfulness with the judge")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
        with open(args.out, "w", encoding="utf-8") as f:
            for result in out["results"]:
                f.write(json.dumps(result) + "\n")
    print_summary(out["summary"])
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
