<div align="center">

# ragbench

**Measure whether your RAG system finds the right sources and cites them honestly.**

[![CI](https://github.com/Junaidjameel773/ragbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaidjameel773/ragbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3670A0?logo=python&logoColor=ffdd54)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-active%20development-orange)

</div>

ragbench is a small evaluation harness for retrieval-augmented generation. You give it a labeled question set (each question with the sources that answer it), point it at a running RAG service, and it reports retrieval hit rate and recall@k, whether answers are faithful to their cited passages, whether citations point at the right sources, and whether unanswerable questions are refused. Results land in a Markdown or HTML report you can commit or attach to a PR.

The first target is [citerag](https://github.com/Junaidjameel773/citerag) (`POST /search`, `POST /ask`).

## Features

| Feature | Status |
|---------|--------|
| Retrieval metrics: hit@k, hit rate@k, recall@k (library functions) | Done |
| Labeled question set loader (JSONL) with validation | Done |
| citerag client for `/search` and `/ask` | Done |
| Retrieval evaluation run with per-question results | Done |
| `ragbench retrieval` command-line interface | Done |
| Sample labeled question set for citerag ([`examples/citerag`](examples/citerag)) | Done |
| Citation checks: precision/recall against expected sources, uncited answers (library function) | Done |
| Refusal checks for unanswerable questions (library functions) | Done |
| Answer faithfulness scoring with an LLM judge (library class) | Done |
| `ragbench answers` run: refusals, citations and optional faithfulness per question | Done |
| Markdown report (`ragbench report`) | Done |
| Self-contained HTML report (`ragbench report --format html`) | Done |
| `--fail-under` thresholds for CI gating ([example workflow](docs/ci-example.yml)) | Done |

## Architecture

```mermaid
flowchart LR
    Q[questions.jsonl] --> L[Loader]
    L --> R[Runner]
    R -->|POST /search| T[(RAG service<br/>citerag)]
    R -->|POST /ask| T
    T --> R
    R --> M[Retrieval metrics<br/>hit rate, recall@k]
    R --> C[Citation and refusal checks]
    R --> J[Faithfulness judge<br/>OpenAI-compatible LLM]
    M --> S[Results JSONL]
    C --> S
    J --> S
    S --> MD[Markdown report]
    S --> HT[HTML report]
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Junaidjameel773/ragbench.git
cd ragbench
uv sync
uv run pytest
cp .env.example .env   # point RAGBENCH_TARGET_URL at your RAG service
```

### Walkthrough: evaluate a local citerag

With [citerag](https://github.com/Junaidjameel773/citerag) running on `localhost:8000` (see its README) and both repos checked out side by side, from the `ragbench` directory:

```bash
for f in ../citerag/samples/bike-care.pdf ../citerag/eval/docs/solar.md ../citerag/eval/docs/sourdough.md; do
  curl -F "file=@$f" "http://localhost:8000/documents?collection=eval"; done
uv run ragbench retrieval --questions examples/citerag/questions.jsonl --out retrieval.jsonl
uv run ragbench answers --questions examples/citerag/questions.jsonl --judge --out answers.jsonl
uv run ragbench report answers.jsonl --format html -o answers.html
```

The defaults already target `http://localhost:8000` and the `eval` collection; `--judge` needs `RAGBENCH_JUDGE_API_KEY` (without it, faithfulness is skipped with a warning). Open `answers.html` to see which questions failed and why.

## Configuration

Settings are read from environment variables, falling back to a `.env` file in the working directory (simple `KEY=VALUE` lines; the real environment wins, empty values mean unset). `load_settings()` returns them as a frozen `Settings` dataclass; `RAGBENCH_K` must be an integer >= 1 and a trailing slash on `RAGBENCH_TARGET_URL` is dropped.

| Variable | Default | Description |
|----------|---------|-------------|
| `RAGBENCH_TARGET_URL` | `http://localhost:8000` | Base URL of the RAG service under test |
| `RAGBENCH_API_KEY` | | Bearer token sent to the target, if it requires auth |
| `RAGBENCH_COLLECTION` | `eval` | citerag collection to query |
| `RAGBENCH_K` | `5` | Number of retrieved results to evaluate |
| `RAGBENCH_JUDGE_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint for the faithfulness judge |
| `RAGBENCH_JUDGE_MODEL` | `gpt-4o-mini` | Judge model name |
| `RAGBENCH_JUDGE_API_KEY` | | Judge API key; faithfulness scoring is skipped when empty |

## Usage

### Question set format

One JSON object per line. `reference_answer` is optional and blank lines are skipped. Answerable questions need at least one expected source; unanswerable ones need an empty list. `load_questions` raises `ValueError` naming the line for invalid JSON, missing or mistyped fields, and duplicate ids.

```json
{"id": "q1", "question": "When should disc brake pads be replaced?", "expected_sources": ["bike-care.pdf"], "answerable": true}
{"id": "q2", "question": "What is the capital of Mars?", "expected_sources": [], "answerable": false}
```

[`examples/citerag/questions.jsonl`](examples/citerag/questions.jsonl) is a ready-made set for citerag's sample documents; [`examples/citerag/README.md`](examples/citerag/README.md) shows how to ingest them and run it.

### Python API

| Function | Description |
|----------|-------------|
| `load_questions(path)` | Read and validate a JSONL question set into a list of `Question` |
| `load_settings(env=os.environ, dotenv=".env")` | Read `RAGBENCH_*` settings into a `Settings` dataclass |
| `CiteragClient(base_url, api_key="", collection="", timeout=60.0)` | citerag client: `.search(query, k)` returns ranked source filenames, `.ask(question, k)` returns the raw `/ask` JSON; non-2xx raises `CiteragError` |
| `run_retrieval(questions, search, k)` | Run each answerable question through `search(query, k)`; returns per-question `results` (`id`, `retrieved`, `hit`, `recall`, `seconds`, or `error`) and a `summary` (`hit_rate@k`, `recall@k`, `questions`, `skipped`, `errors`) |
| `run_answers(questions, ask, k, judge=None)` | Run every question through `ask(question, k)` (an `/ask` response) and check refusal, citations and, if `judge(question, response)` is given (e.g. `Judge(...).score`), faithfulness; returns per-question `results` and a `summary` (see [answer results](#answer-results)) |
| `check_citations(response, question)` | Score an `/ask` response: `citation_precision` (share of distinct cited files that are expected), `citation_recall` (share of expected sources cited), `uncited` (not refused, cites nothing), `dangling_markers` (`[n]` markers with no citation `n`). Precision and recall are `None` for refused answers or when undefined (no citations, no expected sources) |
| `check_refusal(response, question)` | `refused` from an `/ask` response and `refusal_correct` (refused if and only if the question is not answerable) |
| `Judge(base_url, model, api_key="", timeout=60.0)` | Faithfulness judge on an OpenAI-compatible `/chat/completions` endpoint: `.score(question, response)` sends the question, the answer and the cited passage texts and returns `{"score", "reason", "raw"}`. `score` is in [0, 1], or `None` for refused answers, a missing API key, a failed request, or a reply that is not `{"score": float, "reason": str}` (the reply text is then in `raw`); it never raises |
| `refusal_rates(outcomes)` | From `(answerable, refused)` pairs: `correct_refusal_rate` on unanswerable questions, `false_refusal_rate` on answerable ones; `None` when there are no questions of that kind |
| `read_results(path)` | Read a results file written with `--out` into `(results, header)`; raises `ValueError` naming the bad line, or when there is no summary line |
| `to_markdown(results, summary, target_url="", date="")` | Markdown report: run header, summary table, failures and errors |
| `to_html(results, summary, target_url="", date="")` | The same report as one self-contained HTML page (inline CSS, no scripts); all result text is escaped |
| `recall_at_k(retrieved, relevant, k)` | Fraction of relevant sources in the top `k` retrieved results (repeats count once) |
| `hit_at_k(retrieved, relevant, k)` | `True` when any relevant source is in the top `k` |
| `hit_rate_at_k(runs, k)` | Share of `(retrieved, relevant)` pairs with a hit in the top `k` |

```python
from ragbench import hit_rate_at_k, recall_at_k

retrieved = ["bike-care.pdf", "faq.md", "bike-care.pdf"]
recall_at_k(retrieved, {"bike-care.pdf", "tires.md"}, k=3)  # 0.5
hit_rate_at_k([(retrieved, {"faq.md"}), (retrieved, {"x.md"})], k=2)  # 0.5
```

### CLI

```bash
uv run ragbench retrieval --questions questions.jsonl --k 5 --out results.jsonl
```

`ragbench retrieval` loads the question set, queries the target's `/search` for each answerable question (target URL, API key and collection come from the settings above) and prints a summary:

```text
k             5
questions     12
skipped       2
errors        0
hit_rate@5    0.900
recall@5      0.850
```

| Option | Description |
|--------|-------------|
| `--questions FILE` | Labeled question set (JSONL), required |
| `--k N` | Number of results to evaluate; overrides `RAGBENCH_K` |
| `--out FILE` | Write results as JSONL: a header line (`command`, `date` in UTC, `target_url`, `summary`), then one JSON object per question |
| `--fail-under METRIC=MIN` | Exit 1 when a summary metric is below `MIN`; repeatable. `retrieval`: `hit_rate`, `recall` (the `@k` metrics); `answers`: `citation_precision`, `citation_recall`, `correct_refusal_rate`, `faithfulness`. A metric with no value (`n/a`, e.g. `faithfulness` without `--judge`) counts as below |
| `--version` | Print the ragbench version |

Exit code is 0 after a run (failed searches are counted under `errors`), 1 when a `--fail-under` threshold is missed (the summary and `--out` file are still written, and stderr lists each failing metric, e.g. `ragbench: fail-under: hit_rate 0.750 is below 0.8`), 2 for a missing or invalid question file, bad settings or an unknown `--fail-under` metric, with a one-line error on stderr.

#### Retrieval results

After the header line, `--out` writes one JSON object per answerable question:

| Field | Description |
|-------|-------------|
| `id` | From the question set |
| `retrieved` | Source filenames returned by `/search`, in rank order |
| `hit`, `recall` | See `hit_at_k` and `recall_at_k` |
| `seconds` | Time for the question |

A question whose `/search` call fails gets only `id`, `error` and `seconds`, and the run continues.

```bash
uv run ragbench answers --questions questions.jsonl --k 5 --judge --out answers.jsonl
```

`ragbench answers` sends every question (answerable or not) to the target's `/ask` and checks refusals and citations; with `--judge` it also scores faithfulness using the `RAGBENCH_JUDGE_*` settings (a warning is printed and scoring skipped when `RAGBENCH_JUDGE_API_KEY` is empty). It takes the same `--questions`, `--k`, `--out` and `--fail-under` options and exit codes as `retrieval`, and prints:

```text
k                     5
questions             14
errors                0
citation_precision    0.917
citation_recall       0.875
uncited               1
correct_refusal_rate  1.000
false_refusal_rate    0.083
judged                11
faithfulness          0.864
```

Citation precision and recall are means over the answers where they are defined, `uncited` counts answers that cite nothing, and `faithfulness` is the mean over judged answers only (`judged` of them).

#### Answer results

After the header line, `--out` writes one JSON object per question:

| Field | Description |
|-------|-------------|
| `id`, `answerable` | From the question set |
| `answer`, `cited` | Answer text and cited filenames, in citation order |
| `refused`, `refusal_correct` | See `check_refusal` |
| `citation_precision`, `citation_recall`, `uncited`, `dangling_markers` | See `check_citations` |
| `faithfulness`, `faithfulness_reason` | Judge score in [0, 1] and reason; `null` score when not judged |
| `judge_raw` | Judge reply text, only when it could not be parsed |
| `seconds` | Time for the question |

A question whose `/ask` call fails gets only `id`, `error` and `seconds`, and the run continues.

#### Reports

```bash
uv run ragbench report answers.jsonl -o report.md
```

`ragbench report RESULTS [--format markdown|html] [-o FILE]` turns a results file from `retrieval` or `answers` into Markdown (stdout without `-o`): a header with run date, target URL, k and question count, a summary table of the run's metrics, a **Failures** table listing only questions with a retrieval miss, a wrong refusal, citation precision below 1 or faithfulness below 0.5, and an **Errors** table when any question failed. Pipes and newlines in answers are escaped so tables stay intact. Exit code 2 for a missing or invalid results file.

Example output for an `answers` run (from [`tests/data/report.md`](tests/data/report.md)):

```markdown
# ragbench report

- Run: 2026-12-18T09:30:00+00:00
- Target: http://localhost:8000
- k: 5
- Questions: 6

## Summary

| Metric | Value |
|--------|-------|
| errors | 1 |
| citation_precision | 0.750 |
| citation_recall | 0.875 |
| uncited | 1 |
| correct_refusal_rate | 0.500 |
| false_refusal_rate | 0.333 |
| judged | 3 |
| faithfulness | 0.650 |

## Failures

| ID | Problems | Detail |
|----|----------|--------|
| wrong-cite | citation precision 0.50 | Use a \| b split<br>then feed it [1][2].<br>cited: sourdough.md, solar.md |
| unfaithful | faithfulness 0.45 | Panels last 100 years [1].<br>cited: solar.md |
| over-refused | refused an answerable question | I don't know.<br>cited: none |
| mars | answered an unanswerable question | Mars has no capital.<br>cited: none |

## Errors

| ID | Error |
|----|-------|
| broken | CiteragError: POST /ask failed with status 502: bad \| gateway |
```

```bash
uv run ragbench report answers.jsonl --format html -o report.html
```

`--format html` writes the same sections as one HTML file with inline CSS and no JavaScript, so it opens offline and can be attached to a PR or CI run. Failed and errored rows are highlighted, and all answer, error and source text is HTML-escaped. `--format markdown` is the default.

#### CI gating

```bash
uv run ragbench retrieval --questions questions.jsonl --fail-under hit_rate=0.8 --fail-under recall=0.7
```

[`docs/ci-example.yml`](docs/ci-example.yml) is a GitHub Actions job that starts citerag, loads its sample documents, runs both evals with thresholds and uploads the HTML reports.

## Development

```bash
uv sync                      # install dependencies
uv run pytest                # run tests
uv run ruff check .          # lint
uv run ruff format .         # format
uv run ruff format --check . # verify formatting (CI)
```

## Roadmap

All three milestones have shipped; see [releases](https://github.com/Junaidjameel773/ragbench/releases).

- **v0.1.0 Core retrieval eval:** question set loader, settings, citerag client, retrieval runner, CLI, sample question set
- **v0.2.0 Answers and citations:** citation checks, refusal checks, LLM faithfulness judge, answer runner, end-to-end test
- **v0.3.0 Reports and ship:** Markdown and HTML reports, `--fail-under` thresholds, docs, release

## License

[MIT](LICENSE)
