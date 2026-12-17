# CLAUDE.md

Guidance for AI coding assistants working in this repository.

## Scope

- Only work on public repositories owned by `Junaidjameel773` (this repo, and `Junaidjameel773/citerag` as the evaluation target).
- Never read, clone, modify, or open issues/PRs on private repositories.

## Workflow

- One issue per PR. The PR body must contain `Closes #N` for that issue.
- Tests and lint must pass before opening a PR:
  `uv run ruff check . && uv run ruff format --check . && uv run pytest`
- When a feature ships, update the README Features table (status) and the Usage/API section.
- No AI attribution anywhere: no `Co-Authored-By` trailers, no "Generated with" lines, in commits, PRs, issues or code.

## Code

- Keep code simple: stdlib first, few files, no abstractions without a second use.
- Python 3.11+, `src/` layout, `uv` for everything, `pytest` for tests, `ruff` for lint and format.
- No network calls in tests; use `httpx.MockTransport` or fakes.
- Never commit `.env`, data, or `.claude/`.
