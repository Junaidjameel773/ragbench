# citerag sample question set

`questions.jsonl` holds 14 labeled questions about the sample documents shipped in
[citerag](https://github.com/Junaidjameel773/citerag): `samples/bike-care.pdf`,
`eval/docs/solar.md` and `eval/docs/sourdough.md`. Two questions need two documents and
two cannot be answered from any of them.

## 1. Load the documents into the `eval` collection

Start citerag (see its README), then upload the three files from a citerag checkout:

```bash
cd citerag
for f in samples/bike-care.pdf eval/docs/solar.md eval/docs/sourdough.md; do
  curl -F "file=@$f" "http://localhost:8000/documents?collection=eval"
done
```

Add `-H "Authorization: Bearer <key>"` if citerag has `CITERAG_API_KEYS` set.

## 2. Run the retrieval eval

From the ragbench checkout (defaults: `RAGBENCH_TARGET_URL=http://localhost:8000`,
`RAGBENCH_COLLECTION=eval`; set `RAGBENCH_API_KEY` to the same key if auth is on):

```bash
uv run ragbench retrieval --questions examples/citerag/questions.jsonl --k 5 --out results.jsonl
```

The two unanswerable questions are skipped by the retrieval eval and counted as `skipped`.

## 3. Check answers, citations and refusals

```bash
uv run ragbench answers --questions examples/citerag/questions.jsonl --k 5 --judge --out answers.jsonl
```

All 14 questions go to `/ask`; the two unanswerable ones should come back refused.
`--judge` scores faithfulness and needs `RAGBENCH_JUDGE_API_KEY`; drop it to skip scoring.

## 4. Write a report

```bash
uv run ragbench report answers.jsonl --format html -o answers.html
```

Add `--fail-under` to step 2 or 3 to make the command exit 1 when quality drops, e.g.
`--fail-under hit_rate=0.8` or `--fail-under correct_refusal_rate=1`; see
[`docs/ci-example.yml`](../../docs/ci-example.yml) for a full CI job.
