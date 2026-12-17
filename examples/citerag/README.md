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
