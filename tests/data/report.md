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
