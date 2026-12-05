# Offline KPI Benchmark

_Generated 2026-12-05T09:37:50Z — tenant `hospital_demo`, 24 golden cases_

| KPI | Result | Target | Pass |
|---|---|---|---|
| Context Recall@K (K=15 edges/seed) | 1.0 | ≥ 0.90 | True |
| Groundedness / faithfulness | 1.0 | ≥ 0.95 | True |
| Multi-hop accuracy (2+3 hop) | 1.0 (2-hop 1.0, 3-hop 1.0) | ≥ 0.88 | True |
| Token reduction (pruning, cold) | 0.8092 | ≥ 0.40 | True |
| Token reduction incl. cache pass | 0.9046 | ≥ 0.40 | — |
| P95 latency cold (in-process, ms) | 17.18 | < 2500 | True |
| P95 latency cache hit (in-process, ms) | 5.34 | < 400 | True |

Latency here is in-process (no network, no concurrency); see `tests/load/` for load-test numbers.

## Per-case results

| id | hops | recall | correct | groundedness | ms | missing-in-graph |
|---|---|---|---|---|---|---|
| S01 | 1 | 1.0 | True | 1.0 | 48.53 |  |
| S02 | 1 | 1.0 | True | 1.0 | 14.707 |  |
| S03 | 1 | 1.0 | True | 1.0 | 16.673 |  |
| S04 | 1 | 1.0 | True | 1.0 | 13.519 |  |
| S05 | 1 | 1.0 | True | 1.0 | 13.179 |  |
| S06 | 1 | 1.0 | True | 1.0 | 12.804 |  |
| S07 | 1 | 1.0 | True | 1.0 | 14.336 |  |
| S08 | 1 | 1.0 | True | 1.0 | 14.217 |  |
| M01 | 2 | 1.0 | True | 1.0 | 15.907 |  |
| M02 | 2 | 1.0 | True | 1.0 | 16.571 |  |
| M03 | 2 | 1.0 | True | 1.0 | 13.732 |  |
| M04 | 2 | 1.0 | True | 1.0 | 16.464 |  |
| M05 | 2 | 1.0 | True | 1.0 | 13.037 |  |
| M06 | 2 | 1.0 | True | 1.0 | 16.306 |  |
| M07 | 2 | 1.0 | True | 1.0 | 15.846 |  |
| M08 | 2 | 1.0 | True | 1.0 | 12.379 |  |
| H01 | 3 | 1.0 | True | 1.0 | 16.631 |  |
| H02 | 3 | 1.0 | True | 1.0 | 16.248 |  |
| H03 | 3 | 1.0 | True | 1.0 | 15.312 |  |
| H04 | 3 | 1.0 | True | 1.0 | 13.702 |  |
| H05 | 3 | 1.0 | True | 1.0 | 16.931 |  |
| H06 | 3 | 1.0 | True | 1.0 | 17.181 |  |
| H07 | 3 | 1.0 | True | 1.0 | 13.909 |  |
| H08 | 3 | 1.0 | True | 1.0 | 15.453 |  |
