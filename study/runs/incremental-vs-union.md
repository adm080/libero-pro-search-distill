# Incremental training vs retraining on the union (round 2 data)

Incremental: the round-1 expert trained 6,000 more steps on the round-2 successes only. Union: round 2 as run (official weights, 6,000 steps on rounds 1 + 2). Same recipe otherwise; same 2,000 official episodes and seeds.

| Suite | Plain | Union (round 2) | Incremental | Incremental vs union: rescued / broken | p |
|---|---:|---:|---:|---:|---:|
| Spatial | 249 | 251 | 278 | 48 / 21 | 0.00155 |
| Object | 103 | 198 | 198 | 25 / 25 | 1 |
| Goal | 181 | 176 | 188 | 28 / 16 | 0.0961 |
| Long | 42 | 56 | 57 | 16 / 15 | 1 |
| **All** | 575 | 681 | 721 | 117 / 77 | 0.00498 |

| Task | Union | Incremental |
|---|---:|---:|
| Long 0 | 0 | 0 |
| Long 1 | 20 | 28 |
| Long 2 | 2 | 0 |
| Long 3 | 0 | 0 |
| Long 4 | 0 | 0 |
| Long 5 | 34 | 29 |
| Long 6 | 0 | 0 |
| Long 7 | 0 | 0 |
| Long 8 | 0 | 0 |
| Long 9 | 0 | 0 |
| Goal 0 | 0 | 0 |
| Goal 1 | 37 | 38 |
| Goal 2 | 0 | 0 |
| Goal 3 | 44 | 48 |
| Goal 4 | 0 | 0 |
| Goal 5 | 0 | 0 |
| Goal 6 | 0 | 0 |
| Goal 7 | 49 | 50 |
| Goal 8 | 40 | 37 |
| Goal 9 | 6 | 15 |
| Object 0 | 43 | 42 |
| Object 1 | 50 | 50 |
| Object 2 | 0 | 0 |
| Object 3 | 25 | 25 |
| Object 4 | 0 | 0 |
| Object 5 | 24 | 33 |
| Object 6 | 45 | 40 |
| Object 7 | 0 | 0 |
| Object 8 | 0 | 0 |
| Object 9 | 11 | 8 |
| Spatial 0 | 50 | 50 |
| Spatial 1 | 18 | 25 |
| Spatial 2 | 49 | 48 |
| Spatial 3 | 0 | 0 |
| Spatial 4 | 30 | 34 |
| Spatial 5 | 49 | 48 |
| Spatial 6 | 0 | 0 |
| Spatial 7 | 7 | 26 |
| Spatial 8 | 48 | 47 |
| Spatial 9 | 0 | 0 |