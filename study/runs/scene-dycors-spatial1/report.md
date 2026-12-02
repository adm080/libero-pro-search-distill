# Per-scene DYCORS: libero_spatial_swap task 1

Lever: 8 noise knobs; fixed base noise per scene (deterministic objective); stop at 3 successes or 200 tries; 5 actions per replan.

| Scene | Plain pi0.5 (x = 0) | Tries | Successes | First success at try |
|---:|:---:|---:|---:|---:|
| 0 | fail | 9 | 3 | 3 |
| 1 | fail | 61 | 3 | 2 |
| 2 | success | 15 | 3 | 0 |
| 3 | success | 6 | 3 | 0 |
| 4 | fail | 17 | 3 | 3 |
| 5 | fail | 53 | 3 | 22 |
| 6 | fail | 9 | 3 | 4 |
| 7 | success | 4 | 3 | 0 |
| 8 | fail | 5 | 3 | 2 |
| 9 | fail | 200 | 0 | - |
| 10 | fail | 7 | 3 | 3 |
| 11 | success | 4 | 3 | 0 |
| 12 | fail | 200 | 0 | - |
| 13 | fail | 200 | 0 | - |
| 14 | success | 4 | 3 | 0 |
| 15 | fail | 5 | 3 | 1 |
| 16 | fail | 10 | 3 | 1 |
| 17 | fail | 6 | 3 | 1 |
| 18 | fail | 6 | 3 | 2 |
| 19 | fail | 10 | 3 | 7 |
| 20 | success | 19 | 3 | 0 |
| 21 | fail | 110 | 3 | 25 |
| 22 | fail | 200 | 2 | 143 |
| 23 | fail | 13 | 3 | 5 |
| 24 | fail | 122 | 3 | 13 |
| 25 | fail | 70 | 3 | 12 |
| 26 | fail | 10 | 3 | 1 |
| 27 | fail | 9 | 3 | 2 |
| 28 | success | 7 | 3 | 0 |
| 29 | fail | 24 | 3 | 11 |

Scenes with at least one success: 27/30; plain pi0.5 succeeded in 7/30; total tries 1415; successful episodes saved 80.