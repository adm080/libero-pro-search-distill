# Per-scene DYCORS: libero_spatial_swap task 1

Lever: 8 noise knobs; fixed base noise per scene (deterministic objective); stop at 3 successes or 80 tries; 5 actions per replan.

| Scene | Plain pi0.5 (x = 0) | Tries | Successes | First success at try |
|---:|:---:|---:|---:|---:|
| 0 | fail | 73 | 3 | 50 |
| 1 | fail | 73 | 3 | 10 |
| 2 | fail | 21 | 3 | 10 |
| 3 | fail | 23 | 3 | 5 |
| 4 | fail | 80 | 1 | 70 |
| 5 | fail | 80 | 0 | - |
| 6 | fail | 5 | 3 | 1 |
| 7 | fail | 15 | 3 | 3 |
| 8 | fail | 80 | 2 | 19 |
| 10 | fail | 80 | 1 | 45 |
| 11 | success | 7 | 3 | 0 |
| 14 | fail | 21 | 3 | 7 |
| 15 | fail | 10 | 3 | 5 |
| 16 | fail | 80 | 0 | - |
| 17 | fail | 80 | 0 | - |
| 18 | fail | 14 | 3 | 7 |
| 19 | fail | 30 | 3 | 2 |
| 20 | fail | 80 | 0 | - |
| 21 | fail | 80 | 0 | - |
| 22 | fail | 80 | 1 | 7 |
| 23 | fail | 73 | 3 | 23 |
| 24 | fail | 33 | 3 | 28 |
| 25 | fail | 55 | 3 | 23 |
| 26 | fail | 80 | 3 | 33 |

Scenes with at least one success: 19/24; plain pi0.5 succeeded in 1/24; total tries 1253; successful episodes saved 50.