# Per-scene DYCORS: libero_spatial_swap task 1

Lever: 8 noise knobs; fixed base noise per scene (deterministic objective); stop at 3 successes or 80 tries; 5 actions per replan.

| Scene | Plain pi0.5 (x = 0) | Tries | Successes | First success at try |
|---:|:---:|---:|---:|---:|
| 0 | fail | 17 | 3 | 11 |
| 1 | fail | 41 | 3 | 24 |
| 2 | success | 7 | 3 | 0 |
| 3 | success | 15 | 3 | 0 |
| 4 | success | 6 | 3 | 0 |
| 5 | fail | 80 | 1 | 43 |
| 6 | success | 7 | 3 | 0 |
| 7 | fail | 6 | 3 | 3 |
| 8 | fail | 13 | 3 | 5 |
| 10 | success | 3 | 3 | 0 |
| 11 | fail | 18 | 3 | 7 |
| 14 | success | 4 | 3 | 0 |
| 15 | success | 5 | 3 | 0 |
| 16 | fail | 15 | 3 | 8 |
| 17 | fail | 5 | 3 | 1 |
| 18 | success | 6 | 3 | 0 |
| 19 | success | 10 | 3 | 0 |
| 20 | fail | 7 | 3 | 3 |
| 21 | fail | 80 | 0 | - |
| 22 | fail | 13 | 3 | 3 |
| 23 | success | 4 | 3 | 0 |
| 24 | fail | 16 | 3 | 3 |
| 25 | success | 4 | 3 | 0 |
| 26 | fail | 32 | 3 | 12 |

Scenes with at least one success: 23/24; plain pi0.5 succeeded in 11/24; total tries 414; successful episodes saved 67.