# Search-then-distill on LIBERO-PRO Position (ft-incremental-r1-r2)

Full action-expert training (430,098,464 parameters) on 893 successful episodes that per-scene DYCORS found on fresh layouts drawn by each task's own placement sampler; no official scene was searched or trained on. Test: the published protocol on all 40 tasks x 50 official scenes, the same seeds as the plain run; no steering at test time.

| Suite | Plain pi0.5 | Updated pi0.5 | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 249/500 | 278/500 | 52 | 23 | 0.0011 |
| Object | 103/500 | 198/500 | 103 | 8 | 0.0000 |
| Goal | 181/500 | 188/500 | 26 | 19 | 0.3713 |
| Long | 42/500 | 57/500 | 26 | 11 | 0.0201 |
| **All 40 tasks** | 575/2000 (28.8%) | **721/2000 (36.0%)** | 207 | 61 | 9.3e-20 |

## Against published models (Position, success %)

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| OpenVLA, pi0 | 0 | 0 | 0 | 0 | 0.0 |
| SimVLA | 29 | 1 | 0 | 3 | 8.3 |
| PatchWAM | — | — | — | — | 8.8 |
| pi0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (retrained pi0.5) | 40 | 26 | 57 | 21 | 36.0 |
| pi0.5 official weights, our stack | 49.8 | 20.6 | 36.2 | 8.4 | 28.8 |
| **pi0.5 + search-then-distill (ours)** | 55.6 | 39.6 | 37.6 | 11.4 | **36.0** |

Published models are evaluated zero-shot; ours learned from simulator reward on fresh layouts of the same tasks (no official scene), so it belongs with reward-trained VLAs.

## Per task

| Suite | Task | Plain | Updated | Training successes found |
|---|---:|---:|---:|---:|
| Spatial | 0 | 47/50 | 50/50 | 30 |
| Spatial | 1 | 9/50 | 25/50 | 211 |
| Spatial | 2 | 50/50 | 48/50 | 30 |
| Spatial | 3 | 0/50 | 0/50 | 0 |
| Spatial | 4 | 29/50 | 34/50 | 0 |
| Spatial | 5 | 49/50 | 48/50 | 30 |
| Spatial | 6 | 0/50 | 0/50 | 0 |
| Spatial | 7 | 16/50 | 26/50 | 0 |
| Spatial | 8 | 49/50 | 47/50 | 30 |
| Spatial | 9 | 0/50 | 0/50 | 0 |
| Object | 0 | 20/50 | 42/50 | 284 |
| Object | 1 | 50/50 | 50/50 | 30 |
| Object | 2 | 0/50 | 0/50 | 0 |
| Object | 3 | 15/50 | 25/50 | 175 |
| Object | 4 | 0/50 | 0/50 | 3 |
| Object | 5 | 8/50 | 33/50 | 207 |
| Object | 6 | 9/50 | 40/50 | 199 |
| Object | 7 | 0/50 | 0/50 | 0 |
| Object | 8 | 0/50 | 0/50 | 0 |
| Object | 9 | 1/50 | 8/50 | 65 |
| Goal | 0 | 0/50 | 0/50 | 0 |
| Goal | 1 | 33/50 | 38/50 | 320 |
| Goal | 2 | 0/50 | 0/50 | 0 |
| Goal | 3 | 47/50 | 48/50 | 30 |
| Goal | 4 | 0/50 | 0/50 | 0 |
| Goal | 5 | 0/50 | 0/50 | 1 |
| Goal | 6 | 0/50 | 0/50 | 0 |
| Goal | 7 | 50/50 | 50/50 | 30 |
| Goal | 8 | 44/50 | 37/50 | 99 |
| Goal | 9 | 7/50 | 15/50 | 80 |
| Long | 0 | 0/50 | 0/50 | 0 |
| Long | 1 | 16/50 | 28/50 | 214 |
| Long | 2 | 0/50 | 0/50 | 4 |
| Long | 3 | 0/50 | 0/50 | 0 |
| Long | 4 | 0/50 | 0/50 | 0 |
| Long | 5 | 26/50 | 29/50 | 268 |
| Long | 6 | 0/50 | 0/50 | 0 |
| Long | 7 | 0/50 | 0/50 | 0 |
| Long | 8 | 0/50 | 0/50 | 0 |
| Long | 9 | 0/50 | 0/50 | 0 |

## Old memory vs new algorithm, same weights and episodes (400 test episodes, 20 tasks, states 20-39)

| Method | Successes | Change vs its plain run |
|---|---:|---:|
| Plain pi0.5 (memory run) | 138 | - |
| Test-time outcome-RBF memory, DYCORS-chosen x | 134 | -1.0 pp |
| Test-time outcome-RBF memory, random-chosen x | 149 | +2.8 pp |
| Plain pi0.5 (official protocol) | 143 | - |
| **Search-then-distill** | **194** | **+12.8 pp** (61 rescued / 10 broken, p = 4.6e-10) |

## Spatial task 1, 100 untouched fresh test layouts (one try each, same per-scene noise)

Plain 27/100, updated 42/100; rescued 30, broken 15, sign test p = 0.0357.