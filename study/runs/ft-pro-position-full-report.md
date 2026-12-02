# Search-then-distill on LIBERO-PRO Position (ft-pro-position-full)

Full action-expert training (430,098,464 parameters) on 495 successful episodes that per-scene DYCORS found on fresh layouts drawn by each task's own placement sampler; no official scene was searched or trained on. Test: the published protocol on all 40 tasks x 50 official scenes, the same seeds as the plain run; no steering at test time.

| Suite | Plain pi0.5 | Updated pi0.5 | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 249/500 | 257/500 | 38 | 30 | 0.3961 |
| Object | 103/500 | 156/500 | 63 | 10 | 0.0000 |
| Goal | 181/500 | 175/500 | 16 | 22 | 0.4177 |
| Long | 42/500 | 47/500 | 16 | 11 | 0.4421 |
| **All 40 tasks** | 575/2000 (28.8%) | **635/2000 (31.8%)** | 133 | 73 | 3.5e-05 |

## Against published models (Position, success %)

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| OpenVLA, pi0 | 0 | 0 | 0 | 0 | 0.0 |
| SimVLA | 29 | 1 | 0 | 3 | 8.3 |
| PatchWAM | — | — | — | — | 8.8 |
| pi0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (retrained pi0.5) | 40 | 26 | 57 | 21 | 36.0 |
| pi0.5 official weights, our stack | 49.8 | 20.6 | 36.2 | 8.4 | 28.8 |
| **pi0.5 + search-then-distill (ours)** | 51.4 | 31.2 | 35.0 | 9.4 | **31.8** |

Published models are evaluated zero-shot; ours learned from simulator reward on fresh layouts of the same tasks (no official scene), so it belongs with reward-trained VLAs.

## Per task

| Suite | Task | Plain | Updated | Training successes found |
|---|---:|---:|---:|---:|
| Spatial | 0 | 47/50 | 49/50 | 10 |
| Spatial | 1 | 9/50 | 11/50 | 47 |
| Spatial | 2 | 50/50 | 49/50 | 10 |
| Spatial | 3 | 0/50 | 0/50 | 0 |
| Spatial | 4 | 29/50 | 37/50 | 0 |
| Spatial | 5 | 49/50 | 46/50 | 10 |
| Spatial | 6 | 0/50 | 0/50 | 0 |
| Spatial | 7 | 16/50 | 19/50 | 0 |
| Spatial | 8 | 49/50 | 46/50 | 10 |
| Spatial | 9 | 0/50 | 0/50 | 0 |
| Object | 0 | 20/50 | 35/50 | 44 |
| Object | 1 | 50/50 | 50/50 | 10 |
| Object | 2 | 0/50 | 0/50 | 0 |
| Object | 3 | 15/50 | 27/50 | 18 |
| Object | 4 | 0/50 | 0/50 | 0 |
| Object | 5 | 8/50 | 25/50 | 26 |
| Object | 6 | 9/50 | 12/50 | 15 |
| Object | 7 | 0/50 | 0/50 | 0 |
| Object | 8 | 0/50 | 0/50 | 0 |
| Object | 9 | 1/50 | 7/50 | 0 |
| Goal | 0 | 0/50 | 0/50 | 0 |
| Goal | 1 | 33/50 | 37/50 | 80 |
| Goal | 2 | 0/50 | 0/50 | 0 |
| Goal | 3 | 47/50 | 46/50 | 10 |
| Goal | 4 | 0/50 | 0/50 | 0 |
| Goal | 5 | 0/50 | 0/50 | 1 |
| Goal | 6 | 0/50 | 0/50 | 0 |
| Goal | 7 | 50/50 | 49/50 | 10 |
| Goal | 8 | 44/50 | 42/50 | 80 |
| Goal | 9 | 7/50 | 1/50 | 11 |
| Long | 0 | 0/50 | 0/50 | 0 |
| Long | 1 | 16/50 | 23/50 | 49 |
| Long | 2 | 0/50 | 0/50 | 0 |
| Long | 3 | 0/50 | 0/50 | 0 |
| Long | 4 | 0/50 | 0/50 | 0 |
| Long | 5 | 26/50 | 24/50 | 59 |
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
| **Search-then-distill** | **161** | **+4.5 pp** (37 rescued / 19 broken, p = 0.022) |

## Spatial task 1, 100 untouched fresh test layouts (one try each, same per-scene noise)

Plain 27/100, updated 30/100; rescued 21, broken 18, sign test p = 0.7493.