# Search-then-distill on LIBERO-PRO Position (ft-pro-position-r2-recipe-ema)

Full action-expert training (430,098,464 parameters) on 1391 successful episodes that per-scene DYCORS found on fresh layouts drawn by each task's own placement sampler; no official scene was searched or trained on. Test: the published protocol on all 40 tasks x 50 official scenes, the same seeds as the plain run; no steering at test time.

| Suite | Plain pi0.5 | Updated pi0.5 | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 249/500 | 273/500 | 45 | 21 | 0.0043 |
| Object | 103/500 | 202/500 | 111 | 12 | 0.0000 |
| Goal | 181/500 | 175/500 | 22 | 28 | 0.4799 |
| Long | 42/500 | 61/500 | 28 | 9 | 0.0026 |
| **All 40 tasks** | 575/2000 (28.8%) | **711/2000 (35.5%)** | 206 | 70 | 1e-16 |

## Against published models (Position, success %)

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| OpenVLA, pi0 | 0 | 0 | 0 | 0 | 0.0 |
| SimVLA | 29 | 1 | 0 | 3 | 8.3 |
| PatchWAM | — | — | — | — | 8.8 |
| pi0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (retrained pi0.5) | 40 | 26 | 57 | 21 | 36.0 |
| pi0.5 official weights, our stack | 49.8 | 20.6 | 36.2 | 8.4 | 28.8 |
| **pi0.5 + search-then-distill (ours)** | 54.6 | 40.4 | 35.0 | 12.2 | **35.5** |

Published models are evaluated zero-shot; ours learned from simulator reward on fresh layouts of the same tasks (no official scene), so it belongs with reward-trained VLAs.

## Per task

| Suite | Task | Plain | Updated | Training successes found |
|---|---:|---:|---:|---:|
| Spatial | 0 | 47/50 | 50/50 | 20 |
| Spatial | 1 | 9/50 | 13/50 | 123 |
| Spatial | 2 | 50/50 | 50/50 | 20 |
| Spatial | 3 | 0/50 | 0/50 | 0 |
| Spatial | 4 | 29/50 | 34/50 | 0 |
| Spatial | 5 | 49/50 | 50/50 | 20 |
| Spatial | 6 | 0/50 | 0/50 | 0 |
| Spatial | 7 | 16/50 | 29/50 | 0 |
| Spatial | 8 | 49/50 | 47/50 | 20 |
| Spatial | 9 | 0/50 | 0/50 | 0 |
| Object | 0 | 20/50 | 42/50 | 164 |
| Object | 1 | 50/50 | 50/50 | 20 |
| Object | 2 | 0/50 | 0/50 | 0 |
| Object | 3 | 15/50 | 38/50 | 115 |
| Object | 4 | 0/50 | 0/50 | 3 |
| Object | 5 | 8/50 | 43/50 | 134 |
| Object | 6 | 9/50 | 22/50 | 79 |
| Object | 7 | 0/50 | 0/50 | 0 |
| Object | 8 | 0/50 | 0/50 | 0 |
| Object | 9 | 1/50 | 7/50 | 17 |
| Goal | 0 | 0/50 | 0/50 | 0 |
| Goal | 1 | 33/50 | 27/50 | 200 |
| Goal | 2 | 0/50 | 0/50 | 0 |
| Goal | 3 | 47/50 | 45/50 | 20 |
| Goal | 4 | 0/50 | 0/50 | 0 |
| Goal | 5 | 0/50 | 0/50 | 1 |
| Goal | 6 | 0/50 | 0/50 | 0 |
| Goal | 7 | 50/50 | 50/50 | 20 |
| Goal | 8 | 44/50 | 46/50 | 90 |
| Goal | 9 | 7/50 | 7/50 | 32 |
| Long | 0 | 0/50 | 0/50 | 0 |
| Long | 1 | 16/50 | 33/50 | 141 |
| Long | 2 | 0/50 | 1/50 | 0 |
| Long | 3 | 0/50 | 0/50 | 0 |
| Long | 4 | 0/50 | 0/50 | 0 |
| Long | 5 | 26/50 | 27/50 | 158 |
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
| **Search-then-distill** | **186** | **+10.8 pp** (59 rescued / 16 broken, p = 6.1e-07) |