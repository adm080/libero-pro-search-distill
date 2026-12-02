# Search-then-distill on LIBERO-PRO Position (m7)

Full action-expert training (430,098,464 parameters) on 916 successful episodes that per-scene DYCORS found on fresh layouts drawn by each task's own placement sampler; no official scene was searched or trained on. Test: the published protocol on all 40 tasks x 50 official scenes, the same seeds as the plain run; no steering at test time.

| Suite | Plain pi0.5 | Updated pi0.5 | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 249/500 | 274/500 | 48 | 23 | 0.0041 |
| Object | 103/500 | 239/500 | 143 | 7 | 0.0000 |
| Goal | 181/500 | 173/500 | 21 | 29 | 0.3222 |
| Long | 42/500 | 55/500 | 26 | 13 | 0.0533 |
| **All 40 tasks** | 575/2000 (28.8%) | **741/2000 (37.0%)** | 238 | 72 | 6.8e-22 |

## Against published models (Position, success %)

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| OpenVLA, pi0 | 0 | 0 | 0 | 0 | 0.0 |
| SimVLA | 29 | 1 | 0 | 3 | 8.3 |
| PatchWAM | — | — | — | — | 8.8 |
| pi0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (retrained pi0.5) | 40 | 26 | 57 | 21 | 36.0 |
| pi0.5 official weights, our stack | 49.8 | 20.6 | 36.2 | 8.4 | 28.8 |
| **pi0.5 + search-then-distill (ours)** | 54.8 | 47.8 | 34.6 | 11.0 | **37.0** |

Published models are evaluated zero-shot; ours learned from simulator reward on fresh layouts of the same tasks (no official scene), so it belongs with reward-trained VLAs.

## Per task

| Suite | Task | Plain | Updated | Training successes found |
|---|---:|---:|---:|---:|
| Spatial | 0 | 47/50 | 50/50 | 10 |
| Spatial | 1 | 9/50 | 24/50 | 88 |
| Spatial | 2 | 50/50 | 50/50 | 10 |
| Spatial | 3 | 0/50 | 0/50 | 0 |
| Spatial | 4 | 29/50 | 34/50 | 0 |
| Spatial | 5 | 49/50 | 49/50 | 10 |
| Spatial | 6 | 0/50 | 0/50 | 0 |
| Spatial | 7 | 16/50 | 18/50 | 0 |
| Spatial | 8 | 49/50 | 49/50 | 10 |
| Spatial | 9 | 0/50 | 0/50 | 0 |
| Object | 0 | 20/50 | 45/50 | 120 |
| Object | 1 | 50/50 | 50/50 | 10 |
| Object | 2 | 0/50 | 0/50 | 0 |
| Object | 3 | 15/50 | 44/50 | 60 |
| Object | 4 | 0/50 | 0/50 | 0 |
| Object | 5 | 8/50 | 43/50 | 73 |
| Object | 6 | 9/50 | 45/50 | 120 |
| Object | 7 | 0/50 | 0/50 | 0 |
| Object | 8 | 0/50 | 0/50 | 0 |
| Object | 9 | 1/50 | 12/50 | 48 |
| Goal | 0 | 0/50 | 0/50 | 0 |
| Goal | 1 | 33/50 | 34/50 | 120 |
| Goal | 2 | 0/50 | 0/50 | 0 |
| Goal | 3 | 47/50 | 43/50 | 10 |
| Goal | 4 | 0/50 | 0/50 | 0 |
| Goal | 5 | 0/50 | 0/50 | 0 |
| Goal | 6 | 0/50 | 0/50 | 0 |
| Goal | 7 | 50/50 | 50/50 | 10 |
| Goal | 8 | 44/50 | 33/50 | 9 |
| Goal | 9 | 7/50 | 13/50 | 48 |
| Long | 0 | 0/50 | 0/50 | 0 |
| Long | 1 | 16/50 | 23/50 | 73 |
| Long | 2 | 0/50 | 3/50 | 4 |
| Long | 3 | 0/50 | 0/50 | 0 |
| Long | 4 | 0/50 | 0/50 | 0 |
| Long | 5 | 26/50 | 29/50 | 110 |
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
| **Search-then-distill** | **198** | **+13.8 pp** (75 rescued / 20 broken, p = 1.2e-08) |