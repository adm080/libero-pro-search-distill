# v2 outcome memory on LIBERO-PRO Position (replicated identity, confirmation, early stop, posterior gate)

Run `pro-position-noise-v2`, paired with `pro-position-noise` (same held-out starting states 30-39 and seeds). Only episodes present in both runs are compared.

| Suite | base | v1 dycors-memory | v1 random-memory | v1 residual | **v2 dycors2-memory** | published pi0.5 |
|---|---:|---:|---:|---:|---:|---:|
| libero_spatial_swap | 42/100 | 47/100 | 42/100 | 44/100 | **44/100** | 20% |
| libero_object_swap | 16/100 | 20/100 | 13/100 | 17/100 | **15/100** | 17% |
| libero_goal_swap | 22/100 | 25/100 | 25/100 | 25/100 | **25/100** | 38% |
| libero_10_swap | 8/100 | 5/100 | 5/100 | 5/100 | **9/100** | 8% |
| overall | 88/400 | 97/400 | 85/400 | 91/400 | **93/400** | 21% |

## Paired change versus base

| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |
|---|---:|---|---:|---:|
| v2 dycors2-memory | +1.2 | -0.2 to +3.2 | 9 | 4 |
| v1 dycors-memory | +2.2 | -0.2 to +5.0 | 15 | 6 |
| v1 random-memory | -0.8 | -3.0 to +1.5 | 10 | 13 |

## Checks and cost

- Determinism: 350/350 v2 test episodes that kept x = 0 reproduced the reference base outcome and step count.
- Deployment gate: {"base_kept": 350, "memory": 50}.
- Adaptation episodes spent per suite (v1 spent 200 per suite and arm): {"libero_spatial_swap": 160, "libero_object_swap": 140, "libero_goal_swap": 130, "libero_10_swap": 120}.

Registered before any v2 outcome; base outcomes reused from the reference run (see protocol.json).