# v2 outcome memory on LIBERO-PRO Position (replicated identity, confirmation, early stop, posterior gate)

Run `steer-v2-smoke`, paired with `pro-position-noise` (same held-out starting states 30-39 and seeds). Only episodes present in both runs are compared.

| Suite | base | v1 dycors-memory | v1 random-memory | v1 residual | **v2 dycors2-memory** | published pi0.5 |
|---|---:|---:|---:|---:|---:|---:|
| libero_spatial_swap | 1/2 | 1/2 | 1/2 | 1/2 | **1/2** | 20% |
| overall | 1/2 | 1/2 | 1/2 | 1/2 | **1/2** | 20% |

## Paired change versus base

| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |
|---|---:|---|---:|---:|
| v2 dycors2-memory | +0.0 | +0.0 to +0.0 | 0 | 0 |
| v1 dycors-memory | +0.0 | +0.0 to +0.0 | 0 | 0 |
| v1 random-memory | +0.0 | +0.0 to +0.0 | 0 | 0 |

## Checks and cost

- Determinism: 2/2 v2 test episodes that kept x = 0 reproduced the reference base outcome and step count.
- Deployment gate: {"base_kept": 2}.
- Adaptation episodes spent per suite (v1 spent 200 per suite and arm): {"libero_spatial_swap": 12}.

Registered before any v2 outcome; base outcomes reused from the reference run (see protocol.json).