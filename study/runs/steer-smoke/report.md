# Steering frozen pi0.5 on LIBERO-PRO (noise lever)

Run: `steer-smoke`. Adaptation budget 3 episodes per task on starting states 0-2; held-out test on states 30-30, identical seeds for every arm.

## Held-out success (first attempt, frozen memory)

| Suite | base | dycors-memory | random-memory | residual | published pi0.5 |
|---|---:|---:|---:|---:|---:|
| libero_spatial_swap | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 20% |
| overall | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 2/3 (66.7%) | 20.0% |

Published pi0.5 numbers are the LIBERO-PRO README's (all initial states, its own evaluation stack); our base arm is the same checkpoint family run here, on the held-out subset.

## Paired change versus base (same starting states and seeds)

| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |
|---|---:|---|---:|---:|
| dycors-memory | +0.0 | +0.0 to +0.0 | 0 | 0 |
| random-memory | +0.0 | +0.0 to +0.0 | 0 | 0 |
| residual | +0.0 | +0.0 to +0.0 | 0 | 0 |

## Adaptation phase (episodes on adaptation states)

| Arm | Suite | Successes | Tasks with >=1 success |
|---|---|---:|---:|
| dycors | libero_spatial_swap | 7/9 | 3/3 |
| random | libero_spatial_swap | 7/9 | 3/3 |

## Deployment gate (test)

- dycors-memory: {"base_kept": 2, "memory": 1}
- random-memory: {"base_kept": 2, "memory": 1}

One evaluation seed; held-out starting states only. Memory never sees test outcomes.