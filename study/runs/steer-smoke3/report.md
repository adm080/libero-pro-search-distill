# Steering frozen pi0.5 on LIBERO-PRO (noise lever)

Run: `steer-smoke3`. Adaptation budget 2 episodes per task on starting states 0-1; held-out test on states 30-30, identical seeds for every arm.

## Held-out success (first attempt, frozen memory)

| Suite | base | dycors-memory | published pi0.5 |
|---|---:|---:|---:|
| libero_goal_task | 0/2 (0.0%) | 0/2 (0.0%) | 0% |
| overall | 0/2 (0.0%) | 0/2 (0.0%) | 0.0% |

Published pi0.5 numbers are the LIBERO-PRO README's (all initial states, its own evaluation stack); our base arm is the same checkpoint family run here, on the held-out subset.

## Paired change versus base (same starting states and seeds)

| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |
|---|---:|---|---:|---:|
| dycors-memory | +0.0 | +0.0 to +0.0 | 0 | 0 |

## Adaptation phase (episodes on adaptation states)

| Arm | Suite | Successes | Tasks with >=1 success |
|---|---|---:|---:|
| dycors | libero_goal_task | 0/4 | 0/2 |

## Deployment gate (test)

- dycors-memory: {"base_kept": 2}

One evaluation seed; held-out starting states only. Memory never sees test outcomes.