# Steering frozen pi0.5 on LIBERO-PRO (noise lever)

Run: `steer-smoke2`. Adaptation budget 2 episodes per task on starting states 0-1; held-out test on states 30-30, identical seeds for every arm.

## Held-out success (first attempt, frozen memory)

| Suite | base | dycors-memory | random-memory | residual | published pi0.5 |
|---|---:|---:|---:|---:|---:|
| libero_object_swap | 1/2 (50.0%) | 1/2 (50.0%) | 1/2 (50.0%) | 1/2 (50.0%) | 17% |
| overall | 1/2 (50.0%) | 1/2 (50.0%) | 1/2 (50.0%) | 1/2 (50.0%) | 17.0% |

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
| dycors | libero_object_swap | 2/4 | 2/2 |
| random | libero_object_swap | 1/4 | 1/2 |

## Deployment gate (test)

- dycors-memory: {"memory": 2}
- random-memory: {"memory": 2}

## Per task

| Suite | Task | Instruction | base (test) | dycors-memory (test) | random-memory (test) | residual (test) | dycors (adapt) | random (adapt) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| object_swap | 0 | pick up the alphabet soup and place it in the basket | 0/1 | 0/1 | 0/1 | 0/1 | 1/2 | 0/2 |
| object_swap | 1 | pick up the cream cheese and place it in the basket | 1/1 | 1/1 | 1/1 | 1/1 | 1/2 | 1/2 |

## Figures

![heldout-success.png](heldout-success.png)
![adaptation-curve.png](adaptation-curve.png)

One evaluation seed; held-out starting states only. Memory never sees test outcomes.