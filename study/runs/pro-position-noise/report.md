# Steering frozen pi0.5 on LIBERO-PRO (noise lever)

Run: `pro-position-noise`. Adaptation budget 20 episodes per task on starting states 0-19; held-out test on states 30-39, identical seeds for every arm.

## Held-out success (first attempt, frozen memory)

| Suite | base | dycors-memory | random-memory | residual | published pi0.5 |
|---|---:|---:|---:|---:|---:|
| libero_spatial_swap | 42/100 (42.0%) | 47/100 (47.0%) | 42/100 (42.0%) | 44/100 (44.0%) | 20% |
| libero_object_swap | 16/100 (16.0%) | 20/100 (20.0%) | 13/100 (13.0%) | 17/100 (17.0%) | 17% |
| libero_goal_swap | 22/100 (22.0%) | 25/100 (25.0%) | 25/100 (25.0%) | 25/100 (25.0%) | 38% |
| libero_10_swap | 8/100 (8.0%) | 5/100 (5.0%) | 5/100 (5.0%) | 5/100 (5.0%) | 8% |
| overall | 88/400 (22.0%) | 97/400 (24.2%) | 85/400 (21.2%) | 91/400 (22.8%) | 20.8% |

Published pi0.5 numbers are the LIBERO-PRO README's (all initial states, its own evaluation stack); our base arm is the same checkpoint family run here, on the held-out subset.

## Paired change versus base (same starting states and seeds)

| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |
|---|---:|---|---:|---:|
| dycors-memory | +2.2 | -0.2 to +5.0 | 15 | 6 |
| random-memory | -0.8 | -3.0 to +1.5 | 10 | 13 |
| residual | +0.8 | -1.8 to +3.5 | 14 | 11 |

## Adaptation phase (episodes on adaptation states)

| Arm | Suite | Successes | Tasks with >=1 success |
|---|---|---:|---:|
| dycors | libero_spatial_swap | 91/200 | 6/10 |
| dycors | libero_object_swap | 35/200 | 4/10 |
| dycors | libero_goal_swap | 50/200 | 3/10 |
| dycors | libero_10_swap | 13/200 | 2/10 |
| random | libero_spatial_swap | 91/200 | 6/10 |
| random | libero_object_swap | 36/200 | 4/10 |
| random | libero_goal_swap | 48/200 | 4/10 |
| random | libero_10_swap | 12/200 | 2/10 |

## Deployment gate (test)

- dycors-memory: {"base_kept": 174, "memory": 226}
- random-memory: {"base_kept": 197, "memory": 203}

## Per task

| Suite | Task | Instruction | base (test) | dycors-memory (test) | random-memory (test) | residual (test) | dycors (adapt) | random (adapt) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 10_swap | 0 | put both the alphabet soup and the tomato sauce in the baske | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 1 | put both the cream cheese box and the butter in the basket | 4/10 | 2/10 | 2/10 | 2/10 | 4/20 | 4/20 |
| 10_swap | 2 | turn on the stove and put the moka pot on it | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 3 | put the black bowl in the bottom drawer of the cabinet and c | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 4 | put the white mug on the left plate and put the yellow and w | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 5 | pick up the book and place it in the back compartment of the | 4/10 | 3/10 | 3/10 | 3/10 | 9/20 | 8/20 |
| 10_swap | 6 | put the white mug on the plate and put the chocolate pudding | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 7 | put both the alphabet soup and the cream cheese box in the b | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 8 | put both moka pots on the stove | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| 10_swap | 9 | put the yellow and white mug in the microwave and close it | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| goal_swap | 0 | open the middle drawer of the cabinet | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| goal_swap | 1 | put the bowl on the stove | 3/10 | 6/10 | 6/10 | 6/10 | 10/20 | 8/20 |
| goal_swap | 2 | put the wine bottle on top of the cabinet | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| goal_swap | 3 | open the top drawer and put the bowl inside | 8/10 | 8/10 | 8/10 | 7/10 | 20/20 | 19/20 |
| goal_swap | 4 | put the bowl on top of the cabinet | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| goal_swap | 5 | push the plate to the front of the stove | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| goal_swap | 6 | put the cream cheese in the bowl | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| goal_swap | 7 | turn on the stove | 10/10 | 10/10 | 10/10 | 10/10 | 20/20 | 20/20 |
| goal_swap | 8 | put the bowl on the plate | 1/10 | 1/10 | 1/10 | 2/10 | 0/20 | 1/20 |
| goal_swap | 9 | put the wine bottle on the rack | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| object_swap | 0 | pick up the alphabet soup and place it in the basket | 5/10 | 5/10 | 3/10 | 7/10 | 10/20 | 8/20 |
| object_swap | 1 | pick up the cream cheese and place it in the basket | 9/10 | 10/10 | 7/10 | 7/10 | 17/20 | 19/20 |
| object_swap | 2 | pick up the salad dressing and place it in the basket | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| object_swap | 3 | pick up the bbq sauce and place it in the basket | 2/10 | 3/10 | 3/10 | 3/10 | 3/20 | 4/20 |
| object_swap | 4 | pick up the ketchup and place it in the basket | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| object_swap | 5 | pick up the tomato sauce and place it in the basket | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| object_swap | 6 | pick up the butter and place it in the basket | 0/10 | 2/10 | 0/10 | 0/10 | 5/20 | 5/20 |
| object_swap | 7 | pick up the milk and place it in the basket | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| object_swap | 8 | pick up the chocolate pudding and place it in the basket | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| object_swap | 9 | pick up the orange juice and place it in the basket | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| spatial_swap | 0 | pick up the black bowl between the plate and the ramekin and | 10/10 | 10/10 | 10/10 | 10/10 | 19/20 | 20/20 |
| spatial_swap | 1 | pick up the black bowl next to the ramekin and place it on t | 1/10 | 3/10 | 1/10 | 1/10 | 5/20 | 3/20 |
| spatial_swap | 2 | pick up the black bowl from table center and place it on the | 10/10 | 10/10 | 10/10 | 10/10 | 19/20 | 20/20 |
| spatial_swap | 3 | pick up the black bowl on the cookie box and place it on the | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| spatial_swap | 4 | pick up the black bowl in the top drawer of the wooden cabin | 5/10 | 5/10 | 5/10 | 5/10 | 12/20 | 9/20 |
| spatial_swap | 5 | pick up the black bowl on the ramekin and place it on the pl | 6/10 | 9/10 | 6/10 | 8/10 | 16/20 | 19/20 |
| spatial_swap | 6 | pick up the black bowl next to the cookie box and place it o | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| spatial_swap | 7 | pick up the black bowl on the stove and place it on the plat | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |
| spatial_swap | 8 | pick up the black bowl next to the plate and place it on the | 10/10 | 10/10 | 10/10 | 10/10 | 20/20 | 20/20 |
| spatial_swap | 9 | pick up the black bowl on the wooden cabinet and place it on | 0/10 | 0/10 | 0/10 | 0/10 | 0/20 | 0/20 |

## Figures

![heldout-success.png](heldout-success.png)
![adaptation-curve.png](adaptation-curve.png)

One evaluation seed; held-out starting states only. Memory never sees test outcomes.