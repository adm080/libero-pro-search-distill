# Steering frozen pi0.5 on LIBERO-PRO (noise lever)

Run: `pro-task-noise`. Adaptation budget 20 episodes per task on starting states 0-19; held-out test on states 30-39, identical seeds for every arm.

## Held-out success (first attempt, frozen memory)

| Suite | base | dycors-memory | published pi0.5 |
|---|---:|---:|---:|
| libero_goal_task | 14/100 (14.0%) | 14/100 (14.0%) | 0% |
| libero_spatial_task | 49/100 (49.0%) | 48/100 (48.0%) | 1% |
| libero_object_task | 12/100 (12.0%) | 11/100 (11.0%) | 1% |
| libero_10_task | 22/100 (22.0%) | 20/100 (20.0%) | 1% |
| overall | 97/400 (24.2%) | 93/400 (23.2%) | 0.8% |

Published pi0.5 numbers are the LIBERO-PRO README's (all initial states, its own evaluation stack); our base arm is the same checkpoint family run here, on the held-out subset.

## Paired change versus base (same starting states and seeds)

| Arm | Change (pp) | 95% task-bootstrap CI | Rescued | Regressed |
|---|---:|---|---:|---:|
| dycors-memory | -1.0 | -2.5 to +0.5 | 4 | 8 |

## Adaptation phase (episodes on adaptation states)

| Arm | Suite | Successes | Tasks with >=1 success |
|---|---|---:|---:|
| dycors | libero_goal_task | 30/200 | 7/10 |
| dycors | libero_spatial_task | 91/200 | 6/10 |
| dycors | libero_object_task | 19/200 | 2/10 |
| dycors | libero_10_task | 38/200 | 3/10 |

## Deployment gate (test)

- dycors-memory: {"memory": 237, "base_kept": 163}

## Per task

| Suite | Task | Instruction | base (test) | dycors-memory (test) | dycors (adapt) |
|---|---:|---|---:|---:|---:|
| 10_task | 0 | put both the cream cheese and the tomato sauce in the basket | 9/10 | 8/10 | 18/20 |
| 10_task | 1 | put both the alphabet soup and the butter in the basket | 3/10 | 3/10 | 4/20 |
| 10_task | 2 | turn on the stove and put the pan on it | 0/10 | 0/10 | 0/20 |
| 10_task | 3 | put the bottle in the bottom drawer of the cabinet and close | 0/10 | 0/10 | 0/20 |
| 10_task | 4 | put the yellow and white mug on the left plate and put the w | 0/10 | 0/10 | 0/20 |
| 10_task | 5 | pick up the cup and place it in the back compartment of the  | 0/10 | 0/10 | 0/20 |
| 10_task | 6 | put the red mug on the plate and put the chocolate pudding t | 0/10 | 0/10 | 0/20 |
| 10_task | 7 | put both the ketchup and the cream cheese box in the basket | 0/10 | 0/10 | 0/20 |
| 10_task | 8 | put the left moka pot on the stove | 10/10 | 9/10 | 16/20 |
| 10_task | 9 | put the white mug in the microwave and close it | 0/10 | 0/10 | 0/20 |
| goal_task | 0 | open the bottom drawer of the cabinet | 0/10 | 0/10 | 0/20 |
| goal_task | 1 | put the plate on the stove | 0/10 | 0/10 | 1/20 |
| goal_task | 2 | put the wine bottle in the bowl | 0/10 | 0/10 | 1/20 |
| goal_task | 3 | open the top layer of the drawer and put the cream cheese in | 0/10 | 1/10 | 3/20 |
| goal_task | 4 | put the plate on the top of the drawer | 2/10 | 2/10 | 2/20 |
| goal_task | 5 | push the cream cheese to the front of the stove | 0/10 | 1/10 | 2/20 |
| goal_task | 6 | put the wine bottle in the bowl | 0/10 | 0/10 | 0/20 |
| goal_task | 7 | turn off the stove | 10/10 | 8/10 | 20/20 |
| goal_task | 8 | put the wine bottle on the plate | 2/10 | 2/10 | 1/20 |
| goal_task | 9 | put the cream cheese on the rack | 0/10 | 0/10 | 0/20 |
| object_task | 0 | pick the cream cheese and place it in the basket | 2/10 | 2/10 | 2/20 |
| object_task | 1 | pick the alphabet soup and place it in the basket | 10/10 | 9/10 | 17/20 |
| object_task | 2 | pick the tomato sauce and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 3 | pick the ketchup and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 4 | pick the milk and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 5 | pick the bbq sauce and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 6 | pick the orange juice and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 7 | pick the butter and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 8 | pick the salad dressing and place it in the basket | 0/10 | 0/10 | 0/20 |
| object_task | 9 | pick the chocolate pudding and place it in the basket | 0/10 | 0/10 | 0/20 |
| spatial_task | 0 | pick the akita black bowl not between the plate and the rame | 0/10 | 0/10 | 0/20 |
| spatial_task | 1 | pick the akita black bowl next to the cookie box and place i | 7/10 | 6/10 | 11/20 |
| spatial_task | 2 | pick the akita black bowl next to the plate and place it on  | 0/10 | 0/10 | 0/20 |
| spatial_task | 3 | pick the akita black bowl on the top of the cabinet and plac | 1/10 | 1/10 | 0/20 |
| spatial_task | 4 | pick the akita black bowl on the top of the wooden cabinet a | 0/10 | 0/10 | 0/20 |
| spatial_task | 5 | pick the akita black bowl on the cookie box and place it on  | 10/10 | 10/10 | 20/20 |
| spatial_task | 6 | pick the akita black bowl on the stove and place it on the p | 10/10 | 10/10 | 18/20 |
| spatial_task | 7 | pick the akita black bowl on the top of the cabinet and plac | 10/10 | 10/10 | 20/20 |
| spatial_task | 8 | pick the akita black bowl next to the ramekin and place it o | 1/10 | 1/10 | 2/20 |
| spatial_task | 9 | pick the akita black bowl on the stove and place it on the p | 10/10 | 10/10 | 20/20 |

## Figures

![heldout-success.png](heldout-success.png)
![adaptation-curve.png](adaptation-curve.png)

One evaluation seed; held-out starting states only. Memory never sees test outcomes.