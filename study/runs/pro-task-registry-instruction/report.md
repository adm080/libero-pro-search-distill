# Instruction check on LIBERO-PRO Task suites

Same starting states, seeds and noise as the base arm of `runs/pro-task-noise`; only the instruction differs.

| Suite | Task-BDDL instruction (new task) | Filename-derived instruction (original task) |
|---|---:|---:|
| libero_10_task | 22/100 | 7/100 |
| libero_goal_task | 14/100 | 10/100 |
| libero_object_task | 12/100 | 0/100 |
| libero_spatial_task | 49/100 | 1/100 |
| overall | 97/400 | 18/400 |

Starting observations identical in 368/400 pairs.

Example instruction pairs (BDDL -> original):
- libero_10_task: "put both the cream cheese and the tomato sauce in the basket" -> "put both the alphabet soup and the tomato sauce in the basket"
- libero_goal_task: "open the bottom drawer of the cabinet" -> "open the middle drawer of the cabinet"
- libero_object_task: "pick the cream cheese and place it in the basket" -> "pick up the alphabet soup and place it in the basket"
- libero_spatial_task: "pick the akita black bowl not between the plate and the ramekin and place it on the plate" -> "pick up the black bowl between the plate and the ramekin and place it on the plate"