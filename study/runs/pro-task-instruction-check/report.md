# Instruction check on LIBERO-PRO Task suites

Same starting states, seeds and noise as the base arm of `runs/pro-task-noise`; only the instruction differs.

| Suite | Task-BDDL instruction (new task) | Filename-derived instruction (original task) |
|---|---:|---:|
| libero_10_task | 4/6 | 2/6 |
| libero_goal_task | 4/6 | 2/6 |
| libero_object_task | 2/4 | 0/4 |
| libero_spatial_task | 11/14 | 0/14 |
| overall | 21/30 | 4/30 |

Starting observations identical in 28/30 pairs.

Example instruction pairs (BDDL -> original):
- libero_10_task: "put both the cream cheese and the tomato sauce in the basket" -> "put both the alphabet soup and the tomato sauce in the basket"
- libero_goal_task: "put the plate on the top of the drawer" -> "put the bowl on top of the cabinet"
- libero_object_task: "pick the cream cheese and place it in the basket" -> "pick up the alphabet soup and place it in the basket"
- libero_spatial_task: "pick the akita black bowl next to the cookie box and place it on the plate" -> "pick up the black bowl next to the ramekin and place it on the plate"