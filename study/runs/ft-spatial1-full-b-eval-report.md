# Experiment 1b: weight-updated pi0.5 on pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate

Weights `runs\ft-spatial1-full-b\expert.safetensors` (full training of the action expert, trained on 188 DYCORS-found successful episodes from scenes [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]). Published protocol, same seeds as the plain-pi0.5 official run; no steering at test time.

| Scenes | Plain pi0.5 | Updated pi0.5 | Rescued | Broken |
|---|---:|---:|---:|---:|
| Scenes trained on | 4/24 | 13/24 | 9 | 0 |
| Search scenes held out from training (27-29) | 0/3 | 0/3 | 0 | 0 |
| Search scenes with no success found (not trained on) | 0/3 | 1/3 | 1 | 0 |
| **Never-seen official scenes 30-49** | 5/20 | 11/20 | 7 | 1 |
| All 50 official scenes | 9/50 | 25/50 | 17 | 1 |

## Forgetting checks

| Check | Plain pi0.5 | Updated pi0.5 |
|---|---:|---:|
| Position task 0 (pick_up_the_black_bowl_between_the_plate_and_the_r), scenes 0-9 | 10/10 | 10/10 |
| Position task 2 (pick_up_the_black_bowl_from_table_center_and_place), scenes 0-9 | 10/10 | 10/10 |
| Original unperturbed task (libero_spatial 1), scenes 0-9 | 10/10 (100%) | 10/10 (100%) |