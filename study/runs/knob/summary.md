# Knob benchmark summary

Valuable success data per unit of compute. Distinct = end-effector path at least 2 cm RMS from every earlier success of the trial (1 and 4 cm shown too); ejections never count. Hours = the trial's own round times on its PC.

| Scene | Arm | Evals | Hours | Successes | Distinct (1 / 2 / 4 cm) | Distinct per 1,000 | Distinct per hour | First success | Best score at 100 / 250 / 500 / 1000 | Restarts |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|
| libero_10_swap:6:1122 | dycors-8 milestone-novelty, restarts >= 450 | 1000 | 4.09 | 0 | 0 / 0 / 0 | 0.0 | 0.0 | - | 0.445 / 0.445 / 0.468 / 0.468 | 2 |
| libero_10_swap:6:1122 | dycors-8 novelty, restarts >= 450 (running) | 773 | 3.13 | 0 | 0 / 0 / 0 | 0.0 | 0.0 | - | 0.514 / 0.698 / 0.699 / - | 1 |
| libero_10_swap:6:1122 | resample s=1.3 | 1000 | 3.47 | 0 | 0 / 0 / 0 | 0.0 | 0.0 | - | 0.519 / 0.677 / 0.708 / 0.708 | 0 |
| libero_spatial_swap:7:1116 | async resample | 1034 | 1.75 | 120 | 72 / 25 / 7 | 24.2 | 14.3 | 17 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1116 | branch p_fresh=0.25 | 2798 | 1.72 | 227 | 88 / 23 / 8 | 8.2 | 13.4 | 10 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1116 | dycors-16 | 1000 | 1.9 | 294 | 73 / 29 / 13 | 29.0 | 15.2 | 6 | 1.0 / 1.0 / 1.0 / 1.0 | 7 |
| libero_spatial_swap:7:1116 | dycors-32 | 1000 | 1.91 | 268 | 67 / 23 / 9 | 23.0 | 12.0 | 2 | 1.0 / 1.0 / 1.0 / 1.0 | 3 |
| libero_spatial_swap:7:1116 | dycors-8 | 1000 | 2.03 | 295 | 112 / 35 / 16 | 35.0 | 17.2 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 15 |
| libero_spatial_swap:7:1116 | dycors-8 + temperature | 1000 | 1.93 | 328 | 98 / 38 / 15 | 38.0 | 19.7 | 4 | 1.0 / 1.0 / 1.0 / 1.0 | 13 |
| libero_spatial_swap:7:1116 | dycors-8 + temperature novelty | 1000 | 1.88 | 238 | 91 / 29 / 11 | 29.0 | 15.4 | 4 | 1.0 / 1.0 / 1.0 / 1.0 | 12 |
| libero_spatial_swap:7:1116 | dycors-8 novelty | 1000 | 2.0 | 249 | 109 / 55 / 19 | 55.0 | 27.6 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 13 |
| libero_spatial_swap:7:1116 | dycors-8x2 phases | 1000 | 1.92 | 283 | 92 / 30 / 12 | 30.0 | 15.6 | 10 | 1.0 / 1.0 / 1.0 / 1.0 | 7 |
| libero_spatial_swap:7:1116 | resample | 1000 | 1.79 | 152 | 77 / 26 / 10 | 26.0 | 14.6 | 19 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1116 | resample s=0.7 | 1000 | 1.79 | 256 | 65 / 15 / 6 | 15.0 | 8.4 | 1 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1116 | resample s=1.3 | 1000 | 1.79 | 106 | 93 / 39 / 13 | 39.0 | 21.8 | 22 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1116 | resample s=1.6 | 1000 | 1.78 | 100 | 98 / 53 / 16 | 53.0 | 29.7 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1123 | dycors-16 | 1000 | 1.63 | 227 | 101 / 57 / 22 | 57.0 | 35.0 | 13 | 1.0 / 1.0 / 1.0 / 1.0 | 7 |
| libero_spatial_swap:7:1123 | dycors-32 | 1000 | 1.62 | 107 | 73 / 47 / 20 | 47.0 | 29.0 | 9 | 1.0 / 1.0 / 1.0 / 1.0 | 3 |
| libero_spatial_swap:7:1123 | dycors-8 | 1000 | 1.61 | 178 | 118 / 53 / 23 | 53.0 | 32.9 | 14 | 1.0 / 1.0 / 1.0 / 1.0 | 14 |
| libero_spatial_swap:7:1123 | dycors-8 + temperature | 1000 | 1.68 | 187 | 123 / 63 / 22 | 63.0 | 37.4 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 13 |
| libero_spatial_swap:7:1123 | dycors-8 novelty | 1000 | 1.6 | 152 | 94 / 55 / 23 | 55.0 | 34.4 | 14 | 1.0 / 1.0 / 1.0 / 1.0 | 14 |
| libero_spatial_swap:7:1123 | dycors-8x2 phases | 1000 | 1.62 | 135 | 93 / 49 / 18 | 49.0 | 30.3 | 6 | 1.0 / 1.0 / 1.0 / 1.0 | 7 |
| libero_spatial_swap:7:1123 | resample | 1000 | 1.6 | 97 | 88 / 38 / 16 | 38.0 | 23.7 | 5 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1123 | resample s=0.7 | 1000 | 1.61 | 68 | 57 / 33 / 16 | 33.0 | 20.6 | 40 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1123 | resample s=1.3 | 1000 | 1.6 | 103 | 94 / 52 / 18 | 52.0 | 32.5 | 16 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1123 | resample s=1.6 | 1000 | 1.59 | 69 | 69 / 46 / 17 | 46.0 | 28.9 | 7 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1139 | dycors-16 | 1000 | 1.54 | 437 | 130 / 38 / 13 | 38.0 | 24.6 | 4 | 1.0 / 1.0 / 1.0 / 1.0 | 7 |
| libero_spatial_swap:7:1139 | dycors-32 | 1000 | 1.62 | 372 | 124 / 32 / 9 | 32.0 | 19.7 | 2 | 1.0 / 1.0 / 1.0 / 1.0 | 3 |
| libero_spatial_swap:7:1139 | dycors-8 | 1000 | 1.56 | 407 | 130 / 36 / 12 | 36.0 | 23.1 | 2 | 1.0 / 1.0 / 1.0 / 1.0 | 15 |
| libero_spatial_swap:7:1139 | dycors-8 + temperature | 1000 | 1.62 | 465 | 154 / 45 / 12 | 45.0 | 27.8 | 2 | 1.0 / 1.0 / 1.0 / 1.0 | 13 |
| libero_spatial_swap:7:1139 | dycors-8 novelty | 1000 | 1.6 | 352 | 148 / 44 / 12 | 44.0 | 27.5 | 2 | 1.0 / 1.0 / 1.0 / 1.0 | 14 |
| libero_spatial_swap:7:1139 | dycors-8x2 phases | 1000 | 1.57 | 412 | 125 / 37 / 13 | 37.0 | 23.6 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 7 |
| libero_spatial_swap:7:1139 | resample | 1000 | 1.6 | 280 | 143 / 42 / 14 | 42.0 | 26.3 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1139 | resample s=0.7 | 1000 | 1.6 | 229 | 87 / 25 / 7 | 25.0 | 15.6 | 9 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1139 | resample s=1.3 | 1000 | 1.6 | 308 | 241 / 69 / 18 | 69.0 | 43.0 | 5 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
| libero_spatial_swap:7:1139 | resample s=1.6 | 1000 | 1.6 | 306 | 289 / 92 / 20 | 92.0 | 57.6 | 3 | 1.0 / 1.0 / 1.0 / 1.0 | 0 |
