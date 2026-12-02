# Dev check: r2-recipe-ema against r2 (304 paired layouts)

| Suite | r2 | r2-recipe-ema | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 66/80 | 63/80 | 1 | 4 | 0.375 |
| Object | 61/112 | 67/112 | 17 | 11 | 0.345 |
| Goal | 56/80 | 55/80 | 10 | 11 | 1 |
| Long | 16/32 | 24/32 | 9 | 1 | 0.0215 |
| **All** | 199/304 | 209/304 | 37 | 27 | 0.26 |

# Dev check: r2-recipe against r2 (304 paired layouts)

| Suite | r2 | r2-recipe | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 66/80 | 67/80 | 4 | 3 | 1 |
| Object | 61/112 | 69/112 | 18 | 10 | 0.185 |
| Goal | 56/80 | 54/80 | 10 | 12 | 0.832 |
| Long | 16/32 | 18/32 | 6 | 4 | 0.754 |
| **All** | 199/304 | 208/304 | 38 | 29 | 0.328 |

# Dev check: r2 against plain (304 paired layouts)

| Suite | plain | r2 | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 66/80 | 66/80 | 5 | 5 | 1 |
| Object | 31/112 | 61/112 | 34 | 4 | 6.04e-07 |
| Goal | 56/80 | 56/80 | 8 | 8 | 1 |
| Long | 14/32 | 16/32 | 7 | 5 | 0.774 |
| **All** | 167/304 | 199/304 | 54 | 22 | 0.000313 |

Dev totals: {"plain": 167, "r2": 199, "r2-recipe": 208, "r2-recipe-ema": 209}

Round 2 and plain ran on this PC, the recipe weights on PC2 (same code and layouts; the two CPUs differ at the 1e-11 level, which can flip a chaotic episode).