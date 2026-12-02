# Dev check: sorted-curated-ema against r2-recipe-ema (304 paired layouts)

| Suite | r2-recipe-ema | sorted-curated-ema | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 63/80 | 67/80 | 6 | 2 | 0.289 |
| Object | 67/112 | 67/112 | 9 | 9 | 1 |
| Goal | 55/80 | 58/80 | 10 | 7 | 0.629 |
| Long | 24/32 | 19/32 | 2 | 7 | 0.18 |
| **All** | 209/304 | 211/304 | 27 | 25 | 0.89 |

# Dev check: sorted-clean-first-ema against r2-recipe-ema (304 paired layouts)

| Suite | r2-recipe-ema | sorted-clean-first-ema | Rescued | Broken | Sign test p |
|---|---:|---:|---:|---:|---:|
| Spatial | 63/80 | 68/80 | 7 | 2 | 0.18 |
| Object | 67/112 | 66/112 | 8 | 9 | 1 |
| Goal | 55/80 | 58/80 | 12 | 9 | 0.664 |
| Long | 24/32 | 21/32 | 1 | 4 | 0.375 |
| **All** | 209/304 | 213/304 | 28 | 24 | 0.678 |

Dev totals: {"r2": 199, "r2-recipe-ema": 209, "sorted-curated-ema": 211, "sorted-clean-first-ema": 213} (unsorted recipe-fix reference: 209, all on PC2 except r2)