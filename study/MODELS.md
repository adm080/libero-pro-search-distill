# Model registry (LIBERO-PRO Position, suite-level)

## Names: `v<round>.<flags>`

- **`v<round>`** = the newest search round whose successes are in the training data. `v0` is plain pi0.5.
- **No dot** = the default way to make that version: retrained from pi0.5 (v0) on every round so far, original recipe.
- **Flags after the dot** = how it differs from the default, written in this order:

| Flag | Meaning |
|---|---|
| `i` | incremental: started from the previous version's model and trained on this round's successes only |
| `w` | warm start with replay: started from the previous version's model, trained on all rounds (none yet) |
| `r` | new recipe: first 10 chunk steps weighted 1 and the rest 0.1, openpi augmentation, EMA 0.999 (EMA weights tested), square-root task balance |
| `b` | sorted data, balanced: lucky successes out, failed-grasp and bump moments down-weighted, recoveries kept |
| `c` | sorted data, clean-first: per layout only clean successes (or the least messy one) |
| `l` | (reserved) LoRA on the vision-language backbone |

- Repeats of the same configuration get `#2`, `#3` (e.g. `v3.ir#2`).
- The parent of an `i`/`w` model is listed in the table (the best previous version at the time).
- Folders use the name with the dot replaced by a dash (`v3-ir`), because a dot in a folder name reads as a file
  extension to some scripts. Models made before this scheme keep their old folders.

Official = the published protocol on all 40 tasks x 50 official scenes (2,000 episodes, same seeds for every model).
Dev = one plain try on 304 fresh layouts of the 19 tasks with training data (`dev_check.py`, never trained on).

| Name | Was | Parent | Training data | Recipe | Official | Dev | Folder |
|---|---|---|---|---|---:|---:|---|
| **v0** | m0 | - | - (PI's official LIBERO weights) | - | 575 (28.8%) | 167 | `checkpoints/pi05-libero-official`, test `runs/pro-position-official` |
| **v1** | m1 | v0 | R1: 500 successes | original | 635 (31.8%) | - | `runs/ft-pro-position-full` |
| **v2** | m2 | v0 | R1 + R2: 1,397 | original | 681 (34.0%) | 199 | `runs/ft-pro-position-r2` |
| **v2.r** | m3 | v0 | R1 + R2 (2 flagged out) | new | 711 (35.5%) | 209 | `runs/ft-pro-position-r2-recipe` (tested: `...-recipe-ema`) |
| **v2.rb** | m4 | v0 | R1 + R2, balanced weights | new | - | 211 | `runs/ft-sorted-curated` |
| **v2.i** | m5 | v1 | R2 only: 897 | original | 721 (36.0%) | 208 | `runs/ft-incremental-r1-r2` |
| **v2.rc** | m6 | v0 | R1 + R2, clean-first | new | 703 (35.1%) | 213 | `runs/ft-sorted-clean-first` (tested: `...-clean-first-ema`) |
| **v3.ir** | m7 | v2.i | R3 only: 940 (3 lucky out) | new, a frame every 5 steps | **741 (37.05%)** | **224** | `runs/m7-train` (tested: `runs/m7`) |

v3.ir vs v2.i: 128 rescued / 108 broken (sign p = 0.22): Object 239 vs 198 (p = 4e-6), Goal 173 vs 188 (p = 0.06,
forgetting without replay), Spatial 274 vs 278, Long 55 vs 57; Long 2 0 -> 3/50 (first official successes from search
data on a 0/50 task). Dev 224 vs 208 (36/20, p = 0.044; Object 76 vs 65). Report: `runs/m7-report.md`, dev
`runs/dev-m7/`. v3.ir is the search policy for round 4 (PC2, plans/long-r4-plan.json).

Lineage: v0 -> v1 -> v2.i -> v3.ir (incremental chain); v0 -> v2 (union retrain); v0 -> v2.r / v2.rb / v2.rc (recipe and
sorting variants on the same R1 + R2 data).

Original recipe: full action expert, Adafactor, lr 2.5e-5, warmup 200, batch 8, 6,000 steps (v1: 4,000), uniform frames,
a frame every 9 steps (v1: 4). New recipe (`r`): as above plus the `r` changes, a frame every 3 steps unless noted.

Data rounds (successes found by per-layout DYCORS on fresh layouts, never official scenes): R1 = search with v0,
R2 = search with v1, R3 = search with v2. New models are trained into `runs/<folder>-train` and tested as
`runs/<folder>` (report `runs/<folder>-report.md`, dev check `runs/dev-<folder>`).
