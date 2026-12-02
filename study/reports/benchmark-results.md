# Pretrained policy and RBF memory results

Only completed evaluation runs appear below.

| Benchmark / method | Successes | Success rate |
|---|---:|---:|
| libero/base | 1941/2000 | 97.05% |
| libero/rbf | 1950/2000 | 97.50% |

Paired changes use the same official initial states and per-query noise seeds. Confidence intervals resample complete original-task families (10,000 bootstrap draws).

- libero/rbf: +0.45 percentage points (95% task-cluster bootstrap CI -0.30 to +1.20); 38 rescued, 29 regressed; 1 starting-observation mismatches.

LIBERO-Plus is a prespecified 280-variant stratified sample, not its complete 10,030-variant leaderboard. This is one evaluation seed; no state-of-the-art or statistically reliable improvement claim follows from a point estimate alone.
