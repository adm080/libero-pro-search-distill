# Baseline and RBF memory: matched robot trials

Snapshot: 2026-10-19T05:20:04.855182+00:00. **Complete:** 2,000/2,000 paired trials. Base weights and RBF configuration are frozen.

| Task suite | Trials | Baseline success | RBF success | Change (percentage points) |
|---|---:|---:|---:|---:|
| Spatial | 500 | 490/500 (98.00%) | 491/500 (98.20%) | +0.20 |
| Object | 500 | 492/500 (98.40%) | 496/500 (99.20%) | +0.80 |
| Goal | 500 | 490/500 (98.00%) | 490/500 (98.00%) | +0.00 |
| Long / multiple steps | 500 | 469/500 (93.80%) | 473/500 (94.60%) | +0.80 |
| Overall | 2000 | 1941/2000 (97.05%) | 1950/2000 (97.50%) | +0.45 |

RBF rescued 38 baseline failures and regressed on 29 baseline successes.

Paired change: +0.45 percentage points; 95% task-cluster bootstrap interval -0.30 to +1.20 (10,000 resamples of original task families).

This is one evaluation seed. An interval containing zero does not establish a reliable gain. LIBERO-Plus context-shift results are separate and are not included here.

All 2,000 official initial-state hashes match. 1 combined starting-observation hash differs. The hash includes both RGB views and proprioception; the discrepancy's cause is not established.

Excluding those discrepancies leaves 1,999 pairs and a change of +0.45 percentage points. All trials remain in the primary result; this is a sensitivity check.

Matched episode records and machine-readable statistics are saved beside this report.
