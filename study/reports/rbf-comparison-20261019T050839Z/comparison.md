# Baseline and RBF memory: matched robot trials

Snapshot: 2026-10-19T05:08:39.945563+00:00. **Preliminary:** 1,968/2,000 paired trials. Base weights and RBF configuration are frozen.

| Task suite | Trials | Baseline success | RBF success | Change (percentage points) |
|---|---:|---:|---:|---:|
| Spatial | 500 | 490/500 (98.00%) | 491/500 (98.20%) | +0.20 |
| Object | 500 | 492/500 (98.40%) | 496/500 (99.20%) | +0.80 |
| Goal | 500 | 490/500 (98.00%) | 490/500 (98.00%) | +0.00 |
| Long / multiple steps | 468 | 437/468 (93.38%) | 444/468 (94.87%) | +1.50 |
| Overall | 1968 | 1909/1968 (97.00%) | 1921/1968 (97.61%) | +0.61 |

RBF rescued 38 baseline failures and regressed on 26 baseline successes.

Paired change: +0.61 percentage points; 95% task-cluster bootstrap interval -0.05 to +1.27 (10,000 resamples of original task families).

This is one evaluation seed. An interval containing zero does not establish a reliable gain. LIBERO-Plus context-shift results are separate and are not included here.

This is a descriptive interim snapshot. Only trials completed by both methods are compared; the remaining registered trials continue unchanged. Repeated interim intervals are not sequentially adjusted significance tests.

All 1,968 official initial-state hashes match. 1 combined starting-observation hash differs. The hash includes both RGB views and proprioception; the discrepancy's cause is not established.

Excluding those discrepancies leaves 1,967 pairs and a change of +0.61 percentage points. All trials remain in the primary result; this is a sensitivity check.

Matched episode records and machine-readable statistics are saved beside this report.
