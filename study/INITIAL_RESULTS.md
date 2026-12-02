# Initial robot memory results

Snapshot: October 18, 2026, New York time. The large evaluation is running; these are completed setup and initial experiment results.

## Base model and environments

The base is [LeRobot's released π0.5 LIBERO model](https://huggingface.co/lerobot/pi05_libero_finetuned_v044), with **4.14 billion parameters**. All weights are frozen. The memory uses the model's image features plus robot proprioception to predict short motion corrections. It runs on the local **RTX 5070 Ti, 16 GB**.

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO): all 40 standard tasks across Spatial, Object, Goal and Long suites.
- [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus): a fixed sample of 280 variants covering robot starting poses, object layouts, camera views, language, lighting, backgrounds and sensor noise. This is a sample of the 10,030-variant benchmark.

All 40 standard environments and all 280 selected Plus environments passed initialization, stepping and camera checks. The pretrained policy's initial one-episode-per-task check completed **39/40 tasks**. This is a small setup check, not a precise benchmark estimate.

## Memory learning and completed measurements

The bank contains **9,649 training contexts from 1,187 demonstration trajectories**. Another 253 complete trajectories select hyperparameters; 253 are reserved for offline testing. A direct audit confirmed that validation and test episode IDs are absent from the bank. These splits are held out from memory fitting, not from the released base model's training.

Each entry stores a visual/proprioceptive context and an expert-minus-base motion chunk. The RBF estimates a continuous correction at a new context; a distance gate reduces influence outside demonstrated support. The base policy controls the gripper.

| Offline method | Task-macro motion NMSE | Relative change versus base |
|---|---:|---:|
| Frozen π0.5 | 0.01204380 | — |
| RBF residual memory | 0.01187205 | **1.426% lower** |
| Positive nearest-neighbor ablation | 0.01214094 | 0.807% higher |

These measurements use 2,038 contexts from the 253 offline test trajectories. The RBF error reduction's 95% task-bootstrap interval is **0.879% to 1.975%**, using 10,000 resamples over 40 tasks. The metric compares motion commands to demonstrations; it does not measure task completion.

Validation selected RBF blend strength 0.25 with 8 neighbors. Unrestricted nearest-neighbor selection chose zero strength. We preserve that result and separately freeze the best positive-strength nearest-neighbor candidate from validation for the robot ablation. Its rule and timing are recorded in `plans/nearest-ablation-addendum.json`.

| Robot integration check | Completed tasks |
|---|---:|
| Frozen π0.5 | 8/8 |
| π0.5 + RBF memory | 8/8 |
| π0.5 + positive nearest-neighbor memory | 8/8 |

All eight starting observations matched between methods. Both memory methods actually changed the motion commands in every episode while preserving gripper commands. This confirms that the complete memory-to-robot path works. The small check shows no task-success advantage yet.

## Larger study in progress

The finite run sequence evaluates three methods on **2,000 LIBERO episodes and 280 LIBERO-Plus episodes each**, totaling **6,840 formal episodes**. It records successes and failures, verifies paired starting observations, and reports task-cluster bootstrap intervals. The episode lists were fixed before evaluation; memory settings were chosen using demonstration validation data only.

The simulator uses four independent processes. A control comparison reproduced every saved state, action, feature and outcome bit-for-bit against the serial runner. Standard hard resets remain enabled. A faster soft-reset option failed an equivalence check and was rejected.

The study takes several hours. `study-status.json` identifies the current stage; each active run has a `progress.json`. Completed runs have a `completion.json`. The supervisor writes `reports/benchmark-results.md` and JSON as full comparisons finish. The current full baseline is `runs/libero-base-parallel-2000`; the earlier serial performance run is retained separately and excluded from final scores.

The evidence currently supports a working pretrained robot system and a small offline RBF improvement. Improved robot success, robustness gains, or state-of-the-art performance require the larger results.

## Code and evidence

- `rbf_memory.py`: local regularized Gaussian RBF, context representation, support gate, policy correction.
- `fit_memory.py`: train-only fitting, validation selection, frozen-bank creation, offline test.
- `make_nearest_ablation.py`: separately labeled positive retrieval comparison.
- `run_parallel_benchmark.py`: official simulator evaluation and per-episode evidence.
- `continue_study.py`: finite automated experiment sequence with visible failure status.
- `evidence/memory-audit.json`: bank split audit and proof that corrections reached the robot loop.
- `evidence/memory-integration/positive-ablation-results.md`: completed paired integration checks.
- `README.md`: installation, pinned sources, commands, protocol differences and limitations.
