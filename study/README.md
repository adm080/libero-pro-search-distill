# Robot memory experiments with a pretrained VLA

We use a released **π0.5 LIBERO policy (4.14 billion parameters)** as the base. Its weights remain frozen. A separate memory bank learns continuous motion corrections from demonstrations and interpolates them at new visual/proprioceptive contexts. The experiment measures whether this adds value over a strong pretrained policy.

The original custom Fetch experiments remain in `../robot-gpu-study`. Their artificial calibration-shift results are separate from the benchmark results here.

## Environments and model

| Component | Selection | Purpose |
|---|---|---|
| Standard manipulation | [Official LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Spatial, Object, Goal, and Long suites; 40 tasks, 50 official initial states per task |
| Context changes | [Official LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Robot starting poses, object layouts, camera viewpoints, instructions, lighting, textures, and sensor noise |
| Base policy | [LeRobot π0.5 LIBERO v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) | Public released weights, with frozen image encoders and action policy |
| Memory demonstrations | [LeRobot LIBERO dataset](https://huggingface.co/datasets/lerobot/libero) | 1,693 trajectories, 273,465 frames, 40 instructions |

LIBERO-Plus contains 10,030 variants. This first registered study samples **10 variants per category per suite**, for 280 episodes. Variant selection uses a fixed hash of task names before policy inference. A sample result is not a full LIBERO-Plus leaderboard result. `make_evaluation_plan.py --benchmark libero_plus --output plans/libero-plus-full.json` registers the full set.

The model is open-weight under its model-card Gemma license. The inference code is LeRobot's implementation of Physical Intelligence's [OpenPI](https://github.com/Physical-Intelligence/openpi). This is a strong released baseline; we make no current state-of-the-art claim.

## Verified starting point

- All 40 standard tasks initialized, stepped, and rendered.
- All seven Plus categories initialized and rendered in each of the four suites (28 checks).
- Every checkpoint tensor loaded strictly; 813 state tensors checked against checkpoint values; zero trainable parameters.
- GPU inference on the RTX 5070 Ti 16 GB works. Single-query peak allocated CUDA memory was 8.87 GiB. The active desktop and rendering use additional memory.
- Initial one-episode-per-task smoke test: **39/40 successes**, including 9/10 Spatial and 10/10 in each other suite. This is a setup check, not a precise benchmark score.
- Four-episode batched control check: 4/4 successes. Four independent simulator workers reproduced every saved state, action, feature and success value bit-for-bit; the formal run uses these workers. Batch sizes 1, 2, 4, and 8 ran successfully. BF16 batching causes small numerical differences, so comparisons use the same batch size.
- Faster simulator soft resets failed an exact state/observation equivalence check. All evaluation runs use the standard hard resets.

Evidence is in `evidence/`, `runs/libero-baseline-40task-smoke/`, and `runs/batch-smoke/`. Main run status is in `study-status.json` and each run's `progress.json`. Only `completion.json` confirms a finished run. The final report generator excludes incomplete runs. `runs/libero-base-2000` is a preserved, superseded serial performance run; the complete registered baseline restarts in `runs/libero-base-parallel-2000`. No outcomes determined which episodes were retained.

## What memory learns

The context is two camera views, the robot's 8D proprioceptive state, and the instruction. No simulator object poses, task success signal, future observation, or benchmark trajectory enters the memory key.

1. Extract the frozen policy's mean image-projection features from both views (4,096 dimensions).
2. Fit a 24-dimensional PCA representation and state scaling using training trajectories only, separately for each known instruction.
3. Store the first ten expert motion actions minus the frozen policy's predicted motion actions as the residual target. Store episode/frame IDs for provenance.
4. Retrieve nearby contexts and solve a local regularized Gaussian RBF system:

   `correction(c) = k(c,C)^T [K(C,C) + λI]^-1 residuals(C)`

5. Apply the selected blend strength and correction bound. A support-distance gate decreases memory influence away from training data and falls back entirely for sufficiently distant contexts or unmatched instructions. The pretrained gripper command is preserved.

Here, the proposed `x` is a short continuous **motion correction**, not an absolute grasp position. The base policy still generates the action plan and interprets the images and instruction. A learned metric defines which contexts are close; no guarantee follows from having two examples on opposite sides of an object.

This implementation is a demonstration-trained residual memory experiment. It is not an outcome-prediction model or an online learner from benchmark failures. Evaluation outcomes are stored separately and never added to the bank during the study.

The core implementation is `rbf_memory.py`; extraction is `build_demo_features.py`; fitting, model selection, and offline scoring are in `fit_memory.py`.

Extraction completed for all 1,693 demonstrations: **13,722 context/action-chunk pairs**. The fitted bank and its frozen configuration are in `memory/rbf-v1/manifest.json`. It uses 8 neighbors, RBF bandwidth 1.0, ridge 0.01, state weight 2.0, blend strength 0.25, and motion correction bound 0.25.

## Data separation and comparisons

The complete-trajectory split is fixed and stratified by instruction:

| Split | Trajectories | Use |
|---|---:|---|
| Train | 1,187 | PCA, scaling, memory entries, support radius |
| Validation | 253 | Neighbor count, bandwidth, blend strength, correction bound, state weighting |
| Offline test | 253 | Imitation-error measurement after the bank/configuration are frozen |

These are held out from **memory fitting**, not from the released base model's training. Offline imitation error does not establish robot task success. The separate simulator evaluations are the task-success measurements.

Standard LIBERO evaluates the same task families on which this checkpoint was fine-tuned. Its score alone does not establish generalization to novel tasks or contexts; Plus supplies explicit context perturbations.

The methods are the frozen policy, nearest-neighbor residual memory, and local RBF residual memory. Nearest-neighbor and RBF configurations are selected independently using the same validation metric. Zero memory strength is a candidate.

Validation selected **zero strength for unrestricted nearest-neighbor memory**. That finding is retained in the original bank. For the full retrieval comparison, a separate positive-strength ablation is frozen in `memory/nearest-positive-v1/`: blend 0.25, correction bound 0.1, state weight 0.5. It is the best positive-strength candidate on the same validation split. `plans/nearest-ablation-addendum.json` records this refinement; no robot test outcomes selected its configuration. The main benchmark's `nearest` rows use this labeled positive ablation. The automatic zero-strength version also passed the eight-episode integration check.

On 253 held-out demonstration trajectories (2,038 contexts), task-macro motion NMSE was 0.01204380 for the base, 0.01187205 for RBF (**1.426% relative reduction**), and 0.01214094 for the positive nearest-neighbor ablation (**0.807% increase**). These are imitation errors, not task success rates. The first real-simulator integration checks completed 8/8 episodes for the base, RBF, and positive nearest-neighbor methods. See `study-status.json` for the large paired benchmark's current state, and `INITIAL_RESULTS.md` for the completed initial measurements.

The standard plan has 2,000 episodes per method; the Plus sample has 280 per method, for **6,840 formal evaluation episodes**. The first study uses evaluation seed 7. Each comparison uses the same official initial states, step budgets, image pipeline, base weights, batch shape, and per-query action-noise seeds. Initial state and observation hashes are saved to verify matching.

Task success is the unmodified environment's BDDL success predicate. There are 10 settling steps and then maximum action counts of 220 / 280 / 300 / 520 for Spatial / Object / Goal / Long. The policy predicts 50 actions and executes 10 before replanning. Both RGB views are rendered at 256 pixels, rotated 180 degrees as in the upstream evaluation, and processed with the checkpoint's saved normalization and 224-pixel model resize.

Published protocols differ: OpenPI's example executes 5 actions per query; this released LeRobot checkpoint uses 10. Current LeRobot also uses a different Spatial step cap in its wrapper. We use the canonical 220-step Spatial cap and disclose the native Windows stack, independent per-episode simulator seeds, and BF16 batching. Results should be compared to our matched frozen-policy run; they are not an exact reproduction of every published score.

LIBERO-Plus's pinned upstream `task.language` includes variant suffixes for non-language perturbations. We pass that string unchanged to every base-policy call. Memory may match a known instruction prefix; paraphrases that cannot be matched fall back to the base. This limitation is part of the method, not a silent benchmark rewrite.

The report includes successes, failures, per-suite/category rates, rescued versus regressed paired episodes, and a 10,000-draw bootstrap over original-task families. One seed and a Plus subset do not establish a state-of-the-art result.

## Run the experiment

Run commands from this directory in PowerShell. The current machine has both environments installed.

```powershell
# Keep this process running in its own terminal.
.\.venv-policy\Scripts\python.exe -u serve_policy.py

# Extract features and base predictions; safely resumes completed episodes.
.\.venv-policy\Scripts\python.exe -u build_demo_features.py

# Once extraction completes, fit and freeze memory; score held-out demonstrations.
.\.venv-policy\Scripts\python.exe -u fit_memory.py
.\.venv-policy\Scripts\python.exe -u make_nearest_ablation.py

# Example registered benchmark comparisons; use new output directories.
.\.venv-sim\Scripts\python.exe -u run_parallel_benchmark.py --plan plans/libero-2000.json --method base --output runs/reproduction-base
.\.venv-sim\Scripts\python.exe -u run_parallel_benchmark.py --plan plans/libero-2000.json --method rbf --output runs/reproduction-rbf
.\.venv-sim\Scripts\python.exe -u run_parallel_benchmark.py --plan plans/libero-2000.json --method nearest --memory memory/nearest-positive-v1 --output runs/reproduction-nearest

# Resume an interrupted evaluation with its original arguments plus --resume.
# Generate a report only from completed runs.
.\.venv-policy\Scripts\python.exe summarize_results.py runs/reproduction-base runs/reproduction-rbf runs/reproduction-nearest
```

`continue_study.py` is the finite supervisor for the already-started extraction and base evaluation. It fits memory when extraction finishes, checks all three methods on eight diagnostic episodes, waits for the base evaluation, runs the remaining five comparisons, and writes `reports/benchmark-results.md`. Do not start a second supervisor while one is running. It does not publish anything or change its hyperparameters in response to test scores. A failed stage is recorded in `study-status.json`, with its log path.

## Reproduce the installation

Two Python environments avoid changing LIBERO's legacy simulation stack to satisfy modern policy dependencies:

```powershell
python -m uv venv --python 3.10 .venv-sim
python -m uv venv --python 3.12 .venv-policy
python -m uv pip install --python .venv-sim\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r requirements-sim.txt
python -m uv pip install --python .venv-policy\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r requirements-policy.txt
python -m uv pip install --python .venv-policy\Scripts\python.exe --no-deps -e vendor/lerobot
```

First clone the four official repositories named in `source-revisions.json` into their listed `vendor/` folders and check out the recorded commits. On Windows, clone LIBERO-Plus with `git -c core.longpaths=true clone ...` because upstream filenames exceed the normal path limit. Python is 3.10.22 for simulation and 3.12.10 for the policy. CUDA PyTorch 2.11.0+cu128 supports the installed GPU; simulation's PyTorch 2.2.2+cpu only reads official initial-state files.

Download the pinned artifacts, then extract Plus assets:

```powershell
python fetch_artifacts.py model
python fetch_artifacts.py dataset
python fetch_artifacts.py assets
python extract_plus_assets.py
```

`fetch_artifacts.py` verifies published LFS SHA-256 or Git blob hashes; manifests record repository revisions, URLs, sizes, and local SHA-256 values. The public SentencePiece tokenizer is the exact asset used by OpenPI, checked against a fixed SHA-256. No account token is required for these public artifacts.

Plus sensor-noise tasks require ImageMagick. On this Windows installation, micromamba 2.9.0 creates a local runtime at `runtime/imagemagick` using conda-forge ImageMagick `7.1.2_31=imagemagick_h4a4b7db_2`. `requirements-imagemagick-lock.txt` contains the explicit package URLs. `benchmark_runtime.py` discovers its DLLs in `Library/bin`, creates the Wand-compatible DLL aliases, and configures only the current process. The benchmark source stays unchanged.

`benchmark_runtime.py` also supplies the Windows DLL location required by robosuite 1.4, selects native GLFW GPU rendering in place of Linux EGL, and writes project-local LIBERO path configuration. It does not replace the user's global LIBERO configuration or modify physics/controller parameters.

Portable Python requirements are in `requirements-policy.txt` and `requirements-sim.txt`; the original exact installation snapshots are retained as `*-lock.txt`. Standard benchmark, Plus, LeRobot, and OpenPI tracked source files were unchanged at setup verification.

## Verification

```powershell
.\.venv-policy\Scripts\python.exe test_memory.py
.\.venv-sim\Scripts\python.exe test_memory.py
.\.venv-sim\Scripts\python.exe smoke_environments.py --all-tasks
.\.venv-sim\Scripts\python.exe smoke_environments.py --benchmark libero_plus --category-samples
```

The memory tests check exact interpolation at stored contexts, interpolation at unseen contexts, duplicate-center regularization, exclusion of the same trajectory from support calibration, instruction fallback, out-of-support fallback, preservation of gripper commands, and lack of input mutation.

The machine can run the full finite study locally. Standard hard resets and rendering consume significant CPU time alongside GPU inference, so high GPU utilization during model batches does not imply every simulator stage can run entirely on the GPU.
