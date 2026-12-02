# Steering a frozen π0.5 where it fails: outcome memory + DYCORS on LIBERO-PRO

October 19, 2026. This study replaces the earlier ceiling-limited LIBERO comparison (π0.5 97.05% → RBF memory 97.50%, +0.45 pp, CI includes zero) with tasks where the pretrained policy mostly fails and where published state-of-the-art numbers exist.

## 1. Why new tasks

Standard LIBERO is saturated for this checkpoint: 1,941/2,000 base successes left almost nothing for memory to fix. [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) (Zhou et al., arXiv 2510.03827) perturbs the same four suites and shows that VLAs that score >90% on LIBERO collapse when objects are moved (**Position**) or the goal is changed (**Task**). Its official table:

| Model | Goal Pos | Spatial Pos | Long Pos | Object Pos | Task (all suites) |
|---|---:|---:|---:|---:|---:|
| **π0.5** | 0.38 | 0.20 | 0.08 | 0.17 | 0.00–0.01 |
| π0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| OpenVLA | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| MolmoAct | 0.00 | 0.00 | 0.00 | 0.06 | 0.00–0.06 |
| NORA | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| x-VLA | 0.01 | 0.00 | 0.00 | 0.02 | 0.00–0.10 |

π0.5 is the strongest model there and still fails about 79% of Position episodes. For context, on [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) π0.5 reaches 84.4% overall (camera 78.4%, robot initial state 73.6%; GE-Act 2.0, arXiv 2609.05588, Table 5), so LIBERO-Plus is not a "mostly fails" benchmark for this model.

**Reproduced here** (`runs/pro-swap-base`, starting states 0–2 of every task, our Windows stack): 25/120 = **20.8%** overall (Spatial 14/30, Object 3/30, Goal 7/30, Long 1/30), matching the published 20.8% average. Most tasks fail on every attempt; a few succeed sometimes.

Position = the `*_swap` suites: the target object trades places with another object (e.g. the plate moves 17–47 cm), so the memorized trajectory ends in the wrong place. Files come from the Hugging Face dataset `zhouxueyang/LIBERO-Pro`; the 80 init files were checked to contain only NumPy arrays before loading.

**Protocol note on Task.** LIBERO-PRO's reference evaluation passes `task.language`, which its registry derives from the *original* file name, while the Task-perturbed BDDL defines a new goal and instruction (e.g. "open the bottom drawer" in a file named `open_the_middle_drawer_of_the_cabinet`). Our Task stage passes the BDDL's own instruction (`--instruction-source bddl`). That is the fair version, but it is not identical to how the published Task column was produced.

## 2. Reinterpreting the RBF memory

The earlier memory (`rbf_memory.py`, `memory/rbf-v1`) stored, at each visual context, the **expert-minus-base action** from demonstrations and interpolated that correction directly. Three limits followed:

1. It can only reproduce what demonstrations contain; LIBERO-PRO scenes have no demonstrations.
2. It never sees outcomes, so it cannot know whether a correction helps; failures carry no information.
3. Interpolating the decision itself is the "direct RBF" that lost to outcome-based selection in our Fetch study (mug: 80% vs 99.7%).

New interpretation (`steer_memory.py`): **the memory is a contextual response surface of outcomes, and decisions come from optimizing it.**

- Every attempt is stored, successes and failures: context key `c` (π0.5's own first-frame vision features, PCA to 4 dims, plus end-effector position), decision `x`, outcome `y` (1 for success; otherwise partial credit from the BDDL goal predicates and object-to-target distance, used only as a label).
- A regularized cubic RBF with a linear tail models `y = f(c, x)` per task on the joint scaled space (context distances are down-weighted by a factor of 4).
- **Choosing x is a DYCORS run per task** (Regis & Shoemaker 2013), as you proposed: start from `x = 0` (the unmodified policy), perturb a random subset of the incumbent's coordinates with probability decaying as `φ0(1 − ln(n+1)/ln(N+1))`, adapt σ from success/failure counters (τ_success = 3, τ_fail = max(5, d)), generate `min(100d, 2000)` candidates, and pick the minimum of `w·V_surrogate + (1 − w)·V_distance` with `w` cycling 0.3/0.5/0.8/0.95. The incumbent is the evaluated decision with the best *smoothed* prediction, so one lucky success does not capture the search.
- **Deployment is pessimistic** (Thread 1's "pessimism on the first try"): maximize `clip(f, 0, 1) − 0.3 × distance to tried points`, and keep `x = 0` unless that beats `x = 0`'s own pessimistic value by 0.05 (do-no-harm gate). Test outcomes are never added to the memory.

## 3. What x is

`x ∈ [−1, 1]^8` steers π0.5's **flow-matching start noise**: for every replanning query, `ε' = (ε_seed + Σ_j 3u_j E_j) / sqrt(1 + |3u|²)` with eight fixed standard-normal tensors `E_j` (50 × 32, one set per query index). This is exactly N(0, I) for every fixed `u`, so the policy always receives in-distribution noise. `u = 0` reproduces the base sample. Weights, images, instruction and gripper logic are untouched. This is the policy's own latent action space, the lever DSRL (Wagenmaker et al. 2025) steers with reinforcement learning; here a 20-episode outcome memory with DYCORS steers it.

The lever was chosen by a diagnostic before the registered run (`runs/lever-test`, starting state 45, which the night run never uses), on 8 tasks where the base had failed. Random **motion** decisions (perceived end-effector shift by gripper phase plus action bias) succeeded 0/40 times and lowered scores even where base succeeded. Random **noise** decisions succeeded 8/40 times, flipped a base failure, and never hurt. A root cause for the motion lever's weakness: π0.5 discretizes the mean/std-normalized state into 256 bins clipped at ±1 std (about ±10 cm in x, ±15 cm in y), so large perceived shifts saturate.

## 4. The registered night run (`plans/night-plan.json`)

Stage 1, `runs/pro-position-noise`: LIBERO-PRO Position, 40 tasks.

| Arm | Adaptation (starting states 0–19) | Test (held-out states 30–39) |
|---|---|---|
| base | none | x = 0 |
| dycors-memory | 20 episodes per task, DYCORS on the outcome surface | frozen memory, pessimistic exploit |
| random-memory | 20 episodes per task, uniform x | same surface and exploit rule |
| residual | the earlier demo-residual RBF (`memory/rbf-v1`) | unchanged |

Identical per-query seeds across arms; one evaluation seed (7). Stage 2, `runs/pro-task-noise`: LIBERO-PRO Task with BDDL instructions, base vs dycors-memory only.

Outputs per stage: `episodes.jsonl` (every episode, decision, outcome, proposal metadata), `memory-*.jsonl` (frozen banks), `report.md` / `report.json` (held-out success per suite and arm, paired change with 10,000-draw task-bootstrap CI, rescued/regressed counts, adaptation curves, gate usage).

## 4a. Stage 1 results (LIBERO-PRO Position, completed 07:00)

Held-out first attempt, 100 episodes per suite and arm (states 30–39), identical starting observations for all 400 pairs (hash-verified):

| Suite | base π0.5 | dycors-memory | random-memory | old residual memory | published π0.5 |
|---|---:|---:|---:|---:|---:|
| Spatial | 42% | **47%** | 42% | 44% | 20% |
| Object | 16% | **20%** | 13% | 17% | 17% |
| Goal | 22% | **25%** | **25%** | **25%** | 38% |
| Long | **8%** | 5% | 5% | 5% | 8% |
| Overall | 22.0% | **24.2%** | 21.2% | 22.8% | 20.8% |

Paired against base, with 95% task-bootstrap intervals: dycors-memory **+2.2 pp** (−0.2 to +5.0; 15 rescued, 6 regressed); random-memory −0.8 (−3.0 to +1.5; 10/13); old residual +0.8 (−1.8 to +3.5; 14/11). Published comparators on the Position column: OpenVLA, π0 and NORA 0%; MolmoAct ≤ 6%; x-VLA ≤ 2%.

What it shows:

- 24 of 40 tasks were never solved by any arm in 20 adaptation and 10 test episodes each. These are deterministic failures that steering the start noise cannot reach.
- The gains come from tasks where π0.5 succeeds sometimes. Spatial task 5 went 6 → 9/10, task 1 1 → 3; Object task 6 0 → 2; Goal task 1 3 → 6.
- Same budget, same surface, same deployment rule: the DYCORS-built memory beat the random-built one by 3 pp. Where a memory overrode the base, DYCORS's choices had 45% adaptation success, 27% held-out success, and base had 23% on the same episodes. Random's choices: 54% → 21% vs base 22%. DYCORS concentrates trials near its incumbent, so its picks rest on neighbouring evidence rather than one lucky draw.
- **Winner's curse.** x = 0 was evaluated once per task, so the gate compared a one-sample estimate of the pretrained policy against the best of about 19 one-sample estimates. On Long tasks 1 and 5 every memory replaced a 40% base with a steered decision and lost (8% → 5%).
- Determinism: all 371 test episodes where a memory kept x = 0 reproduced the base outcome and step count exactly.

## 4a'. Stage 2 results (LIBERO-PRO Task, completed 09:14) and an instruction check

Held-out first attempt, with the Task BDDL's own instruction:

| Suite | base π0.5 | dycors-memory | published π0.5 |
|---|---:|---:|---:|
| Goal | 14% | 14% | 0% |
| Spatial | 49% | 48% | 1% |
| Object | 12% | 11% | 1% |
| Long | 22% | 20% | 1% |
| Overall | **24.2%** | 23.2% | 0.8% |

DYCORS-memory: −1.0 pp (−2.5 to +0.5; 4 rescued, 8 regressed). This is the same winner's curse as on Long Position: 237 of 400 test episodes overrode the base on one-sample evidence.

**Instruction check** (`instruction_check.py`, `runs/pro-task-instruction-check`): same starting states, seeds and noise as the base arm; only the instruction changes to LIBERO-PRO's registry instruction, which is derived from the file name and describes the *original* task. It covers the 15 tasks where the new-instruction base succeeded at least once, states 30–31.

| Suite | New (BDDL) instruction | Old (filename-derived) instruction |
|---|---:|---:|
| Long | 4/6 | 2/6 |
| Goal | 4/6 | 2/6 |
| Object | 2/4 | 0/4 |
| Spatial | 11/14 | 0/14 |
| Overall | **21/30** | **4/30** |

The 4 old-instruction successes are cases where doing the old task also satisfies the new goal ("put both moka pots on the stove" vs "put the left moka pot on the stove"). Starting observations matched in 28 of 30 pairs.

This is consistent with LIBERO-PRO's near-zero Task column measuring, at least partly, that models are told the original task. Two pieces of evidence point the same way:

- **The paper's definition.** Section 4.1 of arXiv 2510.03827 defines the Task perturbation as **T(T) = (l, e, G(T))**: the instruction *l* and environment *e* are unchanged and only the goal *G* changes. Its semantic perturbation, by contrast, changes *l*: T(L_sem) = (l(L), e, G).
- **The reference integration.** It passes `task.language`, which is derived from the file name, i.e. the original task.

The paper does not state the instruction separately for its π0.5 row. To compare like for like, `runs/pro-task-registry-instruction` ran plain π0.5 on all 40 Task tasks, held-out states 30–39, with that original instruction:

| Suite | New (BDDL) instruction | Original (filename-derived) instruction | Published π0.5 |
|---|---:|---:|---:|
| Long | 22/100 | 7/100 | 1% |
| Goal | 14/100 | 10/100 | 0% |
| Object | 12/100 | 0/100 | 1% |
| Spatial | 49/100 | 1/100 | 1% |
| Overall | **97/400 (24.2%)** | **18/400 (4.5%)** | 0.8% |

Under LIBERO-PRO's protocol our pipeline lands near the published figure (4.5% vs 0.8%). Given the new task's instruction, π0.5 reaches 24.2%. Starting observations matched in 368 of 400 pairs; the rest differ slightly, which is consistent with environment re-creation order and does not change the conclusion. Given the right instruction, π0.5 mostly solves new tasks that coincide with trained skills (e.g. "pick the alphabet soup…", "turn off the stove"). New combinations ("open the bottom drawer", "put the cream cheese on the rack") stay at 0%.

## 4b. v2 follow-up (`steer_memory_v2.py`, `steer_study_v2.py`, plan `plans/night-plan-v2.json`)

Registered at 07:08, before any v2 outcome. It starts automatically when the night supervisor exits (`chain_after.py`), with a 10:45 deadline. Changes:

1. x = 0 is re-tested at attempts 0, 4, 8 and 12.
2. The last three attempts re-test the incumbent.
3. A task with no success after 10 attempts stops adapting.
4. Deployment uses kernel-weighted Beta posteriors and deploys a steered decision only if P(p_decision > p_base) ≥ 0.8.

Held-out base outcomes are reused from stage 1. Every kept-x = 0 v2 episode is re-checked against them. Report: `runs/pro-position-noise-v2/report.md`.

**v2 result (complete, 400 paired held-out episodes; the Long suite was finished by a resumed run at 10:55).**

| Arm | Successes | Change vs base | 95% CI | Rescued / regressed |
|---|---:|---:|---|---:|
| base π0.5 | 88/400 | — | — | — |
| v1 dycors-memory | 97/400 | +2.2 pp | −0.2 to +5.0 | 15 / 6 |
| v1 random-memory | 85/400 | −0.8 pp | −3.0 to +1.5 | 10 / 13 |
| **v2 dycors2-memory** | 93/400 | +1.2 pp | −0.2 to +3.2 | 9 / 4 |

- **Long fixed:** v2 removed the Long regression (9/100 vs base 8, v1 5).
- **Cheaper:** it used 31% fewer adaptation episodes (550 vs 800).
- **Too strict:** it kept the base on 350 of 400 episodes and gave up part of v1's gains elsewhere.
- **Determinism:** 350/350 kept-x = 0 episodes reproduced base exactly.

Next design: allocate the adaptation budget adaptively. Stop hopeless tasks early and spend the saved tries re-testing promising candidates, so the gate has enough evidence instead of a stricter threshold.

## 4c. Comparison with published models (LIBERO-PRO, success %)

Published rows are from the LIBERO-PRO README, QuoVLA (arXiv 2605.24890, Table 1b) and PatchWAM (arXiv 2609.25961, Table 9). All published models are evaluated zero-shot on 50 starting states per task. Our rows use the 10 held-out states 30–39 per task; the memory arms also used 20 outcome-labeled adaptation episodes per task on states 0–19.

**Position**

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| OpenVLA, π0 (published) | 0 | 0 | 0 | 0 | 0.0 |
| SimVLA (2026, published) | 29 | 1 | 0 | 3 | 8.3 |
| PatchWAM (2026, published) | — | — | — | — | 8.8 |
| π0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (2026, retrained on π0.5, published) | 40 | 26 | 57 | 21 | **36.0** |
| π0.5, our stack | 42 | 16 | 22 | 8 | 22.0 |
| π0.5 + DYCORS outcome memory (ours, v1) | 47 | 20 | 25 | 5 | 24.2 |
| π0.5 + DYCORS outcome memory (ours, v2) | 44 | 15 | 25 | 9 | 23.2 |

**Task**

| Model | Average |
|---|---:|
| π0.5 (published) | 0.8 |
| PatchWAM / SimVLA (published) | 5.0 / 6.0 |
| QuoVLA (published; instruction source not stated) | 25.5 |
| π0.5, our stack, original instruction (LIBERO-PRO's protocol) | 4.5 (0.3 on the 38 tasks where the old task does not also satisfy the new goal) |
| π0.5, our stack, new task's instruction | 24.2 |
| π0.5 + DYCORS outcome memory, new instruction (ours) | 23.2 |

How to read this:

- **The protocol is confirmed from code.** Physical Intelligence's own LIBERO client (`openpi/examples/libero/main.py`, `task_description = task.language`) and LIBERO-PRO's reference integration both pass the registry instruction. LIBERO-PRO's paper also defines the Task perturbation as T(T) = (l, e, G(T)).
- **Our stack reproduces the published average on Position** (22.0 vs 20.8). The per-suite numbers differ (Spatial 42 vs 20, Goal 22 vs 38). Known differences:
  - LeRobot's PyTorch port of π0.5 (`pi05_libero_finetuned_v044`) instead of the official openpi checkpoint;
  - 10 actions executed per replan (the port's documented setting) instead of openpi's 5;
  - 10 held-out states per task instead of 50;
  - Windows rendering.
- **What the memory claim rests on:** the paired comparison against our own base on identical episodes, +2.2 pp. It does not reach QuoVLA (36.0%), which retrains the model; the memory keeps π0.5 frozen.
- **Open question:** QuoVLA's Task score (25.5%) is close to frozen π0.5 given the new instruction (24.2%). If QuoVLA passes the new instruction, part of its Task gain over published π0.5 may be the instruction, not the model. Check its evaluation code before comparing on Task.
### Verification of the comparison (primary sources, read 2026-10-19)

- **The benchmark authors acknowledge the instruction issue.** In LIBERO-PRO issue #14, a user reported that with `use_task` the policy receives "open the middle drawer" while the BDDL says "open the bottom drawer". Zxy-MLlab replied on 2026-01-09: *"We have noticed this issue … OpenVLA defaults to using the .bddl filename (instead of the lang: text) as the task description."* PR #34 (open) proposes reading the language from the BDDL.
- **An independent paired measurement with the official openpi JAX π0.5 checkpoint** (issue #27; 100 episodes per task, 16,000 episodes, only the prompt source varied) gives the same picture as ours:

  | Task suite | Filename instruction: official ckpt | Filename instruction: ours | BDDL instruction: official ckpt | BDDL instruction: ours |
  |---|---:|---:|---:|---:|
  | Goal | 9.4 | 10 | 22.2 | 14 |
  | Spatial | 0.4 | 1 | 52.7 | 49 |
  | Object | 0.0 | 0 | 10.2 | 12 |
  | Long | 7.8 | 7 | 17.9 | 22 |
  | Overall | **4.4** | **4.5** | **25.8** | **24.2** |

  The same issue shows the Semantic (`_lan`) dimension is a no-op for the same reason: paraphrases never reach the policy.
- **A full-protocol reproduction with the official checkpoint** (issue #27, comment of 2026-09-17; same LIBERO-PRO commit `eafdb809`, 50 episodes per task, 5 actions per replan) gives Position **27.0%** and Task 3.9% with filename prompts, 24.95% with BDDL prompts. Our base Position, 22.0%, sits between the published 20.8% and this reproduction.

### Verdict on the comparison basis

- **Instruction behind the published π0.5 Task row.** LIBERO-PRO's π0.5 evaluation script is not public: issue #12, author reply of 2026-01-09, says it is shared only in the authors' discussion group. The data still decide it. With the new (BDDL) instruction, π0.5 scores 25.8% (official checkpoint, 4,000 episodes, SE 0.7 pp) and 24.2% (ours, 400 episodes, SE 2.1 pp). The published 0.8% lies 36 and 11 standard errors below these, so it cannot come from that protocol. With the filename instruction, π0.5 scores 3.9–4.5% in three independent runs. That protocol is the only one consistent with the published row, and it is what the authors' reply in issue #14, the paper's definition and every public runner (openpi, openvla-oft, lerobot) use.
- **What is matched:** the benchmark files (LIBERO-PRO commit `eafdb809` plus the official HF bddl/init files), the success predicates, the step limits (220/280/300/520), the instruction protocol (filename prompts for published-comparable rows) and the model family (π0.5 LIBERO).
- **What differs, and its measured effect:**

  | Difference | Measured effect |
  |---|---|
  | LeRobot's PyTorch port instead of the official JAX checkpoint | Task under filename prompts: 4.5% vs 4.4% (official); Position: 22.0% vs 27.0% (official reproduction) and 20.8% (published) |
  | 10 actions per replan instead of 5 | Included in the row above |
  | 10 held-out starting states per task instead of 50 | Sampling SE about 2 pp per row |

  The memory arms' gains are measured on the same 400 paired episodes as our own base, so these differences do not affect the method comparison.
- **v2 Long alignment.** 100/100 held-out episodes on states 30–39, 100/100 identical starting observations to base, and 90/90 kept-x = 0 episodes reproduced base exactly. Adaptation had finished before the deadline stop; only test episodes 57–100 ran after the resume, and deployment choices are deterministic (seeded per episode).

### Official-weights rerun (started 2026-10-19 11:49)

`lerobot/pi05_libero_finetuned_v044`, used for every run above, is LeRobot's re-fine-tune of Physical Intelligence's `pi05_libero`: 6k extra steps on HuggingFaceVLA/libero, with mean/std normalization instead of π0.5's quantile default (its training repo is named `..._non_q`). To remove the model difference, `make_official_checkpoint.py` assembles `checkpoints/pi05-libero-official`:

- **Weights:** `lerobot/pi05_libero_base` at revision `5fcf06f`, LeRobot's direct PyTorch conversion of PI's `pi05_libero`. SHA-256 `21b87117…6ba4` verified.
- **Normalization:** openpi's published `norm_stats.json` for that checkpoint, applied with quantile normalization, the same formula as openpi's `_normalize_quantile`.
- **Precision:** bf16 inference.

**Sanity check** (`runs/official-sanity-libero*`), under the official protocol (5 actions per replan): standard LIBERO Spatial 20/20, Long 10/10.

**Registered plan** (`plans/official-plan.json`, `official_protocol.py`): plain π0.5 on all 40 LIBERO-PRO Position tasks and then all 40 Task tasks, with all 50 starting states per task, 5 actions per replan, the filename instruction and seed 7. This is the published protocol, apart from PyTorch-vs-JAX numerics and Windows rendering. Results: `runs/pro-position-official`, `runs/pro-task-official`.

**Position result (complete, 2,000 episodes, 15:51):**

| Suite | Official weights, published protocol | Published π0.5 |
|---|---:|---:|
| Long | 42/500 (8.4%) | 8% |
| Goal | 181/500 (36.2%) | 38% |
| Object | 103/500 (20.6%) | 17% |
| Spatial | 249/500 (49.8%) | 20% |
| **Overall** | **575/2000 (28.7%)** | 20.8% |

Three of four suites reproduce the published numbers within sampling error. The overall rate matches the independent official-checkpoint reproduction in issue #27 (27.0%). Spatial is the outlier in the published table. LIBERO-PRO's swap files pick swap partners from candidate lists (issue #25 reports the released Object swap differs from the paper's description), so the published Spatial figure plausibly came from a different swap configuration.

The LeRobot re-fine-tune used for the memory study scores lower on the same column (22.0% on held-out states 30–39, 10 actions per replan). All memory arms were paired against that same base, so the memory comparison is unaffected.

**Task result (complete, 2,000 episodes, 20:08; filename instruction as in the published protocol):**

| Suite | Official weights, published protocol | Published π0.5 |
|---|---:|---:|
| Spatial | 5/500 (1.0%) | 1% |
| Object | 0/500 (0.0%) | 1% |
| Goal | 49/500 (9.8%) | 0% |
| Long | 44/500 (8.8%) | 1% |
| **Overall** | **98/2000 (4.9%)** | 0.8% |

93 of the 98 successes come from two tasks where executing the original instruction also satisfies the new goal:

- "turn on the stove" scored against "turn off the stove": 49/50;
- "put both moka pots on the stove" scored against "put the left moka pot on the stove": 44/50. LIBERO-PRO issue #38 reports this task's left/right labels are swapped.

On the other 38 tasks the rate is 5/1900 = 0.26%, matching the published 0–1%.

With both columns rerun, the published protocol is reproduced on this machine with the official weights. Position overall is 28.7%, against 20.8% published and 27.0% in the independent reproduction. Task is 4.9%, or 0.26% excluding the two tasks above.

### Memory on the official weights (night of 2026-10-19, registered 20:19)

Plan `plans/official-memory-plan.json`, output `runs/pro-position-official-memory`:

- **Model and protocol:** the same study design as stage 1, on the official weights with the published protocol (5 actions per replan, the filename instruction).
- **Arms:** base, DYCORS-memory and random-memory, on all 40 LIBERO-PRO Position tasks.
- **Data split:** adaptation on starting states 0–19, held-out test on states 20–39. Twice the test set of stage 1, so the 95% interval shrinks from about ±2.8 to about ±2.1 pp.
- **Context encoder:** fitted on the official model's own first-frame features for adaptation states 0–2 (`runs/pro-swap-official-features`).
- **Dropped arm:** the old residual memory, which was fitted to the re-fine-tune's features and does not transfer.
- **Smoke test** (`runs/steer-official-smoke`): kept-x = 0 episodes reproduce base exactly.

**Official-weights memory result (run stopped by the user at about 01:10).** Spatial and Object are complete for all three arms: 200 held-out episodes (states 20–39) per arm per suite. Goal stopped mid-test; Long was not started.

| Spatial + Object, 400 paired episodes | Successes | Change vs base (95% task-bootstrap CI) | Rescued / regressed |
|---|---:|---|---:|
| Base π0.5 (official) | 138/400 (34.5%) | — | — |
| DYCORS-memory (20 tries per task) | 134/400 (33.5%) | −1.0 pp (−2.8 to +0.5) | 18 / 22 |
| Random-memory (20 tries per task) | 149/400 (37.3%) | +2.8 pp (−2.0 to +8.8) | 26 / 15 |

On the official weights, neither memory changes held-out success detectably when it has only 20 tries spread over 20 starting states. The DYCORS-versus-random ordering seen on the LeRobot re-fine-tune does not replicate. This is consistent with the flat adaptation curves: too few evaluations per decision. It motivated the per-scene deterministic search below.

### Experiments 1a and 1b: search, then update the weights (one task, 2026-10-20)

The user stopped the official-weights memory run (partial data kept in `runs/pro-position-official-memory`) and asked for a single-task test.

- **Task:** `libero_spatial_swap` task 1, "pick up the black bowl next to the ramekin and place it on the plate", with the plate moved. Official π0.5 scores 9/50.

**1a, full DYCORS per starting scene** (`scene_dycors.py`, `runs/scene-dycors-spatial1`):

- **Setup:** scenes 0–29, 8 noise knobs. The base noise is fixed per scene, so each scene is a deterministic problem. A scene stops after 3 successes or 200 tries.
- **Result:** plain π0.5 succeeded in 7/30 scenes; DYCORS found successes in **27/30**.
  - First success typically within 2–7 tries.
  - Some scenes needed 12–25 tries, and one needed 143.
  - Scenes 9, 12 and 13 found none in 200 tries.
- **Cost and data:** 1,415 tries, about 2.8 h; 80 successful episodes saved with both views.

**1b, search-then-distill** (`finetune_expert.py`, `runs/ft-spatial1-lora`; evaluation `eval_finetune.py`):

- **Training:** LoRA, r = 32, 2.7 M parameters, on the action expert's q/v and action/time projections (LeRobot's default π0.5 targets). Data: 71 successes from 24 scenes; scenes 27–29 held out. 2,000 steps, 11.4 GB peak.
- **Losses:** training 0.35 → 0.076; held-out 0.12 → 0.067.
- **Evaluation:** published protocol with the same seeds as the official base run, no steering. Report: `runs/ft-spatial1-lora-eval-report.md`.

| Scenes | Plain π0.5 | Updated π0.5 | Rescued | Broken |
|---|---:|---:|---:|---:|
| Trained on (24) | 4/24 | 3/24 | 2 | 3 |
| Never seen, 30–49 (20) | 5/20 | 1/20 | 1 | 5 |
| All 50 | 9/50 | 6/50 | 5 | 8 |

- **Forgetting:** none. Neighbouring tasks 0 and 2 and the original unperturbed task stay at 10/10.
- **Behaviour change:** 36/50 episodes are identical to base (same outcome and length). The update changed behaviour only slightly.

Reading: the search reliably finds solutions, but one round of light distillation did not move them into the weights. The scenes it was trained on did not improve either, so this is under-transfer, not a generalization failure. Likely causes:

1. **Too little capacity:** LoRA on q/v only.
2. **Narrow data:** about 3 successes per scene, all produced by one fixed noise sequence per scene.
3. **Covariate shift:** with fresh noise the rollout leaves the demonstrated states early, and the policy falls back to its old behaviour.

Next options, each cheap on this machine:

- **More capacity:** LoRA on all action-expert linear layers at higher rank, or full expert training.
- **More varied data:** about 10 successes per scene under different base-noise sequences.
- **Iterate:** search from the updated model, retrain, repeat (expert iteration).

**Option A, more capacity** (`runs/ft-spatial1-lora-all`):

- **Setup:** LoRA r = 64 on every action-expert linear layer (attention q/k/v/o and MLP gate/up/down) plus the projections. 28.1 M trainable parameters, 11.7 GB peak; same data and 2,000 steps.
- **Losses:** held-out loss 0.064, versus 0.070 for the q/v-only adapter.
- **Evaluation** (`runs/ft-spatial1-lora-all-eval-report.md`): all 50 official scenes 9/50 → **12/50** (8 rescued, 5 broken); trained scenes 4/24 → 6/24; never-seen scenes 30–49 5/20 → 4/20; no forgetting.

Reading: a small and statistically inconclusive gain. Capacity is not the main bottleneck.

**Option B, more varied data** (registered 07:34, `plans/option-b-plan.json`):

- **Data collection:** per-scene DYCORS on the 24 training scenes under two new base-noise sequences (seeds 8 and 9), at most 80 tries per scene, stopping at 3 successes. Completed 10:43.

| Base-noise seed | Plain π0.5 (first try) | Scenes solved | Tries | Successes saved |
|---|---:|---:|---:|---:|
| 8 (`runs/scene-dycors-spatial1-s8`) | 1/24 | 19/24 | 1,253 | 50 |
| 9 (`runs/scene-dycors-spatial1-s9`) | 11/24 | 23/24 | 414 | 67 |

- **Seed sensitivity:** on the same 24 scenes, plain π0.5 succeeded on 4 (official run), 6 (seed 7), 1 (seed 8) and 11 (seed 9). Two things change with the seed:
  - **The flow-matching start noise.**
  - **The fixtures (wooden cabinet and stove)**, found on 2026-10-20 while building experiment 2:
    - LIBERO places fixtures by editing the MuJoCo model on every reset (`bddl_base_domain._reset_internal`), so the saved initial state does not include them. Only the movable objects and the robot come from the state.
    - Our simulator reseeds before each reset. So every episode of a run shares one fixture placement, and seeds 7, 8 and 9 each place the cabinet and stove differently, by at most 2 cm and 3.4°.
    - The published openpi client seeds once per task, so its fixture placement changes from episode to episode.
  - The 1-vs-11 gap mixes both effects. Either way, many scenes sit on the edge, where small random differences decide the outcome. This is why the noise lever works, and why one try per scene gives noisy success rates.
- **Retraining** (`runs/ft-spatial1-lora-all-b`): the all-expert adapter on all 197 successes (188 for training; scenes 27–29 held out), learning rate 2e-4, 4,000 steps, 2.6 h. Held-out loss 0.074 → 0.061 by step 2,000, then flat (0.063 at step 4,000).
- **Evaluation** (`runs/ft-spatial1-lora-all-b-eval-report.md`): the same paired protocol. The test noise comes from the official run's seeds, so it differs from every noise sequence used in training.

All three distillation runs on the same paired seeds (rescued / broken in brackets):

| Run | Training data | Trained scenes (24) | Never-seen scenes 30–49 (20) | All 50 |
|---|---|---:|---:|---:|
| Plain π0.5 | – | 4/24 | 5/20 | 9/50 |
| 1b: LoRA q/v, r = 32 | 71 successes, 1 noise sequence per scene | 3/24 (2/3) | 1/20 (1/5) | 6/50 (5/8) |
| A: LoRA all layers, r = 64 | same 71 | 6/24 (4/2) | 4/20 (2/3) | 12/50 (8/5) |
| **B: LoRA all layers, r = 64** | **188 successes, 3 noise sequences per scene** | **12/24 (8/0)** | 3/20 (2/4) | **17/50 (12/4)** |

- **Forgetting:** none. Neighbouring tasks 0 and 2 and the original task stay at 10/10.
- **Paired sign tests:**
  - Trained scenes: 8 rescued, 0 broken, p = 0.008.
  - Never-seen scenes: 2 vs 4, p = 0.69.
  - All 50: 12 vs 4, p = 0.08.

Reading:

- **What worked:** with varied data, the weights did learn the solutions. On the 24 scenes it was trained on, the updated model succeeds under fresh noise it never saw, three times as often as before, and it broke none.
- **Why the earlier runs failed:** the single-noise-sequence data was the bottleneck, not capacity. Run A, with the same 71 successes, moved little.
- **What is missing:** this skill is tied to the 24 starting layouts. New layouts (scenes 30–49) did not improve. So 1b's result does not answer the generalization question. Experiment 2's idea (many more distinct, slightly modified scenes) is what the data now lacks.

**Option C, train the whole action expert** (`full_expert_queue.py`, queued after option B's evaluation; log `full-expert-queue.log`):

- **Why:** LoRA changes at most 28 M of the expert's numbers. The expert stores 691 M parameters, but 263 M of them are a text-output head that π0.5 never uses for actions. That leaves about 430 M working parameters: attention 85 M, MLP 227 M, the time-conditioned norm layers 116 M, and the action/time projections 2 M.
- **Fitting it in 16 GB** (`finetune_expert.py --mode full-expert`):
  - Adafactor without momentum, which keeps only a row and a column average per weight matrix instead of Adam's two full copies.
  - A 32-bit master copy of every 16-bit weight, so small updates are not rounded away.
  - Each weight is updated inside the backward pass as soon as its gradient is ready, so the full set of gradients never sits in memory.
  - A CPU check on a small checkpointed network gave updates identical to the ordinary optimizer step (`test_fused_step.py`).
- **Run:**
  - A 30-step smoke test (GPU memory, saving), then a load test in the policy server.
  - Then 4,000 steps on the same 197 successes: learning rate 2.5e-5 (openpi's full fine-tuning rate), 200 warmup steps.
  - Then the same paired evaluation (`runs/ft-spatial1-full-b-eval-report.md`).
- **Checks before the run:** the 30-step smoke test trained 430,098,464 parameters at a 12.56 GiB peak, with loss 0.35 → 0.23. The policy server then loaded all 208 expert tensors. Training started at 13:46, at 2.3 s per step, the same speed as LoRA.
- **Training:** 4,000 steps, 2.6 h, 12.56 GiB peak throughout. Held-out loss 0.069 at step 500, then 0.055–0.060 from step 2,000 (LoRA B: 0.061–0.063).
- **Evaluation** (`runs/ft-spatial1-full-b-eval-report.md`): the same paired protocol, seeds and test noise as every run above.

| Run (same 188 training successes) | Trained scenes (24) | Never-seen scenes 30–49 (20) | All 50 |
|---|---:|---:|---:|
| Plain π0.5 | 4/24 | 5/20 | 9/50 |
| B: LoRA all layers, r = 64 (28 M parameters) | 12/24 (8/0) | 3/20 (2/4) | 17/50 (12/4) |
| **C: full action expert (430 M parameters)** | **13/24 (9/0)** | **11/20 (7/1)** | **25/50 (17/1)** |

- **Paired sign tests against plain π0.5:**
  - Trained scenes: 9 rescued, 0 broken, p = 0.004.
  - Never-seen scenes: 7 vs 1, p = 0.07.
  - All 50: 17 vs 1, p = 0.0001.
- **Against LoRA B on the same episodes:**
  - Never-seen scenes: full training wins 8–0, p = 0.008.
  - All 50: 15 vs 7, p = 0.13.
- **Forgetting:** none. Neighbouring tasks 0 and 2 and the original task stay at 10/10.

Reading:

- **Capacity mattered once the data was varied.** Training all 430 M working weights of the expert carries the DYCORS solutions over to layouts it never saw, where the 28 M-parameter LoRA did not. Option A's conclusion, that capacity is not the bottleneck, held only for the narrow single-noise-sequence data.
- **The whole loop on this task:**
  - Per-scene DYCORS found successes: 3,082 tries over three noise sequences, about 6 h.
  - 2.6 h of training followed.
  - The model then succeeds on half the official scenes without any steering at test time: 9/50 → 25/50, an 18% → 50% success rate.
- **Limits:**
  - This is one task.
  - The generalization evidence rests on 20 never-seen scenes (p = 0.07 against plain π0.5).
  - Experiment 2's 100 untouched fresh layouts will measure it more precisely.
  - Published LIBERO-PRO numbers are suite averages, such as QuoVLA's 36.0% Position average with retrained π0.5. So this per-task result is not yet a SOTA comparison.
- **Morning method:** experiment 2's retraining uses full training (`exp2_queue.py --mode full-expert --lr 2.5e-5`).

### Experiment 2: many more starting layouts (night of 2026-10-20)

**Why it is needed:** option B learned its 24 training layouts but did not transfer to scenes 30–49. `scene_layouts.py` shows how small that gap is:

- **How close the scenes are:** all 50 official scenes are one arrangement. Each movable object jitters inside its 2 cm BDDL region (spread about 3 cm after placement), with no rotation. The median distance from a scene to its nearest other official scene is 1.4 cm, measured as the largest object displacement.
- **No pose cue:** successes and failures of plain π0.5 differ by at most 0.6 cm in any object's mean position.

So the update memorized layouts rather than learning the skill. More distinct layouts are what the data lacks, which is the user's experiment 2 idea of slightly modified scenes.

**New layouts** (`make_fresh_scenes.py`):

- **Source:** 400 layouts from the task's own placement sampler, the same one that produced the official scenes. Saved in `scenes/libero_spatial_swap-1-fresh.npz`.
- **Checks:**
  - The state size matches the official states (92).
  - Movable objects reload exactly.
  - Fixtures come from the seeded reset, as for the official scenes in our protocol.
  - A fresh layout's nearest official scene is 1.42 cm away (median), the same as official-to-official (1.41 cm). Its nearest test scene (30–49) is 1.59 cm away.
- **Ids and plumbing:** fresh scene k has id 1000 + k. `steer_sim.py` loads it from the scene file, and `scene_dycors.py` takes `--scene-file` and `--window`. The official scenes are untouched.

**Night plan** (`plans/fresh-plan.json`; `chain_after.py` starts the supervisor when the full-expert queue exits; deadline 2026-10-21 04:30):

1. `runs/scene-plain-spatial1-fresh-test`: plain π0.5, one try on each of 100 fresh **test** layouts (1300–1399). These are never searched or trained on.
2. `runs/scene-dycors-spatial1-fresh`: per-scene DYCORS on fresh **training** layouts 1000–1299. 8 noise knobs, stop at 2 successes or 50 tries, 16 scenes in flight so a deadline stop leaves finished scenes.

**Replaced at 16:50 by the suite-level run below.**

- **Why:** full-expert training (option C) already transferred to never-seen scenes on task 1, so by the user's own criterion the single-task experiment 2 was no longer needed. The open item was a suite-level, SOTA-comparable number.
- **What was kept:**
  - Stage 1, plain π0.5 on the 100 fresh test layouts of task 1, finished first.
  - Stage 2 ran only until the switch; its task-1 successes join the suite's training data.
- `exp2_queue.py` stays ready for a single-task rerun.

### Suite-level search-then-distill on LIBERO-PRO Position (night of 2026-10-20)

**Goal:** a number for the whole Position benchmark (40 tasks × 50 official scenes, the published protocol), comparable with the published table in §4c and paired episode by episode with plain π0.5 on the same seeds (`runs/pro-position-official`, 28.7%).

**No test leakage:**

- Search and training use only fresh layouts from each task's own placement sampler (`make_fresh_scenes.py`, 40 per task; spatial task 1 uses layouts 1100–1139 of its 400).
- For every task, the fresh layouts sit as close to the official scenes as the official scenes sit to each other.
- The 50 official scenes are the test set and are never searched or trained on.
- This differs from the published models, which are zero-shot: the method learns from simulator reward on the benchmark's tasks. It belongs with reward-trained VLAs.

**Night search** (`plans/suite-plan.json`, 40 stages, `night_supervisor.py`, deadline 2026-10-21 01:15):

- **Budget by expected value**, using plain π0.5's official per-task score:
  - **Anchors** (≥ 45/50, 7 tasks): 10 layouts, at most 3 tries each. Cheap successes that keep these tasks in the training mix so they are not forgotten.
  - **Partial tasks** (1–44/50, 13 tasks): 40 layouts, stop at 2 successes or 15 tries per layout, at most 180 tries per task (140 for Long).
  - **Zero tasks** (0/50, 20 tasks): 40 layouts, give up after 40 tries without a success (32 for Long), at most 120 tries. The noise lever may not reach a behaviour the model never produces.
- **New `scene_dycors.py` options:** `--max-tries`, `--give-up-after`.
- **Five Spatial tasks left out of the search** (3, 4, 6, 7, 9):
  - For these tasks the task's own sampler puts some objects 18–41 cm from where LIBERO-PRO's official scenes have them: the distractor bowl (`akita_black_bowl_2`), and in task 4 also the target bowl.
  - LIBERO-PRO evidently placed them outside the task file's placement regions, so these layouts would teach the wrong arrangement.
  - The tasks are still evaluated. That leaves 35 search stages.
- **Pre-run check** (16:53–16:55, temporary server):
  - An anchor task stopped at its try cap with 2 successes.
  - A 0/50 task gave up after 2 tries.
  - A Long task loaded fresh layouts and succeeded twice.
- **Launched 16:55:**
  - Supervisor pid 35884, log `night-status.json`.
  - `suite_queue.py` pid 43736, waiting on it.
- **Experiment 2's stage 1 result** (the baseline for the generalization check): plain π0.5 succeeded on 27/100 untouched fresh layouts of task 1.

**Morning** (`suite_queue.py`, waits for the supervisor; log `suite-queue.log`):

1. **Train:** full action-expert training on every fresh-layout success. The frame stride is chosen to keep images under 13 GB of RAM.
2. **Evaluate:** `official_protocol.py` on all 2,000 official episodes with the updated weights, about 4 h.
3. **Generalization check:** one try on task 1's 100 untouched fresh test layouts, paired with stage 1 above.
4. **Report** (`runs/ft-pro-position-full-report.md`):
   - per suite and per task, plain vs updated, rescued / broken, and sign tests;
   - the published rows;
   - our row, labelled as reward-trained.

### Suite-level result (completed 2026-10-21 06:40; `runs/ft-pro-position-full-report.md`)

**Training** (`runs/ft-pro-position-full`):
- **Data:** 495 successful episodes from 18 tasks, found only on fresh layouts; 5 more held out for validation.
- **Run:** full action-expert training, 4,000 steps, 2.6 h, 12.56 GiB peak. Loss 0.315 → 0.072, held-out 0.073.
- **Test:** the published protocol on all 2,000 official episodes, on the same seeds as the plain run, with no steering at test time.

| Suite | Plain π0.5 | Trained | Rescued / broken | Sign test p |
|---|---:|---:|---:|---:|
| Spatial | 249/500 | 257/500 | 38 / 30 | 0.40 |
| Object | 103/500 | **156/500** | 63 / 10 | < 0.0001 |
| Goal | 181/500 | 175/500 | 16 / 22 | 0.42 |
| Long | 42/500 | 47/500 | 16 / 11 | 0.44 |
| **All 40 tasks** | 575/2000 (28.8%) | **635/2000 (31.8%)** | **133 / 73** | **0.00004** |

By kind of task, paired on the same episodes:

| Tasks | Episodes | Plain → trained | Rescued / broken | p |
|---|---:|---:|---:|---:|
| Partial tasks with training data (10) | 500 | 187 → 237 (+10.0 points) | 95 / 45 | 0.00003 |
| Partial, no success found in the search (Object 9) | 50 | 1 → 7 | 7 / 1 | 0.07 |
| Left out of the search, layout mismatch (5 Spatial) | 250 | 45 → 56 (+4.4 points) | 25 / 14 | 0.11 |
| Near-perfect anchors (7) | 350 | 342 → 335 (−2.0 points) | 6 / 13 | 0.17 |
| 0/50 tasks (18) | 850 | 0 → 0 | 0 / 0 | – |

Against the published models (Position %):

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| π0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (retrained π0.5) | 40 | 26 | 57 | 21 | 36.0 |
| π0.5 official weights, our stack | 49.8 | 20.6 | 36.2 | 8.4 | 28.8 |
| **π0.5 + search-then-distill, round 1 (ours, reward-trained)** | 51.4 | **31.2** | 35.0 | 9.4 | **31.8** |

**Old memory against the new algorithm** (same official weights, the same 400 test episodes: 20 tasks, states 20–39):

| Method | Change against its plain run |
|---|---:|
| Test-time outcome-RBF memory, DYCORS-chosen x | −1.0 points |
| Test-time outcome-RBF memory, random-chosen x | +2.8 points |
| **Search-then-distill** | **+4.5 points** (37 rescued / 19 broken, p = 0.022) |

**Spatial task 1, 100 untouched fresh layouts:** plain 27, trained 30 (21 rescued / 18 broken, p = 0.75).

Reading:

1. **One round raises the whole benchmark.** The average goes from 28.8% to 31.8% (p = 0.00004), with no steering at test time and no official scene used for training.
   - It is above published π0.5 (20.8%) and below QuoVLA (36.0%). Our π0.5 baseline is already 8 points above the published one, mostly on Spatial.
   - The comparison belongs with reward-trained models: the method learns from simulator reward on the benchmark's tasks.
2. **The gain lands where the search found data.**
   - Partial tasks with training data: +10 points.
   - Object suite: +10.6 points, above QuoVLA's Object score (31.2 against 26).
   - Tasks at 0/50 produced no data and stayed at 0.
3. **Some transfer to tasks with no data of their own.**
   - The 5 Spatial tasks left out of the search: +4.4 points (Spatial 4: 29 → 37).
   - Object 9: 1 → 7.
   - These are not significant one by one.
4. **Costs:**
   - The near-perfect anchors slipped by 2 points (not significant).
   - Goal 9 dropped from 7 to 1: its 11 training successes came from only 6 layouts, and plain π0.5 solved none of its 17 tried layouts, so its data is narrow.
   - Spatial 1 gained much less than in the single-task run (11/50 against 25/50, and 27 → 30 on fresh layouts). It had a quarter of the data (47 successes against 188) and shares the model with 17 other tasks.
5. **Item 2 of the goal:** on identical weights and episodes, the new algorithm beats both variants of the test-time outcome memory (+4.5 against −1.0 / +2.8 points).

### Long DYCORS on scenes where every short try failed (queued 2026-10-20 23:02)

**Question (the user's):** do the 0/50 tasks fail because tonight's search is short, or because the noise lever cannot reach success there?

**Earlier evidence:** the long runs of experiment 1a (200 tries per scene) showed two problems:
- σ hit its floor by try 50–66 and was never reset.
- Below d + 1 points the RBF had no linear tail.

This run fixes both: full DYCORS with a space-filling design and restarts.

**Method** (`long_dycors.py`):
- **Design:** a symmetric Latin hypercube of 2(d + 1) = 18 points. Restart 0 also starts with x = 0, plain π0.5. The cubic RBF's linear tail is therefore well-posed from the first fit.
- **DYCORS proposals:**
  - 800 candidates around the restart's best point;
  - each knob perturbed with probability φ(n) = max(1 − ln(n − n₀ + 1) / ln(N − n₀), 1/8);
  - weights cycling 0.3 / 0.5 / 0.8 / 0.95;
  - σ starts at 0.2 of the box width, doubles after 3 improvements and halves after 8 failures.
- **Restart** when σ reaches its minimum (6 halvings): a new design, a fresh surrogate and a fresh step size.
- **Stop** at 3 successes or 1,000 evaluations per scene.
- **Same objective** as tonight's short search: the same base noise and the same score. Each scene's x = 0 try reproduced tonight's short-search try exactly (same first frame, steps and outcome).
- **Parallel rounds:** one policy query takes about 0.7 s, so 1,000 sequential episodes would take about 15 h per scene. Each round instead evaluates 8 points spread over the scenes, kept apart by the distance criterion (parallel DYCORS). The step-size counters advance once per evaluation.
- **Tests** (`test_long_dycors.py`, CPU, synthetic objectives):
  - the design is Latin and symmetric;
  - an unsolvable scene uses exactly its budget with 4 restarts, each opening with its own 18-point design;
  - a crash followed by a resume reproduces the uninterrupted run exactly.
- **Live check:** 2 rounds on 2 simulators against the plain server.

**Scenes:** from tasks at 0/50 where tonight's short search found nothing; ranked by best partial score.

| Stage | Scene | Short-search best | Role |
|---|---|---|---|
| A | Object 4, scene 1001 (ketchup → basket) | 12 cm short | closest miss on a 0/50 task |
| A | Goal 2, scene 1000 (wine bottle on top of cabinet) | 28 cm short, no progress | hopeless control |
| B | Long 0, scene 1000 (soup + tomato sauce → basket) | one of two items placed | half done |

- Goal 0 (open the middle drawer) is left out: a drawer goal has no distance, so every failure scores 0.3 and the surrogate gets no signal.

**Rescheduled at 23:30 (user-directed): PC2 runs it during training.**
- The morning suite queue was relaunched without `--pc2-suites`, so this PC tests all four suites itself (report about 06:45).
- `long_dycors_queue.py` was stopped.
- The test now has one stage per scene (`plans/long-dycors-scenes.json`):
  1. Object 4, scene 1001;
  2. Goal 2, scene 1000;
  3. Long 0, scene 1000.
- `long_dycors_pc2.py` runs the stages on PC2 from the front once `pc2_coordinator.py` releases PC2. It copies `long_dycors.py` and the plan to PC2 (SHA-256 checked; every other file was already identical) and copies each finished scene back into `runs/<stage>/`.
- `long_dycors_pc1.py` waits for the suite queue to exit, then:
  - takes the last stage PC2 has not claimed;
  - or, if PC2 has started all three, splits the running scene. It writes `stop_after.json` on PC2 so that run ends at half of its remaining budget, and runs the other half here as a second, independent restart stream (`--stream 1`).
- Claims are marker files created atomically in `runs/long-dycors-claims/`.
- The CPU test covers the stop file (a run capped at 50 evaluations) and stream 1 (its own design, no x = 0).

**Original queue (replaced):**
- `long_dycors_queue.py` (pid 32280, log `long-dycors-queue.log`) waits until the morning suite queue has exited and the GPU has been idle for 10 minutes.
- It then runs `night_supervisor.py` on `plans/long-dycors-plan.json` (deadline 2026-10-21 22:00).
- Expected about 4 h for stage A (2,000 evaluations) and 3–4 h for stage B (1,000 Long evaluations).
- Reports: `runs/long-dycors-a/report.md` and `runs/long-dycors-b/report.md`.

**Long DYCORS results** (completed 2026-10-21 07:29; reports in `runs/long-dycors-<scene>/report.md`):

| Scene (task at 0/50 for plain π0.5) | Evaluations | Restarts | Successes | Best | What happened |
|---|---:|---:|---|---:|---|
| Object 4, scene 1001 (ketchup → basket) | 551 | 6 | **3, at evaluations 519, 522, 546** | 1.0 | **Solved.** Restarts 0–5 (66–90 evaluations each) all stalled at a best score near 0.1 (5–10 cm short); the 7th restart found the success region. PC2, 79 min. |
| Goal 2, scene 1000 (wine bottle on top of cabinet) | 1,000 | 14 | none | 0.02 | No progress at any point; the bottle never got closer than 21.5 cm. PC2, 154 min. |
| Long 0, scene 1000 (soup + tomato sauce → basket) | 1,000 (872 on PC2 + 128 on this PC as stream 1) | 13 + 1 | none | 0.25 | The first item went into the basket in 556 of the 1,000 tries. The second item never did, though it ended as close as 2.6 cm. PC2 236 min; the split saved about 25 minutes. |

Reading:

- **One of three 0/50 scenes was reachable.** The noise knobs can reach success on some scenes of 0/50 tasks, given a long search with restarts.
  - The short search (40 tries) and a single long run without restarts would both have missed Object 4: its success region was found only on the 7th independent restart, after about 500 evaluations.
- **Two kinds of failure:**
  - **No progress** (Goal 2): the behaviour is outside what π0.5 produces here.
  - **A missing second step** (Long 0): the first half succeeds more than half the time, but the model never starts on the second item.
- **For round 2:** long searches are worth running on 0/50 tasks whose short probe got close (Object 4 was 12 cm short). Tasks with no progress at all (most of Goal's 0/50 tasks were 27–37 cm short) are unlikely to repay 1,000 evaluations.
- **Not yet tested:** random search on the same scenes and budget, to separate DYCORS's contribution from 1,000 random tries.

### Round 2 and the random-search control (started 2026-10-21 07:43)

**Why now:** round 1 gave 31.8%, below QuoVLA's 36.0%. The user had asked whether to iterate toward a higher benchmark, both PCs were idle, and the user was asleep. Round 2 was started without waiting for the reply, and is stoppable.

**Round 2** (`plans/round2-plan.json`, 35 stages, deadline 16:30):
- **Search:** the same search as round 1, but with three changes:
  - the policy is the round-1 model (`serve_policy_round1.py`: official π0.5 plus the `runs/ft-pro-position-full` expert; the server confirms 208 tensors loaded);
  - the layouts are new (ids 1040+, Spatial 1: 1140+; each task's file extended to 100 layouts, first 40 unchanged);
  - there is more budget for partial tasks: 60 layouts, at most 300 tries (Long 240).
- **Budget split:** taken from round 1's own search on fresh layouts, never from benchmark scores:
  - 8 anchors (first try succeeded on at least 80% of layouts);
  - 10 partial tasks;
  - 17 tasks with no success yet, which get a probe.
- In round 2's stage reports, "plain pi0.5" (the x = 0 try) means the round-1 model.
- **Who runs what:** this PC works forward through the plan. PC2 joins from the end (`pc2_coordinator.py`, via `run_after.py`) once the control is done.
- **Then** (`suite_queue.py --output runs/ft-pro-position-r2 --steps 6000 --pc2-suites libero_10_swap libero_goal_swap`):
  - retrain the action expert from the official weights on all successes of both rounds, plus the 3 long-DYCORS successes on Object 4 (`runs/suite-r2-object-4-long`);
  - run the same paired 2,000-episode test, with PC2 taking Long and Goal;
  - report: `runs/ft-pro-position-r2-report.md`.
- **Expected:** search ends about 12:30, training about 16:30, report about 19:00.

**PC2 during round-2 training (user's idea, queued 10:22):**
- `pc2_window.py` waits for round 2's search to release PC2.
- It then runs long DYCORS with the round-1 model on PC2 (`plans/long-dycors-r2-plan.json`). Scenes are close misses on tasks at or near 0/50, ranked by distance on single-goal steps:
  1. Object 9, scene 1007 (1.7 cm short);
  2. Goal 5, scene 1003 (one success in round 1);
  3. Long 6, scene 1002 (first half done, second item 2.4 cm short);
  4. Object 9, scene 1004.
- It stops them when round-2 training is 150 steps from its end, so PC2 is free for its share of the test. Partial runs are copied back and resumable.
- Not used: drawer goals (Goal 0, the second half of Long 3), whose failures all score the same.
- **Curriculum, set by the user at 10:30:** the scene order is rebuilt by `make_long_plan.py` when PC2 frees up, from the newest search data.
  - **First, tasks the round-1 model solves rarely but not never** (1–10 of 50 on the official test), easier first: Object 9 (7/50), then Goal 9 (1/50).
  - **Then tasks at 0/50.** Layouts where plain π0.5 already succeeded once come first: Goal 5 scene 1003, Object 4 scene 1001. After them, the smallest remaining distance on the unfinished step: Long 6, Long 0, Long 4 (2–3 cm), and so on.
  - One scene per task: the closest layout the current model has not solved.
  - Scores are not compared across tasks: a two-item task scores 0.25 for half the goal even when the second item is far.
  - **Caveat for the paper:** ordering by official ratios uses test results to decide where search effort goes. No test scene is searched or trained on.
- **Never benchmark scenes (the user's reminder, 10:31):**
  - `long_dycors.py` refuses any scene id below 1000 (the official scenes) unless `--allow-official` is passed.
  - `make_long_plan.py` only considers fresh layouts and skips Spatial 1's held-out layouts 1300–1399.
  - The training data has always come only from runs whose scene ids are fresh (`runs/suite-*`), never from the official-scene runs of experiment 1a (`runs/scene-dycors-spatial1*`).

**Random-search control** (`plans/long-random-plan.json`, PC2, from 07:45): Object 4 scene 1001 with plain π0.5, uniform random x after x = 0, up to 1,000 evaluations, stopping at 3 successes. Compared with long DYCORS's 551 evaluations (success on its 7th restart). `long_dycors.py --method random`, tested in `test_long_dycors.py`.

**Control result** (09:58, `runs/long-random-object-4-1001/report.md`):

| Search on Object 4, scene 1001 (plain π0.5) | Evaluations | Successes | Best score | Closest miss |
|---|---:|---:|---:|---:|
| Random x (control) | 1,000 | none | 0.097 | 9.1 cm |
| DYCORS with Latin hypercube start and restarts | 551 | **3, at evaluations 519, 522, 546** | 1.0 | – |

On this scene, the optimizer, not the number of tries, found the success: random search got no closer than 9 cm in nearly twice the budget. This is one scene. A broader comparison would repeat it on several scenes, for example the round-1 suite scenes where DYCORS's first success came late.

### Round-2 result (completed 2026-10-21 20:48; `runs/ft-pro-position-r2-report.md`)

**Training:**
- **Data:** 1,393 successful episodes from both rounds, plus the 3 Object 4 long-DYCORS successes, all on fresh layouts.
- **Setup:** full action-expert training from the official weights, 6,000 steps, 4.0 h. Images were kept every 9th control step (round 1: every 4th), to fit 13 GB of RAM.
- **Losses:** train 0.067, held-out 0.079.

**Test:**
- The published protocol on all 2,000 official episodes, with the same seeds as plain π0.5 and round 1.
- This PC ran Spatial, Object and 352 Goal episodes; PC2 ran Long and the other 148 Goal episodes (`balance_eval.py`).
- No steering at test time.

| Suite | Plain π0.5 | Round 1 | **Round 2** | Round 2 vs plain (rescued / broken) | Round 2 vs round 1 (rescued / broken) |
|---|---:|---:|---:|---:|---:|
| Spatial | 249 | 257 | 251 | 35 / 33 | 33 / 39 |
| Object | 103 | 156 | **198** | 102 / 7 | **57 / 15** (p = 7e-7) |
| Goal | 181 | 175 | 176 | 22 / 27 | 19 / 18 |
| Long | 42 | 47 | **56** | 21 / 7 (p = 0.013) | 19 / 10 |
| **All 40 tasks** | 575 (28.8%) | 635 (31.8%) | **681 (34.0%)** | **180 / 74 (p = 2e-11)** | **128 / 82 (p = 0.002)** |

Against the published models (Position %):

| Model | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| π0.5 (published) | 20 | 17 | 38 | 8 | 20.8 |
| QuoVLA (retrained π0.5) | 40 | 26 | 57 | 21 | **36.0** |
| π0.5 official weights, our stack | 49.8 | 20.6 | 36.2 | 8.4 | 28.8 |
| Ours, round 1 | 51.4 | 31.2 | 35.0 | 9.4 | 31.8 |
| **Ours, round 2 (reward-trained)** | 50.2 | **39.6** | 35.2 | 11.2 | **34.0** |

**Largest task changes from round 1 to round 2:**
- **Object 6:** 12 → **45**.
- **Long 5:** 24 → 34.
- **Object 0:** 35 → 43.
- **Spatial 1:** 11 → 18 (123 training successes against 47).
- **Goal 9:** 1 → 6. Round 1's drop reversed with 32 successes from 19 layouts.
- **Object 9:** 7 → 11. The task that opened up in round 2's search.
- **Long 2:** 0 → 2, a 0/50 task with no training data of its own.
- **Losses:** the two left-out Spatial tasks that had gained by transfer in round 1 fell back. Spatial 7 went 19 → 7 (plain 16) and Spatial 4 went 37 → 30 (plain 29).

**Old memory against the new algorithm** (same weights, the same 400 episodes): outcome memory −1.0 / +2.8 points; search-then-distill **+10.0 points** (56 rescued / 16 broken, p = 2e-6).

**Spatial task 1, 100 untouched fresh layouts:** plain 27, round 1 30, round 2 35 (21 rescued / 13 broken against plain, p = 0.23).

Reading:

1. **Iterating works.** Round 2 adds 2.3 points over round 1 (p = 0.002), and the gain lands where the new search found more data: Object (+8.4 points) and Long (+1.8). The benchmark now stands at 34.0%, 2 points below QuoVLA's 36.0%.
2. **The remaining gap is in Goal and Long.**
   - Goal is at 35.2 against QuoVLA's 57; Long is at 11.2 against 21.
   - Goal's tasks at 0/50 (0, 2, 4, 6) and most Long ones produced no data in either round.
   - Long DYCORS found successes on a 0/50 task only for Goal 5 (2 successes at its 71st and 82nd evaluations, with the round-1 model). On Goal 2, 1,000 evaluations found nothing.
   - Closing the gap needs data on those tasks: longer searches where a try comes close, or a different lever where none does.
3. **Tasks without their own data drift.** Round 1's transfer gains on the left-out Spatial tasks did not hold in round 2. They need a matching layout generator (backlog S4) so they can be searched.
4. **Confounds for the round-to-round comparison:**
   - Round 2 had more data and also a coarser frame stride (9 against 4).
   - It also had a larger search budget per partial task.
   - Backlog T1–T4 separate these.
5. **Frontier check (added 2026-10-21, late).** QuoVLA's 36.0% is the best method paper, not the best single policy. RLinf's public LIBERO-130 full-shot SFT π0.5 (`RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT` on Hugging Face) scores a 48.3% Position average as measured in Harness VLA (next section). Round 2 is therefore about 14 points behind the strongest single policy we know. Systems with a planner score higher still: Harness VLA's Position cells average about 80%.

### Closest prior work: Harness VLA (arXiv 2607.08448, v5 Sep 2026)

An LLM coding agent (Claude Code or Codex) plans over RGB-D observations with hand-built analytic primitives (move-to, rotate, set-gripper) and calls the frozen VLA only for contact-rich phases.

- **Memory:** task-specific memory stores successful command traces from one bootstrapping seed per task; global memory stores success rules and failure models.
- **Base checkpoint:** RLinf's π0.5 fine-tuned on LIBERO-130. This checkpoint alone scores 50.0% on LIBERO-PRO (Position average 48.3%, Task 51.8%), against 11.0% for the published LIBERO-40 π0.5.
- **Results (Table 3, 100 trials per cell):** 82.4% overall with Claude Code, 72.1% with Codex. Position: Spatial 80, Object 90, Goal 87, Long 62. Zero-shot without memory on Goal: Position 31%, Task 79%.

Relation to this study: Harness VLA is far stronger on LIBERO-PRO, using an LLM planner, depth perception, motion primitives and a stronger checkpoint. Ours uses none of these: it only re-samples the frozen policy's own noise, chosen by an outcome memory and DYCORS, with 20 tries per task. The two are complementary. Our 24 never-solved tasks need exactly what Harness VLA adds: re-staging the robot so the VLA starts its contact phase in a familiar configuration.

A natural next lever for the DYCORS outcome memory is therefore continuous primitive arguments, such as the staging pose and approach offset where the VLA is invoked, chosen by surrogate optimization instead of LLM re-grounding.

## 5. Monitor, stop, resume

- Progress: `night-status.json` (supervisor), `runs/<stage>/status.json`, `<stage>.log`.
- The supervisor (`night_supervisor.py`) restarts the policy server and resumes a stage after any crash, holds a Windows wake request while it runs, and stops at the 10:30 deadline. Stop it any time by ending its Python process; rerunning the same command resumes from `episodes.jsonl`.

```powershell
.\.venv-sim\Scripts\python.exe -u night_supervisor.py --plan plans/night-plan.json --deadline 2026-10-19T10:30
.\.venv-sim\Scripts\python.exe report_steer_study.py runs/pro-position-noise
```

## 6. Files

| File | Role |
|---|---|
| `steer_sim.py` | LIBERO / LIBERO-PRO / LIBERO-Plus workers, task-affine batching, goal-progress labels |
| `steer_episodes.py` | batched episodes under a decision; levers; noise mixing; context probe |
| `steer_memory.py` | response surface, per-task DYCORS, pessimistic exploit, context encoder |
| `steer_study.py` | registered adapt/test protocol, resumable |
| `serve_policy_steer.py` | same frozen π0.5, optionally accepts the start noise |
| `steer_baseline.py`, `steer_lever_test.py`, `steer_probe.py` | base profile, lever diagnostic, lever probe |
| `test_steer_memory.py` | synthetic checks (interpolation, do-no-harm gate, DYCORS vs random) |
| `serve_policy_official.py`, `make_official_checkpoint.py`, `official_protocol.py` | PI's official weights, their checkpoint, the published evaluation protocol |
| `scene_dycors.py` | per-scene DYCORS with full data capture; official or fresh scenes (`--scene-file`, `--window`) |
| `finetune_expert.py` | search-then-distill: LoRA (`--targets qv / all-expert`) or full action-expert training (`--mode full-expert`), `--frame-stride` |
| `test_fused_step.py` | CPU check that the in-backward Adafactor update equals the ordinary one |
| `eval_finetune.py` | paired evaluation of updated weights: 50 official scenes and forgetting checks |
| `full_expert_queue.py`, `exp2_queue.py` | GPU queues: smoke test, train, evaluate (option C; experiment 2's morning) |
| `scene_layouts.py`, `make_fresh_scenes.py` | layout spread of a task's scenes; fresh layouts from the task's own sampler |
| `long_dycors.py`, `long_dycors_pc2.py`, `long_dycors_pc1.py`, `test_long_dycors.py`, `plans/long-dycors-scenes.json` (`long_dycors_queue.py` and `plans/long-dycors-plan.json` were replaced) | long DYCORS (Latin hypercube start, restarts, 1,000 evaluations) on all-fail scenes; its queue and CPU checks |
| `suite_queue.py`, `plans/suite-plan.json` | suite-level search-then-distill: night search plan; morning train, 2,000-episode evaluation, report |

The original study's files (`rbf_memory.py`, `run_parallel_benchmark.py`, `benchmark_runtime.py`, …) are unchanged, so completed protocols keep matching their recorded hashes.

## 7. Limits to keep in mind

- Adaptation uses outcome-labeled attempts on the same tasks (different starting states). That is a different setting from the zero-shot numbers in the LIBERO-PRO table; the matched comparison is our own base arm on the same held-out states, and random-memory isolates what DYCORS adds.
- One seed, 10 held-out states per task, Windows stack; published numbers use 50 states and Linux.
- The noise lever can only select behaviors already in π0.5's distribution. Tasks it never solves under any noise (deterministic failures) need a different lever or retraining.

## 8. Backlog: deferred experiments (recorded 2026-10-21)

The user asked for these to be written down for later. Nothing here is queued.

### Training

**T1. Retrain from the original weights, or keep training the previous round's model?**
- **Round 2 as run:** the action expert is retrained from the official π0.5 weights on all successes from both rounds.
  - This avoids forgetting: round 2's data is skewed toward tasks the round-1 model already does well.
  - It avoids drift that builds up when a model trains on its own successes round after round. STaR and ReST-EM restart from the base model each round for this reason.
  - It keeps the round-to-round comparison about data only.
- **Comparison, three variants on the same data, steps, learning rate and test:**
  1. from the official weights, on round 1 + round 2 (as run);
  2. from the round-1 model, on round 1 + round 2 (warm start with replay; probably needs fewer steps);
  3. from the round-1 model, on round 2 only (shows how much forgetting replay prevents).
- **Measure:**
  - the paired 2,000-episode test;
  - separately, the anchors and the tasks with little round-2 data, where forgetting would show first;
  - training time per variant.
- **Cost:** about 4 h of training plus 2.5 h of testing per variant. Variants 2 and 3 may need fewer steps; record the steps used.

**T2. Balance the data across tasks.**
- Round 1 sampled training frames in proportion to how many successes each task produced.
  - Tasks with many easy successes dominated: Goal 1 and Goal 8 had 80 each.
  - Thin tasks suffered: Goal 9 (11 successes from 6 layouts) fell from 7 to 1 of 50, and Spatial 1 gained much less than in the single-task run.
- **Compare:** proportional sampling against sampling each task equally, with a cap on near-duplicate episodes from one layout.

**T3. How many training steps.**
- Round 1 used 4,000 steps (about 1.2 passes over the frames); round 2 uses 6,000.
- **Compare:** 2,000 / 4,000 / 8,000 steps on the same data, to see whether gains flatten or the anchors start to slip.

**T4. Keep fewer frames per episode.**
- Training keeps images every 4th control step (6th in round 2) to fit in RAM.
- **Check:** whether stride 2 versus stride 4 changes the result. It needs streaming the episodes from disk instead of holding them in memory.

### Search

**S1. DYCORS against random search on more scenes.**
- Done for one scene: Object 4, scene 1001. DYCORS found 3 successes in 551 tries; random search found none in 1,000.
- **Repeat on 5–10 scenes,** including round-1 suite scenes where DYCORS's first success came late, for a result fit for a paper.

**S2. Fix the per-scene surrogate below d + 1 points.**
- Remove the dummy context coordinate: 91% of the short searches' proposals used a constant-only tail, and the 11+-point system was singular.
- Try a ridge-penalized linear tail, or a kernel that needs no tail.
- Try 4 knobs instead of 8.

**S3. Long searches on the 0/50 tasks that came close.**
- Object 4's scene was solved after about 500 evaluations and 7 restarts.
- The candidates are the 0/50 tasks whose short probe got within about 15 cm.
- To make such a task trainable, it needs successes on several layouts, not one.

**S4. A fresh-layout generator for the 5 Spatial tasks left out.**
- LIBERO-PRO places a bowl 18–41 cm outside their task files' regions.
- **Fix:** sample those objects from the box the 50 official scenes span, so these tasks can be searched too.
