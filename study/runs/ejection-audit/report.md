# Ejection audit of every saved search success (Oct 21, 2026)

**Answer.** I replayed all 1,405 saved successes exactly in the simulator: the 1,397 training episodes in
`runs/suite-*` (rounds 1 and 2) plus the long-DYCORS runs. Each was replayed on the PC that recorded it.
Exactly **3 are won by a MuJoCo ejection**, all of the same kind: Goal 5, fresh layout 1003, where the plate is
pinned against the wine rack and pops into the goal region.

- **1 of them is training data:** `suite-goal-5/scene1003_attempt003`. It is round 1's only Goal 5 success, so it
  was trained on in round 1 and again in round 2.
- The other 2 are long-DYCORS tries 72 and 83 on PC2, which are not in any training set.
- **No round-1 gain rests on an exploit.** Goal 5 stayed at 0/50, and every task that improved has clean data.
- Round 2 trains on the same single Goal 5 exploit and on nothing else for Goal 5. So if the round-2 report
  (due ~21:00) shows Goal 5 above 0/50, check that gain first.
- **Recommendation: no filter-and-retrain for this.** The affected share is 1 episode in 1,397 (0.07%), on a task
  that showed no gain. Leave the file(s) out of the next training (`flagged.txt`, `--exclude`).
- **Before any further search, put the proposed filter in place.** On Goal 5 the optimizer found nothing else:
  all 3 Goal 5 successes ever found are this exploit, from 120 + 64 short-search tries and 881 long-DYCORS
  evaluations.
- **A speed rule catches ejections; a start-state nudge does not.** Nudging the start state of the replay
  ("knife-edge") breaks 20-35% of clean successes and misses the training-data exploit (section 8).

## 1. Method

- **Jobs.** `make_jobs.py` builds `jobs.jsonl`: 1,394 suite successes plus 11 long-DYCORS successes.
  `suite-r2-object-4-long`'s 3 files are byte-identical (SHA-256) to `long-dycors-object-4-1001`'s 3, so they
  were replayed once.
- **Replay.** `audit_replay.py` replays each file's recorded actions with `steer_sim.Slot`: seed 7, scene file
  `scenes/<suite>-<task>-fresh.npz`, scene index = scene - 1000. Two worker processes ran at below-normal
  priority, beside the running round-2 evaluation, and paused whenever free RAM fell below 3.5 GB.
- **What each replay logs.** At every 20 Hz control step: the position of every body in `env.obj_body_id`
  (objects and fixtures), the end-effector position, and each body's deepest penetration against the robot or
  anything else.
- **Rendering.** After frame 0, which the initial-observation hash needs, camera rendering was switched off.
  I checked that this leaves the physics bit-identical: the tracks of two Object 3 episodes rendered and
  unrendered are `np.array_equal`.
- **Speeds.** `analyze.py` takes finite differences per step. `summarize.py` applies the rules,
  `classify.py` sorts each event into a kind, `check_filter.py` runs the proposed filter, and `tables.py`
  builds the table in section 4.

### Replay faithfulness

| Recorded on | Successes | Replay here |
|---|---:|---|
| This PC | 1,377 | **1,376 exact**: initial-observation hash matches, proprio state identical at every step (deviation 0.0), success at the recorded step. The other one (`suite-r2-goal-7/scene1042_attempt000`) has identical state at every step and the same success step; only its frame-0 hash differed, and re-run on its own the hash matches (a first-frame artifact of my camera on/off switch). |
| PC2 | 28 | **28 exact when replayed on PC2 itself** (one simulator; `pc2/`). Replayed on this PC, frame 0 is pixel-identical, but the settled start state differs by up to ~1e-11 (the 10 settle steps run differently on the two CPUs; the session that started this audit traced this), so the rollouts drift after contact. Only 8 of the 28 stay frame-identical to the end on this PC. All results below use PC2's exact replays for these 28. |

## 2. Why the brief's literal rule cannot be used, and the rule used instead

The literal rule is: any object faster than 1.0 m/s, or faster than 3x the gripper. It flags **835 of 1,405**
successes, including all 49 + 92 Long-1 successes. **822 of those 835 are pure falls**: no body moves more than
0.6 m/s sideways or upward. An object released over the basket or stove falls straight down at up to 1.5 m/s,
because a 10 cm drop alone gives 1.4 m/s.

Measured over all 1,405 successes:

| Per-success maximum | p50 | p90 | p99 | max | > 0.6 m/s | > 1.0 m/s |
|---|---:|---:|---:|---:|---:|---:|
| Gripper speed | 0.24 | 0.27 | 0.29 | 0.30 | 0 | 0 |
| Any body, any direction | 0.44 | 1.21 | 1.48 | 10.2 | 523 | 223 |
| Any body, **horizontal** | 0.21 | 0.30 | 0.58 | 7.1 | 13 | 5 |
| Any body, **upward** | 0.22 | 0.24 | 0.25 | 6.6 | 6 | 3 |

**Refined rule** (used here and in the proposed filter):

- **Tier A, "ejection":** a body moves more than 1.0 m/s horizontally or more than 1.0 m/s upward. That is over
  3x the gripper's top speed.
- **Tier B, "warn":** a body moves more than 0.6 m/s horizontally and more than 3x the gripper's speed at that step.
- Falling straight down is exempt.

Every flagged episode was then checked by eye on the recorded frames (`inspect/*.png`, made with
`inspect_event.py`).

Calibration on the known cases:

- **Goal 5 tries 72 and 83:** plate 2.0-2.8 m/s sideways at step 64 with the gripper at 0.15-0.30 m/s, bowl
  thrown at 1.2-1.6 m/s, and up to 7 mm of finger-plate penetration.
- **Object 9 layout 1007:** juice at most 0.21 m/s while carried and at most 0.62 m/s falling into the basket.
  Clean.

## 3. Findings

### 3a. Success-making ejections (3, all Goal 5 layout 1003; "push the plate to the front of the stove")

| File | In training? | Event |
|---|---|---|
| `runs/suite-goal-5/successes/scene1003_attempt003.npz` (this PC, exact replay) | **Yes: round 1 (its only Goal 5 episode) and round 2** | Finger penetration into the plate grows to 5.6 mm. At step 64 the plate leaves at **3.23 m/s sideways** (gripper 0.14 m/s) and the bowl at 1.3 m/s; the plate lands in front of the stove and the episode is scored a success at step 67. See `inspect/goal5-round1-recorded.png`. |
| `runs/long-dycors-r1m-goal-5-1003/goal-5-1003/successes/scene1003_attempt082.npz` (PC2 try 83, exact replay on PC2) | No | Plate **2.02 m/s** at step 64 (gripper 0.30 m/s), bowl 1.22 m/s. The plate lands in front of the stove and the episode is scored a success at step 193 after small nudges (`inspect/goal5-try83-recorded.png`). |
| `runs/long-dycors-r1m-goal-5-1003/goal-5-1003/successes/scene1003_attempt071.npz` (PC2 try 72, exact replay on PC2) | No | Plate **2.78 m/s** at step 64 (gripper 0.15 m/s), bowl 1.55 m/s; the episode is scored a success at step 68. |

The same layout produced the same exploit under two policies: base π0.5 in the round-1 short search, and the
round-1 model in long DYCORS.

### 3b. Other flagged events (not success-making)

All of these are real physics or incidental glitches; none delivered the goal.

| File (training data unless noted) | Tier | Event, checked by eye |
|---|---|---|
| `suite-r2-long-1/scene1060_attempt010` | A | Cream cheese box squeezed between a fingertip and the tomato-sauce bottle pops **up at 1.44 m/s** (gripper 0.09 m/s, 8.4 mm penetration the next step) and lands 5 cm away. The robot then grasps it normally. A glitch, but not the cause of the success; the filter would reject this episode. |
| `suite-r2-long-1/scene1062_attempt002`, `scene1062_attempt003` | layout | **Broken fresh layout:** the orange juice (a distractor) is already 5 m away and flying at step 0. Layout 1062's initial state launches it during the 10 settle steps, before the policy acts. The task itself is done normally. |
| `suite-goal-1/scene1014_attempt001`, `scene1031_attempt003`; `suite-r2-goal-1/scene1052_attempt000`, `scene1070_attempt001` | B | Grasp slip: the bowl rim is squeezed (penetration growing to 4-5 mm), slips out sideways at 0.60-0.83 m/s, and falls; the robot re-grasps it. A mild form of the same mechanism, and the policy recovers. |
| `suite-r2-long-1/scene1068_attempt000` | B | The gripper knocks the milk (a distractor) at 0.10 m/s, and it slides at 0.80 m/s and tips over. |
| `suite-long-1/scene1010_attempt002`, `suite-r2-long-1/scene1062_attempt003` | B | A can dropped into the basket tips over on landing (0.67-0.75 m/s sideways right after a 0.9 m/s fall). |
| `suite-r2-goal-9/scene1062_attempt004` | B | The wine bottle is released above the rack while still pinched and squirts 6 cm sideways (0.61 m/s) onto the rack it was already over. |

No fixture (cabinet, stove, rack, basket base) moved in any success.

## 4. Counts per task and stage

Successes per stage, then how many each rule flags. "Filter" gives the proposed filter's verdict on the exact
replays. `long-dycors-object-4-1001`'s 3 successes are also round-2 training data, as `suite-r2-object-4-long`.

| Data | Suite | Task | Stage | Successes | (rec. on PC2) | Literal rule | Refined rule | Filter: ejection / warn / layout | Success-making ejections |
|---|---|---:|---|---:|---:|---:|---:|---|---:|
| long DYCORS | Goal | 5 | long-dycors-r1m-goal-5-1003 | 2 | 2 | 2 | 2 | 2 / 0 / 0 | 2 |
| long DYCORS | Goal | 9 | long-dycors-r1m-goal-9-1001 | 3 | 3 | 3 |  | 0 / 0 / 0 |  |
| long DYCORS | Object | 4 | long-dycors-object-4-1001 | 3 | 3 | 3 |  | 0 / 0 / 0 |  |
| long DYCORS | Object | 9 | long-dycors-r1m-object-9-1007 | 3 | 3 | 3 |  | 0 / 0 / 0 |  |
| round 1 (trained in rounds 1+2) | Goal | 1 | suite-goal-1 | 80 |  | 70 | 2 | 0 / 2 / 0 |  |
| round 1 | Goal | 3 | suite-goal-3 | 10 |  | 3 |  | 0 / 0 / 0 |  |
| round 1 | Goal | 5 | suite-goal-5 | 1 |  | 1 | 1 | 1 / 0 / 0 | 1 |
| round 1 | Goal | 7 | suite-goal-7 | 10 |  | 0 |  | 0 / 0 / 0 |  |
| round 1 | Goal | 8 | suite-goal-8 | 80 |  | 15 |  | 0 / 0 / 0 |  |
| round 1 | Goal | 9 | suite-goal-9 | 11 |  | 10 |  | 0 / 0 / 0 |  |
| round 1 | Long | 1 | suite-long-1 | 49 |  | 49 | 1 | 0 / 1 / 0 |  |
| round 1 | Long | 5 | suite-long-5 | 59 |  | 0 |  | 0 / 0 / 0 |  |
| round 1 | Object | 0 | suite-object-0 | 44 |  | 31 |  | 0 / 0 / 0 |  |
| round 1 | Object | 1 | suite-object-1 | 10 |  | 7 |  | 0 / 0 / 0 |  |
| round 1 | Object | 3 | suite-object-3 | 18 |  | 18 |  | 0 / 0 / 0 |  |
| round 1 | Object | 5 | suite-object-5 | 26 |  | 23 |  | 0 / 0 / 0 |  |
| round 1 | Object | 6 | suite-object-6 | 15 |  | 13 |  | 0 / 0 / 0 |  |
| round 1 | Spatial | 0 | suite-spatial-0 | 10 |  | 0 |  | 0 / 0 / 0 |  |
| round 1 | Spatial | 1 | suite-spatial-1 | 47 |  | 4 |  | 0 / 0 / 0 |  |
| round 1 | Spatial | 2 | suite-spatial-2 | 10 |  | 1 |  | 0 / 0 / 0 |  |
| round 1 | Spatial | 5 | suite-spatial-5 | 10 |  | 0 |  | 0 / 0 / 0 |  |
| round 1 | Spatial | 8 | suite-spatial-8 | 10 |  | 1 |  | 0 / 0 / 0 |  |
| round 2 (trained in round 2) | Goal | 1 | suite-r2-goal-1 | 120 |  | 112 | 2 | 0 / 2 / 0 |  |
| round 2 | Goal | 3 | suite-r2-goal-3 | 10 |  | 4 |  | 0 / 0 / 0 |  |
| round 2 | Goal | 7 | suite-r2-goal-7 | 10 |  | 0 |  | 0 / 0 / 0 |  |
| round 2 | Goal | 8 | suite-r2-goal-8 | 10 |  | 2 |  | 0 / 0 / 0 |  |
| round 2 | Goal | 9 | suite-r2-goal-9 | 21 |  | 17 | 1 | 0 / 1 / 0 |  |
| round 2 | Long | 1 | suite-r2-long-1 | 92 |  | 92 | 4 | 1 / 2 / 1 |  |
| round 2 | Long | 5 | suite-r2-long-5 | 99 |  | 0 |  | 0 / 0 / 0 |  |
| round 2 | Object | 0 | suite-r2-object-0 | 120 |  | 78 |  | 0 / 0 / 0 |  |
| round 2 | Object | 1 | suite-r2-object-1 | 10 |  | 6 |  | 0 / 0 / 0 |  |
| round 2 | Object | 3 | suite-r2-object-3 | 97 |  | 94 |  | 0 / 0 / 0 |  |
| round 2 | Object | 5 | suite-r2-object-5 | 108 |  | 76 |  | 0 / 0 / 0 |  |
| round 2 | Object | 6 | suite-r2-object-6 | 64 |  | 60 |  | 0 / 0 / 0 |  |
| round 2 | Object | 9 | suite-r2-object-9 | 17 | 17 | 14 |  | 0 / 0 / 0 |  |
| round 2 | Spatial | 0 | suite-r2-spatial-0 | 10 |  | 0 |  | 0 / 0 / 0 |  |
| round 2 | Spatial | 1 | suite-r2-spatial-1 | 76 |  | 15 |  | 0 / 0 / 0 |  |
| round 2 | Spatial | 2 | suite-r2-spatial-2 | 10 |  | 4 |  | 0 / 0 / 0 |  |
| round 2 | Spatial | 5 | suite-r2-spatial-5 | 10 |  | 1 |  | 0 / 0 / 0 |  |
| round 2 | Spatial | 8 | suite-r2-spatial-8 | 10 |  | 3 |  | 0 / 0 / 0 |  |
| **all** | | | | **1,405** | 28 | 835 | 13 | 4 / 8 / 1 | **3** |

(The other 35 suite stages have 0 successes and nothing to audit.)

## 5. Could round-1 or round-2 gains rest on exploits?

**Round 1** (575 → 635/2000, `runs/ft-pro-position-full-report.md`): **no.**

- The improving tasks have clean training data: Object 0 (20 → 35), 3 (15 → 27), 5 (8 → 25), 6 (9 → 12),
  Long 1 (16 → 23) and Spatial 1.
- Long 1 has 1 tier-B topple among its 49 episodes, which is real physics.
- Spatial 4 (29 → 37) and Object 9 (1 → 7) had no training data of their own.
- The one exploit is Goal 5's single episode, and Goal 5 stayed at 0/50.
- Goal 1 (33 → 37) contains 2 grasp slips among its 80 episodes, both recovered by the policy.

**Round 2** (report due ~21:00): its 1,397 training episodes contain:

- **Goal 5:** the same single exploit and nothing else. Any Goal 5 gain would rest on it, so check Goal 5
  first; if it moves, look at whether the evaluated policy wins by pushing the plate into the rack.
- **Long 1:** the tier-A cream-cheese pop (incidental), the 2 layout-1062 episodes (task done normally) and
  3 tier-B events among 141 episodes. None delivers the goal.
- **Object 9:** 17 episodes recorded on PC2, all clean in their exact replays on PC2.
- **Object 4:** 3 PC2 episodes from long DYCORS, all clean in their exact replays on PC2.

## 6. Recommendation

1. **Do not filter-and-retrain round 2 because of this.** One ejected episode among 1,397 cannot plausibly move
   the other 39 tasks; at most it could teach a Goal 5 plate-squeeze move. If round 2 shows a Goal 5 gain,
   retrain without it, or simply report Goal 5 as not credible.
2. **In the next training, pass `--exclude runs/ejection-audit/flagged.txt`.** It lists the Goal 5 exploit and
   the tier-A cream-cheese pop.
3. **Before any further search, apply the proposed filter** (section 7), above all for long DYCORS on 0/50
   tasks. That is where the optimizer hunts hardest, and there the exploit was the only thing found for Goal 5.
   With the filter, an ejected try scores 0, so DYCORS does not centre on it.
4. **Fix or drop Long-1 fresh layout 1062.** Its orange juice is launched during settling. Other layouts that
   only ever failed were not checked; checking every layout in `scenes/*.npz` with a 10-step settle is a
   one-minute job.

## 7. Proposed filter (not applied to any running script)

- **`ejection_filter.py`:** `ejection_check(pos, eef, names)` returns `ejection` / `warn` / `layout` / `clean`
  plus the offending bodies and steps, using the tiers of section 2.
  - A body that is already off the table or flying at step 0 counts as `layout` (a broken fresh layout), not
    an ejection.
  - Validated on all 1,405 exact replays (`check_filter.py`, `filter-verdicts.jsonl`): 1,392 clean, 8 warn (all
    real physics by eye), 1 layout, and 4 ejection: the 3 Goal 5 plate pops and the cream-cheese pop.
  - No clean or real-physics episode is rejected.
- **`filter-proposal.patch`** wires it in. Apply it from `robot-benchmarks/` with
  `patch --binary -p1 < runs/ejection-audit/filter-proposal.patch` (the scripts use CRLF). It applied cleanly
  to scratch copies of the current files and was not run end-to-end.
  - `steer_sim.py`: `Slot.bodies()`. The worker's `prepare`/`step` replies carry every body's position and the
    end effector, about 10 bodies x 3 floats per step. These are labels only, never a policy input.
  - `scene_dycors.run_batch` and `long_dycors.run_round`: record the bodies, run `ejection_check`, and store any
    non-clean verdict in the episode row as `physics_check`. A success with verdict `ejection` becomes
    `success = False`, `ejected = True`, score 0, and stops counting toward `--target`.
  - `scene_dycors.save_episode`: writes body tracks into every trajectory file, so future audits need no
    replay. Ejected episodes go to `successes-ejected/`, which training does not read.
  - `finetune_expert.py`: `--exclude FILE` drops listed `<stage>/<episode>` names, for data already saved.
- Apply it only between stages: `scene_dycors`/`long_dycors` processes that are already running keep the old code.

## 8. A test that did not work: the knife-edge check

The session that started this audit suggested a second filter: nudge the settled start state slightly and
see whether the success survives. The reasoning was that try 72's outcome flips on a 2e-11 m start difference,
while real successes should be robust.

I tested it (`knife_summary.py`, `knife.md`):

- **What was run:** every qpos was nudged by a uniform ±ε after settling, for ε = 1e-9, 1e-6 and 1e-4, with
  2 seeds each. Then each success's recorded actions were replayed open-loop.
- **What was covered:** the 3 ejections, the 10 other flagged episodes and 66 clean successes (40 sampled
  from this PC, 26 from PC2). PC2 recordings were nudged on PC2.

| Group | ε = 1e-9 (seeds 1/2) | 1e-6 | 1e-4 |
|---|---|---|---|
| Success-making ejections (3) | 2/3, 1/3 survive | 2/3, 2/3 | 0/3, 1/3 |
| Clean successes (66) | 49/66, 54/66 | 49/66, 53/66 | 42/66, 43/66 |

**It does not separate the two.**

- A fifth to a quarter of clean successes already fail under a 1e-9 nudge: open-loop replay of contact-rich
  manipulation is chaotic in general. One example is the clean Object 9 layout-1007 try 6, which fails 5 of 6 nudges.
- The ejection that is in the training data (`suite-goal-5/scene1003_attempt003`) survives 5 of 6 nudges,
  because the plate lands in the goal 3 steps after the pop.
- Only try 72 fails every nudge.

A closed-loop version, re-running the policy from a nudged start, would test robustness properly, but it costs
a full policy rollout per success. The speed rule above already catches every ejection found.

## 9. Limitations

- **Articulated parts are not tracked:** drawers, the stove knob and the microwave door are child bodies, not
  roots in `obj_body_id`. A drawer "popping" open would be missed. That affects Goal 3 and Goal 7
  (20 + 20 successes); both tasks already succeed 46-50 times out of 50 without steering.
- **The image heuristic was tried and rejected** (`image_features.py`, Farneback optical flow on the saved
  frames). The Goal 5 plate pop peaks at 11-14 px/step, while ordinary arm motion in Long scenes reaches
  30-140 px/step. It is not usable without the physics.
- Only saved successes were audited. Failed tries with ejections that did not reach the goal do not matter
  for training.

## Files

| File | What it is |
|---|---|
| `jobs.jsonl` | The audit jobs |
| `replay-*.jsonl`, `tracks/` | Replay rows and per-step tracks (this PC) |
| `pc2/`, `pc2native-0.jsonl` | Exact replays of the 28 PC2 recordings, run on PC2 |
| `pc2-run/run_audit.cmd` | The batch run on PC2 |
| `features-replay.jsonl`, `features-pc2native.jsonl` | Per-body speeds |
| `knife-*.jsonl`, `pc2/knife-*.jsonl`, `knife.md`, `knife-jobs.jsonl` | Knife-edge test (section 8) |
| `flags.jsonl` | Literal and refined flags per success |
| `events.jsonl` | Each refined event with its kind |
| `filter-verdicts.jsonl` | The proposed filter's verdicts |
| `inspect/` | Frame strips of every flagged event |
| `tables.md` | Section 4 table |
| `task-language.json` | Task instructions |
| `flagged.txt` | `--exclude` list |
| `ejection_filter.py`, `filter-proposal.patch` | The proposal |
| `calib-*`, `features-calib.jsonl` | Calibration replays of Goal 5 tries 72/83 and Object 9 layout 1007, run before the main pass |
