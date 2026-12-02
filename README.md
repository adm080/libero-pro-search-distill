# Search-then-distill: teaching a frozen robot policy from its own lucky successes

I took **π0.5**, a 4.14-billion-parameter vision-language-action robot policy, and improved it on
**LIBERO-PRO**, a benchmark where objects are moved away from where the model saw them in training
and most robot models fail. The method has two steps, repeated in rounds:

1. **Search.** On fresh object layouts (never the benchmark's test scenes), use **DYCORS**, a
   surrogate optimization method, to search the policy's own random input for attempts that succeed.
2. **Distill.** Fine-tune the policy's action expert (430 million parameters) on those successes,
   then search again with the improved policy.

On all **2,000 official test episodes** of LIBERO-PRO Position, success rose from **28.8% to 37.0%**,
paired episode by episode on the same seeds (238 episodes rescued, 72 broken, sign test p = 7×10⁻²²).
No test scene was ever searched or trained on.

| LIBERO-PRO Position, success % | Spatial | Object | Goal | Long | **Average** |
|---|---:|---:|---:|---:|---:|
| π0.5, official weights, my evaluation stack | 49.8 | 20.6 | 36.2 | 8.4 | **28.8** |
| **π0.5 + search-then-distill (3 rounds)** | **54.8** | **47.8** | 34.6 | **11.0** | **37.0** |
| *Published, for context:* π0.5 ([LIBERO-PRO](https://arxiv.org/abs/2510.03827)) | 20 | 17 | 38 | 8 | 20.8 |
| *Published, for context:* QuoVLA (retrained π0.5) | 40 | 26 | 57 | 21 | 36.0 |

The published models are evaluated zero-shot. This method learns from simulator reward on the
benchmark's tasks (on fresh layouts only), so it belongs with reward-trained policies, and the fair
comparison is the first row: the same model, on the same episodes, before and after.

**Model weights:** the best model's fine-tuned action expert (v3.ir, 1.1 GB) is a download on the
[v3.ir release](https://github.com/adm080/libero-pro-search-distill/releases/tag/v3.ir). See
[Using the weights](#using-the-weights).

## Why this works

π0.5 generates actions with flow matching: it starts from Gaussian noise and turns it into an action
chunk. On many LIBERO-PRO tasks the policy succeeds *sometimes*, depending on that noise. I steer the
noise with an 8-dimensional knob `x ∈ [−1, 1]⁸`:

```
ε' = (ε_seed + Σ_j 3·x_j·E_j) / sqrt(1 + |3x|²)
```

where `E_j` are fixed standard-normal tensors. For any fixed `x` this is still exactly N(0, I), so the
policy always receives in-distribution noise, and `x = 0` reproduces the unmodified policy. Weights,
images, instruction and gripper logic are untouched during the search.

Each evaluation of `x` is a full simulated robot episode, so the search is an expensive black-box
optimization problem: exactly what DYCORS ([Regis & Shoemaker, 2013](https://doi.org/10.1080/0305215X.2012.687731))
was designed for. A diagnostic run before the main study chose this lever: on 8 tasks where the base
policy had failed, random changes to the noise succeeded in 8 of 40 tries and never hurt, while random
changes to the motion commands succeeded in 0 of 40.

The successes the search finds are behaviours the policy can already produce but rarely does.
Training on them makes those behaviours the default.

## Results

### Every model, on the same 2,000 official episodes

| Model | Started from | Training data (successes found by the search) | Official | Dev (304 fresh layouts) |
|---|---|---|---:|---:|
| v0: plain π0.5 | — | — | 575 (28.8%) | 167 |
| v1 | v0 | round 1: 500 | 635 (31.8%) | — |
| v2 | v0 | rounds 1 + 2: 1,397 | 681 (34.0%) | 199 |
| v2.i | v1 | round 2 only: 897 | 721 (36.0%) | 208 |
| v2.r (new training recipe) | v0 | rounds 1 + 2 | 711 (35.5%) | 209 |
| v2.rc (clean successes first) | v0 | rounds 1 + 2 | 703 (35.1%) | 213 |
| **v3.ir** | v2.i | round 3 only: 940 | **741 (37.0%)** | **224** |

Each round searched with the previous round's model. The dev set (one try on 304 fresh layouts that were
never trained on) was used to compare training variants; v3.ir is best on both. Full registry and
lineage: [`study/MODELS.md`](study/MODELS.md). Per-task report: [`study/runs/m7-report.md`](study/runs/m7-report.md).

### Where the gains came from

- **Object suite: 20.6% → 47.8%.** Object 6 went from 9/50 to 45/50, Object 5 from 8/50 to 43/50.
- **Gains follow the data.** Tasks where the search found successes improved. Of the 20 tasks where
  plain π0.5 scores 0/50, 19 produced no successes in the search and stayed at 0/50.
- **A task at zero opened up:** the search found 4 successes for Long 2 on fresh layouts, and it went
  from 0/50 to 3/50 on the official scenes.
- **Cost:** Goal slipped from 36.2% to 34.6% (Goal 8: 44 → 33/50). Incremental training without
  replaying older data trades some retention for new gains.

### What did not work: test-time memory

Before search-then-distill, I tried steering the frozen policy at test time with an outcome memory
(an RBF response surface over context and `x`, optimized with DYCORS, with a pessimistic
do-no-harm gate). On 400 held-out episodes it gained **+2.2 points (95% CI −0.2 to +5.0)**, and it
lost on Long tasks because of a winner's curse: the gate compared a one-try estimate of the base
policy against the best of about 19 one-try estimates. On the same weights and episodes,
search-then-distill gained **+13.8 points** (75 rescued, 20 broken, p = 1.2×10⁻⁸).
Details: [`study/STEERING_STUDY.md`](study/STEERING_STUDY.md) §4.

### A finding about the benchmark

LIBERO-PRO's Task perturbation changes a task's goal, but its reference evaluation passes the
instruction derived from the original file name, so the model is told to do the *old* task. With the
new task's own instruction, π0.5 succeeds on **24.2%** of held-out episodes; with the original
instruction, **4.5%**; the published figure is 0.8%. Details: [`study/STEERING_STUDY.md`](study/STEERING_STUDY.md) §4a'.

## Limits

- One evaluation seed per episode, on a native Windows stack; the published numbers use Linux. My
  plain π0.5 already scores 8 points above the published π0.5 (mostly on Spatial).
- Several training variants were evaluated on the official episodes. The dev set guided the choice,
  and the main lineage (v0 → v1 → v2.i → v3.ir) improves at every step, but treat small differences
  between variants with caution.
- The noise lever can only select behaviours already in π0.5's distribution. Tasks it never solves
  need a different lever, such as re-staging the robot before the policy takes over.
- Stronger systems exist: a π0.5 fine-tuned on all 130 LIBERO tasks scores about 48% on Position, and
  planners built on LLM coding agents score about 80%. This study changes only the policy's own noise
  and its action expert.

## Repository layout

```
study/
  STEERING_STUDY.md      lab notebook: every experiment, registered plan and result, in order
  MODELS.md              model registry (names, lineage, recipes, scores)
  README.md, INITIAL_RESULTS.md   the earlier demonstration-residual memory study on standard LIBERO
  scene_dycors.py        per-layout DYCORS search over the noise knob
  steer_*.py             noise steering, outcome memory, test-time study
  make_fresh_scenes.py   fresh layouts from each task's own placement sampler
  finetune_expert.py     distillation: full action-expert training (or LoRA)
  official_protocol.py   the published LIBERO-PRO evaluation protocol
  suite_queue.py         night search → morning training → 2,000-episode evaluation → report
  dev_check.py           the 304-layout dev set
  test_*.py              unit and CPU checks (DYCORS, memory, fused optimizer step, ...)
  plans/                 registered run plans, written before the runs
  runs/, reports/        every report (Markdown); raw episodes, videos and checkpoints are not included
weights/
  LICENSE-WEIGHTS.md     license and modification notice for the released weights
  v3ir-training-meta.json   training data, recipe and base checkpoint of the released model
```

## Reproducing

You need an NVIDIA GPU with 16 GB (I used an RTX 5070 Ti), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
[LeRobot](https://github.com/huggingface/lerobot) and the π0.5 LIBERO weights from
[Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi). Environment setup and
artifact checksums are in [`study/README.md`](study/README.md) and `study/fetch_artifacts.py`. The base
model, datasets and simulator assets are not redistributed here; only the trained action expert is
(see [Using the weights](#using-the-weights)).

A full round (night search, about 4 h of training, 4 h of evaluation) ran on one desktop, with a second
PC sharing the search and evaluation (`pc2_coordinator.py`).

## Using the weights

The release holds only the part of π0.5 that was trained: the action expert, 430,098,464 parameters in
208 tensors (the EMA weights, exactly the file that scored 741/2000).

| File | SHA-256 |
|---|---|
| [`pi05-libero-pro-v3ir-action-expert.safetensors`](https://github.com/adm080/libero-pro-search-distill/releases/download/v3.ir/pi05-libero-pro-v3ir-action-expert.safetensors) (1,097,571,856 bytes) | `de6c48f2e9c6f0c7056115b93d1190a8ca9d43fd30c510d38e303c84f8ecc3e3` |

It replaces the action expert of the base checkpoint
[`lerobot/pi05_libero_base`](https://huggingface.co/lerobot/pi05_libero_base) at revision
`5fcf06fc42b6717e22ab885fd381a096574b12c7`, with openpi's LIBERO normalization statistics. From the
`study/` folder:

```powershell
python fetch_artifacts.py model        # tokenizer and processor configs (lerobot/pi05_libero_finetuned_v044)
huggingface-cli download lerobot/pi05_libero_base --revision 5fcf06fc42b6717e22ab885fd381a096574b12c7 --local-dir downloads/pi05-libero-base
curl -o downloads/pi05-libero-base/norm_stats.json https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json
python make_official_checkpoint.py     # writes checkpoints/pi05-libero-official
python serve_policy_official.py --adapter path/to/pi05-libero-pro-v3ir-action-expert.safetensors
```

`serve_policy_official.py` loads the base policy, checks that every tensor in the file matches a
parameter of the policy, and swaps them in. The training configuration is in
[`weights/v3ir-training-meta.json`](weights/v3ir-training-meta.json).

The weights are a modified version of π0.5 and are released under the Gemma Terms of Use, not the MIT
license: see [`weights/LICENSE-WEIGHTS.md`](weights/LICENSE-WEIGHTS.md).

## How this was built

I designed and directed the experiments. Most of the code was written with AI coding agents
(Claude Code and OpenAI Codex), and every result here comes from runs on my own machines.

## References

- Physical Intelligence. π0.5: a vision-language-action model with open-world generalization. [openpi](https://github.com/Physical-Intelligence/openpi)
- Zhou et al. LIBERO-PRO: towards robust and fair evaluation of VLA models. [arXiv:2510.03827](https://arxiv.org/abs/2510.03827)
- Liu et al. LIBERO: benchmarking knowledge transfer for lifelong robot learning. [GitHub](https://github.com/Lifelong-Robot-Learning/LIBERO)
- Regis & Shoemaker. Combining radial basis function surrogates and dynamic coordinate search in high-dimensional expensive black-box optimization (DYCORS). *Engineering Optimization*, 2013.
- Wagenmaker et al. Steering your diffusion policy with latent space reinforcement learning (DSRL), 2025.

## Author

Munarbek Aidaraliev, Data Science & Mathematics, Saint Joseph's University ·
[LinkedIn](https://www.linkedin.com/in/munarbek-aidaraliev-645b163b1/)

Code: MIT license (see [LICENSE](LICENSE)). The released weights: Gemma Terms of Use (see
[weights/LICENSE-WEIGHTS.md](weights/LICENSE-WEIGHTS.md)). Third-party models, datasets and
libraries keep their own licenses.
