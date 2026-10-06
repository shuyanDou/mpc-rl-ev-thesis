# Protocol: MPCC progress-weight learning under a 0.12 m lateral margin

Written 2026-10-06, before any experiment of this folder was run. Decisions by Shuyan on
2026-10-06 unless marked otherwise. Nothing here has been implemented or run yet.

## Purpose

Find out whether SAC-FOP can make the MPCC faster than the best constant progress weight μ of
the same MPCC, at the same lateral safety margin, on the nominal car and the one track.

Why this task definition (evidence from `formal/mpcc_nominal_training/` and the development
phase, see LEDGER §3 and `external/leap-c/output/exp12/task1_r2/EXPERIMENT_LOG.md` §16-17):

- Admissible laps fall into two modes. Laps faster than 6.85 s have a median peak |n| of
  0.1696 m against the old limit of 0.17 m ("boundary mode"); every other fully admissible
  checkpoint stays at or below 0.091 m ("margin mode"). Of 6411 completed training episodes
  of the nominal training, 86.8 % peaked at or below 0.10 m, none between 0.10 and 0.12 m,
  3.4 % between 0.12 and 0.16 m and 9.8 % above 0.16 m.
- In the boundary mode the constant μ = 0.1169 already laps in 6.75 s (53/60 starts), as fast
  as the best learned checkpoints and the global actor (6.71-6.75 s on 5 starts).
- In the margin mode the best constant is μ = 0.125 (60/60 starts, 7.073 s, peak |n| 0.091 m),
  and the hand-designed straight/corner schedule (0.135 straight, 0.115 corner) was faster by
  68.9 ms [60.3, 76.7] on 60 fresh starts (60/60); (0.140, 0.115) by 173.7 ms [155.4, 194.0]
  (59/60). This gain was measured under a rule registered before the data were seen.
- 0.12 m is the MPCC's own soft bound on the contouring error, and the contouring error of
  MPCC v2 is n itself (`mpcc_model_v2.py`: e_c = n, e_l = s - theta).

## Platform (unchanged from `formal/common/mpcc.py`)

| Item | Setting |
|---|---|
| Controller | learnable Frenet MPCC v2, stage cost 10 n^2 + 1 (s - theta)^2 + 0.005 dD^2 + 0.025 ddelta^2 - mu v_theta, terminal 20 n^2 + 2 (s - theta)^2; theta_0 = s at every step |
| Horizon | N = 20, T = 2 s |
| Constraints | hard: dD in [-10, 10], ddelta in [-2, 2], v_theta in [0, 5], v in [0, 5]; soft (L1 0.1, L2 1e-3): a_long, a_lat in [-4, 4] m/s^2, \|n\| <= 0.12 m, D in [-1, 1], delta in [-0.4, 0.4]. **The MPCC is not given a hard \|n\| constraint**; 0.12 m stays a soft bound in every arm |
| NLP solver | full SQP, at most 200 iterations (confirmed by Shuyan 2026-10-06), exact Hessian, tolerances 1e-6, HPIPM, warm start shifted by one stage |
| Plant | MPC's own model, nominal car, control step 0.1 s in 5 substeps of 0.02 s, at most 200 steps (20 s) |
| Fallback | re-solve at mu = 0.10; next control of the last successful plan; brake and straighten |
| Start | s = -2 m at rest, n ~ U[-0.02, 0.02] m, alpha ~ U[-0.05, 0.05] rad drawn from the start seed |
| Lap time | interpolated time from crossing s = 0 to crossing s = 8.7105 m (the run-up is not included) |
| Threads | one OpenMP thread; 4 batch-solver threads per training run |

## Admissibility rules

| Rule | Definition | Role |
|---|---|---|
| `pass_012` | lap completed; \|n\| <= 0.12 m at every substep; no solver failure; no fallback; no timeout; never v < 0 | **primary**: training reward, selection and the claim |
| `pass_017` | as `pass_012` with 0.17 m | secondary: reported for every policy next to `pass_012` |

Both rules are computed from the same laps. The rule change from 0.17 m to 0.12 m is made
here, before any lap of this folder is driven, and both results are reported.

## Starts

| Set | Seeds | Use |
|---|---|---|
| Validation | **7000-7019 (20)**, nominal car; extended from 7000-7004 (Shuyan 2026-10-06) because 5/5 admissible laps leave a Wilson 95 % lower bound of 0.57 | selection of constants, schedules and checkpoints |
| Test | 8000-8059 (60), nominal car | final report only, each policy driven once |
| Pair data, schedule (E4a) | train 10000-10999, hold-out 11000-11199 | E5a critic supervision (backbone) |
| Pair data, per-step (E4b) | train 12000-12999, hold-out 13000-13199 | E5a critic supervision (residual) and E6 |

All are disjoint from the development seeds (0, 101, 102, 3000-3029, 4000-4029, 6000-6059) and
from 9000-9009 (test vehicles of the nominal training).

Selection rule (all policies and constants): more admissible validation laps first, then the
lower mean lap time over the admissible laps; ties go to the earlier checkpoint or the smaller
constant.

## The schedule rule (used by E2, E4a and the E5 backbone)

mu_sched,t = mu_s + (mu_c - mu_s) c_t, with
c_t = g(|kappa(s + 1.6 m)|) (0.5 + 0.5 g(|kappa(s)|)), g = smoothstep on [0.25, 3.75],
and |mu_sched,t - mu_sched,(t-1)| <= 0.01 per step; mu_sched = mu_s while s <= 0. This is the
development `ContinuousCurvatureMuPolicy` with entry_gain 0.5. c_t = 0 on a straight, 0.5 on a
straight with a corner 1.6 m ahead, 1 inside a corner.

## Experiments

| ID | Experiment | Training | Seeds | Priority |
|---|---|---|---|---|
| E0 | this protocol, committed before any run | - | - | first |
| E1 | fixed-mu sweep (pure MPCC baseline) | no | - | required |
| E2 | hand schedules (pure MPCC reference) | no | - | required |
| E3 | re-evaluation of the 10 nominal-training runs under both rules | no | - | recommended |
| E4 | pair data for E5a and E6, with offline critic gates | critic only | - | required |
| E5a | schedule backbone + network residual, SAC-FOP, pair supervision | yes | 0, 1 | required (main) |
| E5b | as E5a without pair supervision | yes | 0, 1 | required (ablation, added by Shuyan 2026-10-06) |
| E6 | network actor under the 0.12 m rule | yes | 0, 1 | recommended (second) |
| E7 | final test evaluation and decision, including every E5 policy with the residual switched off | no | - | required |

Deferred (Shuyan 2026-10-06): test vehicles, other tracks.

### E1 Fixed-mu sweep

- mu values (42): 0.100, 0.1025, 0.105, 0.1075, 0.110, 0.1125; 0.1140 to 0.1300 in steps of
  0.0005 (33 values); 0.1325, 0.135; and 0.1169 (development best boundary-mode constant).
  The dense part is needed because pass rate is not monotone in mu (development, 30 starts:
  0.115 10/30, 0.1169 25/30, 0.120 8/30, 0.1225 16/30, 0.125 30/30, 0.1275 5/30, 0.130 13/30).
- Starts: 20 validation + 60 test. 3360 laps.
- Output per mu and rule: pass count, mean admissible lap, peak |n|, solver failures. The
  constant selected on the validation starts under `pass_012` is the baseline of E7
  (`const_val_012`); the one under `pass_017` is reported as `const_val_017`.
- Reconcile first (README rule 2): mu 0.10, 0.1169 and 0.125 on the development starts
  3000, 3001, 3004 must reproduce the development laps bitwise.

### E2 Hand schedules

- The schedule rule above with (mu_s, mu_c) = (0.135, 0.115) and (0.140, 0.115).
- Starts: 20 validation + 60 test. 160 laps.

### E3 Re-evaluation of the nominal-training runs

- Runs: the 10 runs of `formal/mpcc_nominal_training/` (5 configurations x seeds 0, 1), 20
  checkpoints each (steps 5 000-100 000), weights unchanged. Step 0 has no checkpoint file; its
  actor is the constant 0.10 in every run, which E1 drives.
- All 200 checkpoints on the 20 validation starts (4000 laps); per run, the checkpoint selected
  under `pass_012`, the one selected under `pass_017`, the last checkpoint and the checkpoint
  selected by the original 5-start rule on the 60 test starts (at most 2400 laps).
- Role: test-set numbers for the pair-supervision and entropy ablations; a check whether any
  existing checkpoint already beats `const_val_012`.

### E4 Pair data and offline critic gates

E4a, schedule pairs (supervise the backbone part of the E5a critic):

- Base laps: (mu_s, mu_c) drawn uniformly from [0.105, 0.145]^2, schedule rule, start seeds
  10000-11199.
- At a state drawn uniformly along the base lap, branch twice: one of mu_s, mu_c (chosen at
  random, half each) is set to its base value +h and -h, h in {0.0025, 0.005} (half each),
  and the pair is held until the lap ends. Label = discounted return difference (gamma 0.995)
  under the training reward of E5 (0.12 m violation).
- 800 training pairs, 150 hold-out pairs.
- Why held to the lap end: in development, a single-step change of mu predicted the safety
  outcome no better than chance (14:16), a change held to the lap end did (34:10).

E4b, per-step pairs (supervise the residual part of the E5a critic, and the E6 critic):

- Base laps: constants mu in [0.11, 0.14] and the two E2 schedules, start seeds 12000-13199.
- At a sampled state, mu_t = mu_center +-h for one step (h in {0.0025, 0.005}), then the base
  policy's continuation is replaced by the constant 0.125 until the lap ends. Label as in E4a.
- Each record stores the base (mu_s, mu_c) (for a constant, mu_s = mu_c = mu) and the previous
  mu, so that it can be fed to the E5 critic as well as to the E6 critic.
- 800 training pairs, 150 hold-out pairs.
- Why not the existing `pairs_combined_multiscale_v1`: its labels were computed under the
  0.17 m rule with continuation mu 0.1169 (a boundary-mode constant), and the records keep no
  peak |n| per branch, so they cannot be relabelled for 0.12 m.

Gates (Shuyan 2026-10-06): a critic of the respective architecture, fitted on the pair loss
only, must reach a balanced sign accuracy of at least 0.65 on the hold-out pairs.

| Gate | Critic | Data | If it fails |
|---|---|---|---|
| G-a | E5 critic | E4a hold-out | E5a not launched; Shuyan decides |
| G-b5 | E5 critic | E4b hold-out | E5a not launched; Shuyan decides |
| G-b6 | E6 critic | E4b hold-out | E6 not launched |

E5b has no pair loss and runs regardless of the gates.

### E5a Schedule backbone + network residual with pair supervision (main)

The policy has two parts. Both are trained by SAC-FOP in the same actor loss and the same
backward pass.

```
start of each lap:  (mu_s, mu_c) drawn once from the backbone distribution, held for the lap
every step:         c_t from the curvature preview (schedule rule)
                    mu_sched,t = mu_s + (mu_c - mu_s) c_t, rate-limited 0.01 per step
                    delta_t from the residual network (10 inputs)
                    mu_t = mu_sched,t + delta_t  ->  MPC  ->  control u_t
```

| Item | Setting |
|---|---|
| Backbone | 4 trainable scalars, mean and log std of (mu_s, mu_c) in the pre-squash coordinate (leap-c `Mlp` with `hidden_dims=None`, as the global actor of the nominal training); squashed Gaussian into [0.105, 0.145] for both (Shuyan 2026-10-06) |
| Backbone initial value | deterministic (mu_s, mu_c) = (0.125, 0.125), the margin-mode best constant; log std 0 |
| Residual network | MLP 3 x 256, ReLU, orthogonal init; **10 inputs**: n, heading error, v, curvature at 0, 0.2, 0.4, 0.8, 1.6 m ahead, and the lap's (mu_s, mu_c); output = mean and log std of delta in the pre-squash coordinate; squashed Gaussian into **[-0.01, 0.01]** (Shuyan 2026-10-06) |
| Residual initial value | output layer zeroed with log std 0, so delta = 0 in every state at step 0 and the step-0 policy is the constant 0.125 |
| mu range | mu_t in [0.095, 0.155] (backbone range +- 0.01), no further clipping |
| Exploration | backbone drawn once per training episode and held (`install_episode_latch`); delta drawn every step; validation and test use the means |
| Critic | 2 critics, MLP 3 x 256, ReLU; observation = 11 environment observations + the lap's (mu_s, mu_c) + previous mu (rate-limit state) = 14 values; action = MPC control u as in all SAC-FOP runs |
| Actor gradient | dQ/du x du/dmu_t (MPC sensitivity) x dmu_t/d(parameters): backbone through 1 - c_t and c_t (0 while the rate limit is active), residual network through ddelta_t/d(weights) |
| Pair supervision | weight 10; each critic update draws 32 pairs from E4a and 32 from E4b |
| Reward | +120 per metre, -186 per second, +30 on completion, -600 on violation (any substep \|n\| > 0.12 m, or any fallback; episode ends), -600 on timeout |
| SAC | gamma 0.995, tau 0.02, batch 64, buffer 40 000, first update at step 200, one critic update per 4 steps, actor updated every 2nd critic update from step 700 |
| Learning rates | lr_q 3e-4; backbone **3e-4** (Shuyan 2026-10-06; the global actor moved 0.017 in 85 000 steps at 1e-4, the backbone needs 0.010-0.015 per scalar); residual network **1e-4** (Shuyan 2026-10-06, value of the earlier network actors); lr_alpha 3e-4 |
| Entropy | one automatic alpha, initial 0.05, target **-2 per action dimension**, 3 dimensions (mu_s, mu_c, delta), -6 in total; reachability of the target checked before launch |
| Steps | 100 000; checkpoint and validation (20 starts, `pass_012`, `pass_017` recorded) every 5 000 steps and at step 0 |
| Seeds | 0, 1 |

### E5b Without pair supervision

E5a with pair weight 0; everything else identical. Seeds 0, 1. It isolates the effect of the
pair supervision (in the nominal training, removing it drove mu to the lower edge of the box
with a critic sign accuracy of 0.33).

### E6 Network actor under the 0.12 m rule

| Item | Setting |
|---|---|
| Base | `state_fixed_alpha` of `formal/mpcc_nominal_training/` (8 inputs, MLP 3 x 256, residual squashed Gaussian, lr_pi 1e-4) |
| Changes | violation and pass rule 0.12 m; initial mu 0.125 in every state; box **[0.11, 0.14]** (Shuyan 2026-10-06); automatic alpha (initial 0.05, target -2); pair supervision weight 10 with **E4b** data; 20 validation starts |
| Seeds | 0, 1 |

### E7 Final test evaluation and decision

Policies and controls, all on the 60 test starts, each once, both rules reported:

| Entry | What | Role |
|---|---|---|
| E5 full | E5a and E5b, per seed the selected (`pass_012`) and the last checkpoint; a selected step 0 is the initial actor, i.e. the constant 0.125 (no step-0 checkpoint file is saved), driven as that constant | primary |
| E5 residual off | the same checkpoints with delta = 0 (backbone only); no extra training | attribution: does the network add anything beyond the learned schedule |
| E5 same-mean constant | the constant equal to the lap-mean mu of the full policy | attribution: level versus straight/corner split |
| E5 swapped backbone | (mu_s, mu_c) exchanged, delta = 0 | attribution: does the direction of the split matter |
| E6 | per seed the selected and the last checkpoint | second method |
| E3 candidates | existing checkpoints that beat `const_val_012` on validation | check |
| References | `const_val_012`, `const_val_017`, the two E2 schedules | baselines |

- Statistics: pass rate with Wilson 95 % intervals; McNemar test for pass differences; lap-time
  difference paired over starts admissible for both, bootstrap 95 % interval (10 000
  resamples); every seed reported separately.
- Decision rule for one seed: admissible test laps >= those of `const_val_012` minus 1, and the
  lower bound of the 95 % interval of (lap of `const_val_012` - lap of the policy) > 0.
- How many seeds must meet the rule is decided by Shuyan after the runs (see Open items); every
  seed is reported.
- Reading of the residual-off control, fixed now: the full policy is the primary result. If the
  full policy meets the rule, the network's contribution is the paired difference full minus
  residual off. If only the residual-off version meets the rule, the claim is limited to "the
  learned schedule beats the best constant"; no claim is made for the network residual.

## Compute and machines

| Part | Laps / runs | Estimate |
|---|---|---|
| E1 + E2 | 3520 laps | about 3 core-hours |
| E3 | at most 6400 laps | about 5.5 core-hours |
| E4 | about 3900 branch rollouts + base laps + offline fits | about 4 core-hours |
| E5a + E5b + E6 | 6 runs x 100 000 steps, 4 threads each | 8-9 h wall each |
| E7 | about 2500 laps | about 2 core-hours |

All formal runs (E1-E7) on GCE T2D (Shuyan 2026-10-06); the laptop is used for smoke tests only.
Only `thesis-vm` (t2d-standard-16) exists now; `thesis-vm2` and `thesis-vm3` were deleted on
2026-10-06; image `thesis-vm-img-20261005` is kept.

- E1-E4 and E7 run on `thesis-vm` alone (about 15 core-hours, roughly one hour on 16 cores).
- Training (Shuyan 2026-10-06): if the six training runs E5a x2, E5b x2, E6 x2 can all start
  together and no further training run is needed, a t2d-standard-8 VM is created from the
  image and the six runs go at once on 24 cores (4 on `thesis-vm`, 2 on the new VM; the T2D
  quota is 24). Otherwise no new VM is created: `thesis-vm` runs 4 jobs and then the remaining
  ones, 4 at a time.

## Code still to write (none exists yet)

1. `formal/common/mpcc.py`: the two pass rules, validation starts 7000-7019 (the old 5-start
   tuple kept for the nominal training), a configurable violation threshold for training.
2. The E5 actor: backbone of 4 scalars with per-episode latch, the schedule rule with its
   rate-limit state, the residual MLP with 10 inputs and a [-0.01, 0.01] squashed output,
   two learning rates in one actor optimizer.
3. Critic observation extended by the latched (mu_s, mu_c) and the previous mu (E5a, E5b).
4. Pair collectors for E4a (held to the lap end) and E4b (single step, continuation 0.125);
   pair loss with different observations on the two branches (E4a) and two pair sources per
   update (E5a).
5. Evaluation scripts for E1/E2 (sweep), E3 (checkpoints), E7 (test, residual-off and other
   controls, statistics).
6. A reconcile check for E1 (development laps bitwise) and smoke runs of E5a, E5b, E6.

## Open items

- Decision rule with 2 seeds: Shuyan decides after the runs (2026-10-06). If one seed meets the
  rule and the other does not, a third seed (seed 2) may be run; it would be reported as added
  after the first two results were seen.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-06 | Protocol written; task = 0.12 m margin; E5b (no pair loss) added; 2 seeds wherever seeds apply; 20 validation starts; boxes E5 [0.105, 0.145], E6 [0.11, 0.14]; E5 backbone lr 3e-4, target entropy -2 per dimension; gate 0.65; SQP limit 200; runs on the VM; vehicle and track tests deferred | Shuyan |
| 2026-10-06 | E4b added: E6 cannot reuse the existing pair data (0.17 m labels, continuation mu 0.1169, no peak \|n\| per branch) | Claude |
| 2026-10-06 | E5 actor changed from the backbone alone to backbone + network residual (residual within +-0.01, network lr 1e-4, 10 inputs); entropy target -6 over 3 dimensions; E4b also supervises the E5 residual (gate G-b5); residual-off evaluation added to E7 with its reading fixed in advance | Shuyan |
| 2026-10-06 | E3 uses 20 checkpoints per run (5 000-100 000): the nominal runs saved no step-0 checkpoint, and the step-0 actor equals the constant 0.10 of E1 (found while writing the code) | Claude |
| 2026-10-06 | E7: a selected step 0 is evaluated as the constant 0.125 (the initial actor; no step-0 checkpoint exists). Decided before any E7 lap, when the E5b validations showed step 0 as the best so far | Claude |
| 2026-10-06 | Seed decision rule left to Shuyan after the runs; a third seed may follow a split result | Shuyan |
| 2026-10-06 | Machine rule: 16 + 8 cores (new VM from the image) only if the six training runs start together and no further run is needed; otherwise `thesis-vm` alone, 4 runs at a time | Shuyan |
