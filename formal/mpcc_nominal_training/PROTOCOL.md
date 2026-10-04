# Protocol: SAC-FOP on the MPCC progress weight, nominal car

Written and committed before the first formal run. The platform (controller, plant, starts,
vehicles, pass rule, selection rule) is `formal/common/mpcc.py`; the training is
`formal/mpcc_nominal_training/train.py`, which imports the development implementation from
`external/leap-c/scripts/exp12` (trainer, rollout, fallback, pair loss) and pins every setting.
Decisions by Shuyan on 2026-10-05 unless marked otherwise.

## Platform

| Item | Setting |
|---|---|
| MPC | learnable Frenet MPCC v2, cost term -mu v_theta; mu is the only learnable parameter |
| Horizon | N = 20 stages over T = 2 s (the development setting; the 0.02 s / N = 50 variant was rejected because 26-30 % of its SQP solves did not converge within 50 iterations and a lap took 15 times longer) |
| NLP solver | full SQP to convergence, at most 200 iterations (see Changes); exact Hessian, PROJECT regularisation 1e-6; funnel L1 line search |
| QP solver | HPIPM, partial condensing; HPIPM tau_min 1e-3 (smoother solution map) |
| Tolerances | stationarity, equality, inequality, complementarity and QP all 1e-6 ("smooth" profile) |
| Warm start | previous solution shifted by one stage |
| mu box | [0.08, 0.14]; every actor starts at the deterministic mu 0.10 for every state |
| Plant | the MPC's own vehicle model (nominal), control step 0.1 s in 5 substeps of 0.02 s, per-substep actuator saturation, at most 200 steps (20 s) |
| Fallback | 1. re-solve with mu = 0.10 on a separate solver; 2. next control of the last successful plan; 3. emergency brake and straighten |
| Pass | lap completed; |n| <= 0.17 m at every substep; no solver failure; no fallback; no timeout; never v < 0. 0.12 m and a_lat 4 m/s^2 are recorded only |
| Threads | 4 batch-solver threads per run (results do not depend on the thread count, exp12 docs/07); one OpenMP thread |

## Training (all configurations)

| Item | Setting |
|---|---|
| Steps | 100 000 environment steps (10 000 s of driving); checkpoint and validation every 5 000 steps, plus step 0 |
| Starts | every training episode starts from the jittered start (n ~ U[-0.02, 0.02] m, alpha ~ U[-0.05, 0.05] rad) |
| Reward | 120 per metre, -186 per second, +30 on completion, -600 on violation, -600 on timeout; a substep beyond 0.17 m or any fallback is a violation (-600, episode ends) |
| SAC | gamma 0.995, tau 0.02, batch 64, buffer 40 000, lr_q 3e-4, lr_pi 1e-4, lr_alpha 3e-4 (automatic alpha only), 2 critics, 3 x 256 critic and actor networks, one update every 4 steps from step 200, actor and alpha updated every 2nd critic update and only from step 700 (and after 75 critic updates) |
| Entropy | target -2 in the pre-squash coordinate z (automatic alpha only); initial alpha 0.05 when automatic |
| Pair supervision | smooth pair slope loss, weight 10 (0 in one configuration), batch 32, data `formal/data/pairs_combined_multiscale_v1/smooth/train.jsonl` (exp13 task 1, 869 records, sha256 1dcb4820...); held-out pairs (h = 0.01) and the cliff hold-out set are measured at every validation and never trained on |
| Off | cliff ranking loss, online pair refresh, risk model, stratified replay, active-set mask |

lr_pi is not in Shuyan's specification; 1e-4 is the value of the development runs and of the
thesis platform table.

## Configurations

Each differs from the main method in one respect only.

| Run name | Actor input | alpha | Pair weight | Question |
|---|---|---|---|---|
| `state_fixed_alpha` (main method) | full observation, 8 values: n, heading error, v and the curvature at 0, 0.2, 0.4, 0.8, 1.6 m ahead | fixed 0.0025 | 10 | state-dependent mu |
| `state_fixed_alpha_no_pair` | full | fixed 0.0025 | 0 | effect of pair supervision |
| `state_alpha0` | full | 0 | 10 | where mu goes without the entropy term |
| `state_auto_alpha` | full | automatic, target -2 | 10 | automatic temperature |
| `global_mu_per_lap` | nothing | fixed 0.0025 | 10 | global retuning only: one mu drawn per lap and held for the whole lap |

Seeds 0 and 1 for every configuration. All seed-0 runs first; the seed-1 runs start after
them. If not all seed-0 runs fit on the machines at once, the order is `state_auto_alpha`,
`global_mu_per_lap`, `state_fixed_alpha`, then the other two.

## Validation and selection

At every checkpoint the deterministic policy drives one lap from each validation start
(seeds 7000-7004) on the nominal car, with a fresh solver. The un-jittered start (seed 0) is
driven as well; at step 0 every actor outputs mu = 0.10 everywhere, so that lap must
reproduce the development fixed-mu lap at mu = 0.10. It is never used to select.

Selection rule, shared with every constant and schedule in the thesis: more passing laps
first, then the lower mean lap time over the passing laps; ties go to the earlier step. The
last checkpoint is reported as well, with the whole validation curve.

## Starts and vehicles fixed for the later steps

Defined in `formal/common/mpcc.py` now, before any result is read:

- validation starts 7000-7004 on every validation vehicle; nominal test starts 8000-8059
  (60); test-vehicle starts 9000-9009 (10 per vehicle; per-vehicle best constants chosen on
  9000-9004 and reported on 9005-9009);
- validation vehicles: nominal plus 8 vehicles with Cm1, Cr0, Cr2 scales drawn once from
  U[0.95, 1.05] (seed 20261005);
- test vehicles (31): nominal; each of Cm1, Cr0, Cr2 alone at 0.90, 0.92, 0.95, 0.97, 1.03,
  1.05, 1.08, 1.10 (24); (0.95, 1.05, 1.05), (1.05, 0.95, 0.95), (0.92, 1.08, 1.08),
  (1.08, 0.92, 0.92), (0.95, 1.05, 0.95), (1.05, 0.95, 1.05).

All of these seeds are disjoint from the development seeds (0, 101, 102, 3000-3029,
4000-4029, 6000-6059).

## Machines

GCE T2D only (the quota allows 24 T2D cores): `thesis-vm` (t2d-standard-16, 4 runs) and
`thesis-vm2` (t2d-standard-8, made from an image of thesis-vm's disk, 1 run). Every compared
run uses the same machine family and thread settings.

## Changes

- 2026-10-05, before any formal run: SQP iteration limit 200 instead of the 50 in Shuyan's
  list. Measured on 49 laps of the development fixed-mu sweep (mu 0.10, 0.115, 0.1169, 0.12,
  0.1275; starts 3000-3009): at 50 iterations every lap has 3 to 11 unconverged solves, each
  of which triggers the fallback, so 0 of 49 laps pass (22 at 200) and every training episode
  would end at its first fallback; at 200 iterations all 50 laps are bitwise identical to the
  development sweep. 200 is also the development value, and Shuyan chose the development
  setting. Shuyan to confirm.
