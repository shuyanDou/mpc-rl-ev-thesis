# Protocol: can SAC-FOP / SAC-ZOP learn a position-dependent (μ, q_c) on the nominal car?

Written 2026-10-19, before any formal training step of this folder. Shuyan's decision of
2026-10-19, after the (μ, q_c) map on the all-100 slack platform (`formal/mpcc_mu_qc_map_z100/`,
LEDGER §11): do not look for the box's upper end now; train SAC-FOP and SAC-ZOP to learn the two
parameters together, nominal car only as before, and see whether they learn a position-dependent
q_c and μ. If, in the current box, they do not, she stops here and writes the thesis with μ alone.

## Platform and parameters (`ctrl2.py`)

- The all-100 slack platform of LEDGER §11: MPC bound 0.10 m, linear slack weight 100 on all five
  soft constraints (a_long, a_lat, |n|, D, δ), quadratic 0.001, `smooth` profile (tolerances 1e-6,
  tau_min 1e-3), SQP limit 200, exact Hessian, shifted warm start, N = 20 over 2 s.
- Stage q_c n² + (s − θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ, terminal 2 q_c n_N² + 2 (s_N − θ_N)².
- Learnable parameters (acados p_global): p = (ln μ, ln q_c), μ = exp(p₀), q_c = exp(p₁).
  Box: μ ∈ [0.08, 2.0], q_c ∈ [1, 30] (the map's grid, with μ's lower end at 0.08 so that the
  anchor 0.10 lies strictly inside; see the change log). Log coordinates (Claude): on the map the lap
  is close to linear in ln q_c and saturates in μ, and the grid itself is logarithmic.
- Initial deterministic parameters (μ 0.10, q_c 10) in every state (the platform default, 7.46 s
  from s = −2); the output layer is zeroed and its bias holds the anchor, for both parameters.
- Fallback: level 1 re-solves at (0.10, 10) on this platform, then the last plan, then the brake.
- Laptop check: constant parameters through the two-parameter controller repeat the §11 seed-0 laps
  to within 3.4 ms ((0.10, 10) 7.4557 vs 7.4591 s; (2.0, 12.59) 5.296303 vs 5.296303; (0.35, 1)
  5.6811 vs 5.6793; (0.22, 2.0) 5.951077 vs 5.951077); not bitwise because exp(float32(ln x)) ≠ x.

## Training (`train2.py`)

The trainers of `formal/mpcc_track_bound/train3.py` unchanged except for the pieces above:

| Item | Value |
|---|---|
| SAC-FOP | exp12's instrumented trainer, critic Q(s, u), actor gradient through the MPC, **no pair supervision** (pair supervision is out of the thesis) |
| SAC-ZOP | leap-c's trainer with phase 3's additions (fallback, value-terminal flag, per-lap latch, delayed actor, scaling critic), critic Q(s, p), **entropy in z** |
| Actors | `state`: MLP 3 × 256 on the 11 observations (s, n, α, v, D, δ, curvature preview 0/0.2/0.4/0.8/1.6 m); `global`: one (μ, q_c) per lap (four trainable scalars, latched per episode) |
| Shared | γ 0.995, τ 0.02, batch 64, buffer 40 000, update every 4 steps from step 200, actor and α from step 700 on every 2nd critic update (after 75), lr_q 3e-4, lr_π 1e-4 (state) / 1e-3 (global), lr_α 3e-4, α₀ 0.05, target entropy −2 (entropy_norm = 2 parameters / 2 actions = 1; normalised maximum in z 2 ln 2 = 1.386, reachable), two critics 3 × 256 on all 11 observations, 50 000 steps |
| Reward | +120 per metre, −186 per second, +30 on completion; a sub-step beyond 0.12 m ends the episode with −600; timeout −600; a fallback does not end the episode or cost reward |
| Training starts | s = −2 m, n ~ U[−0.02, 0.02] m, α = 0, at rest (n only, as the supervisor asked) |
| Validation | at step 0 and every 5 000 steps: deterministic policy, 20 starts 7000–7019 (n only), fresh controller and fallback, rule `track_012`; every lap keeps its (s, ln μ, ln q_c) profile |

## Runs

One seed per arm (Shuyan 2026-10-19: one seed shows the learning trend; the next step is a simple
model-mismatch experiment, since nominal-car-only results say little):

| Arm | Seed | Threads | Why |
|---|---|---|---|
| SAC-FOP, state actor | 0 | 4 | the question |
| SAC-ZOP, state actor | 0 | 1 | the question |
| SAC-ZOP, per-lap actor | 0 | 1 | reference: what one constant pair per lap reaches |

All three at once on thesis-vm. Thread counts change no result (batch solves are bitwise identical
across thread counts).

## Position-dependence test (fixed now)

For a state-actor run at a checkpoint, on its 20 validation laps: each lap's deterministic ln μ and
ln q_c over the lap (s > 0) give (a) the within-lap spread p90 − p10 and (b) the profile on a common
arc-length grid (0.05 m); repeatability is the median Pearson correlation of the profiles between
pairs of laps. A parameter is **position dependent** at that checkpoint if the median spread is at
least 0.20 (about ±10 %) **and** the median repeatability at least 0.80.

An arm **learns a position-dependent parameter** if its seed-0 run is position dependent in ln μ or
in ln q_c at the last checkpoint (50 000). With one seed this is a trend, not a replicated result. Reported next to it: the same test at
every checkpoint, the mean profiles against the curvature, the laps and pass counts against the
per-lap actor and against the map's best constant pair in the box ((2.0, 12.59), 5.297 s, 20/20 on
the same starts).

Decision (Shuyan): if neither the SAC-FOP nor the SAC-ZOP state actor learns a position-dependent
parameter in this box, stop and write the thesis with μ alone.

## Compute

thesis-vm, `launch.sh`; the VM is stopped afterwards only if no other session's `exp-*` unit is
active.

## Supplement 2026-10-26: SAC-FOP to 100 000 steps

Written before any step of these runs. Shuyan 2026-10-26, while writing the SAC-FOP part of
Results 6.3-6.4: (1) the state-dependent SAC-FOP run again with everything as above except
100 000 training steps, to see whether longer training improves it; (2) the per-lap SAC-FOP actor
(one (μ, q_c) per lap, as the per-lap SAC-ZOP actor), also 100 000 steps, everything else as
above. No figures first; from the numbers she decides whether `fig:r_schedule` and
`fig:r_learning` change.

| Run | Algo / actor | Seed | Steps | Threads | Differs from the 50 000-step runs in |
|---|---|---|---|---|---|
| `fop_state_seed0_100k` | SAC-FOP, state | 0 | 100 000 | 4 | steps only |
| `fop_global_seed0_100k` | SAC-FOP, per-lap (latched per episode, lr_π 1e-3 as the per-lap SAC-ZOP actor) | 0 | 100 000 | 4 | new arm |

Platform, box, anchor (0.10, 10), reward, training starts, validation (20 n-only starts every
5 000 steps, 21 validations), checkpoints (all) and the position-dependence test are those above;
the code is `train2.py` / `ctrl2.py` unchanged (no shared module has changed since `5045be1`).
Launcher `launch_fop100k.sh`; both runs at once on thesis-vm (t2d-standard-16, as the 50 000-step
runs), about 0.58 s per step, about 16 h.

**Reconcile.** `train_steps` only ends the training loop (`leap_c/trainer.py`), so with the same
seed, code and machine type the first 50 000 steps of `fop_state_seed0_100k` must repeat
`fop_state_seed0`: every lap of validations 0-50 000 and every row of `train_episode_log.csv`
(wall clock aside) bitwise (`fop100k.py --stage compare`). If they do not, the first differing
checkpoint is reported, the 100 000-step run still stands as its own run, and Shuyan is told that
the 50 000-step numbers in the thesis then come from a different run.

**Reported (no figure; `fop100k.py --stage summary`).** Per checkpoint: laps inside (`track_012`),
mean lap over them, lap geometric means of μ and q_c, spread and repeatability of ln μ and ln q_c,
fallback laps, exit positions. At the last checkpoint, the statistics of LEDGER 12.3b with the same
definitions: fractions over every control step (run-up included) of μ and q_c within 5 % of the
box in ln, μ < 0.12, q_c < 1.2, q_c > 25, μ > 1 with q_c < 2; correlation of the mean profile with
|κ|; medians in s 4.0-4.5 m; for the per-lap actor its (μ, q_c) per lap. The reported checkpoint is
the last one (100 000), as for every learner of this protocol; the other checkpoints are listed,
not selected from. Comparisons: the 50 000-step SAC-FOP (6.267 s, 14/20), the SAC-ZOP actors
(5.274 / 5.282 s), the initial pair (7.452 s) and the map's best constant (5.297 s, §11; the finer
§14 map has (1.85, 25.12) 5.281 s). One seed each: a trend.

## Supplement 2026-11-20: seeds 1 and 2 of the four learners

Written before any step of these runs. Shuyan 2026-11-20: every learner in the thesis (Results
`tab:r_learning`, `fig:r_learning`, `fig:r_schedule`) has one seed; for completeness and reliability,
run seeds 1 and 2 of the same four learners with the seed-0 settings unchanged: SAC-ZOP 50 000
steps, SAC-FOP 100 000 steps. On the existing thesis-vm (16 cores), no extra machine, as fast as
the cores allow; pull the results, then power the VM off.

| Run | Algo / actor | Seeds | Steps | Threads | Same command as |
|---|---|---|---|---|---|
| `zop_state_seed{1,2}` | SAC-ZOP, state | 1, 2 | 50 000 | 1 | `zop_state_seed0` (`launch.sh`) |
| `zop_global_seed{1,2}` | SAC-ZOP, per-lap | 1, 2 | 50 000 | 1 | `zop_global_seed0` (`launch.sh`) |
| `fop_state_seed{1,2}_100k` | SAC-FOP, state | 1, 2 | 100 000 | 4 | `fop_state_seed0_100k` (`launch_fop100k.sh`) |
| `fop_global_seed{1,2}_100k` | SAC-FOP, per-lap | 1, 2 | 100 000 | 4 | `fop_global_seed0_100k` (`launch_fop100k.sh`) |

Only `--seed` differs from the seed-0 commands. The seed sets the network initialisation, the
action noise, the replay sampling and the training starts (`make_train_env(seed)`); the validation
starts stay 7000-7019 and every validation is the deterministic policy. Code: the VM tree of the
2026-10-26 push (`1a1ecbb`), checked file by file before the launch (463 files under `formal/`,
`external/leap-c/`, `src/`, sha256 identical to `git archive 1a1ecbb`); `launch_seeds.sh` is the only
new file and only starts the jobs. Machine type and thread counts as the seed-0 runs (t2d-standard-16;
SAC-FOP 4 batch-solver threads, SAC-ZOP 1).

**Schedule.** `launch_seeds.sh` (unit `exp-seeds-chain`): `fop_state_seed1_100k`,
`fop_state_seed2_100k`, `fop_global_seed1_100k` and the four SAC-ZOP runs at once (12 + 4 = 16
threads), `fop_global_seed2_100k` when the SAC-ZOP runs have ended. gce-autostop IDLE_MIN 20 as a
safety net. Expected about 16-18 h (state SAC-FOP 0.586 s per step with seed 0).

**Reported.** Every run at its last checkpoint (SAC-ZOP 50 000, SAC-FOP 100 000) and at 50 000 for
SAC-FOP (the step of `tab:r_learning`), with the statistics already used for seed 0 (laps inside
`track_012`, mean lap over them, lap geometric means of μ and q_c, within-lap spread and
repeatability, the position-dependence test, the 12.3b / 15.3b statistics, correlation of the mean
profile with |κ|). Then, per arm, seeds 0-2 side by side with the median and the range over seeds;
no checkpoint is selected; nothing is pooled across arms. A seed-0 result is called replicated if
seeds 1 and 2 agree with it in direction: inside counts, the order of the arms in lap time, and the
sign of the profile-curvature correlations. No seed is dropped.

## Supplement 2026-11-20 (b): the learners and the constant references on 60 test starts

Written after the seed 1-2 SAC-ZOP results were known and before any SAC-FOP 100 000-step result of
seeds 1-2, and before any test lap. **Why.** Until now one set of 20 starts (7000-7019) both
selected and reported: the best constant (1.85, 25.12) is the fastest admissible pair of 624 on
those starts, and its 20/20 is evidence from 20 laps only. The state SAC-ZOP seeds 1 and 2 peaked at
15 000 steps and drifted afterwards, so their last checkpoint is not their best validated one.

**Starts.** Test starts 8400-8459 (60): n ~ U[-0.02, 0.02], s and α nominal, the validation
distribution; never used before in the project (checked against the code and the ledger). Each
policy is driven once per start; nothing is selected on these starts.

**Policies.** For each of the twelve runs (four arms × seeds 0-2) and each budget (SAC-ZOP 50 000;
SAC-FOP 50 000 and 100 000) the last checkpoint and the checkpoint selected on the validation files
already written: more `track_012` laps inside, then the faster mean lap, then the earlier step (the
rule of `formal/mpcc_track_bound/eval3.py`). A selected step 0 is the initial pair. Learners are
driven as in their validations (ctrl2.py controller and fallback, deterministic actor loaded from
the checkpoint).

**References.** The map's 12 fastest admissible pairs (the best constant first) and the initial pair
(0.10, 10), driven on the map's controller (formal/mpcc_mu_qc_map_z100/ctrl.py). The ctrl2 controller
agrees with it at (1.85, 25.12) to 1e-6 s but not bitwise (laptop check 2026-11-20), so every
reference is driven on the controller the thesis used for it.

**Reconcile first.** On the VM, before any test lap: the checkpoints zop_state_seed0@50 000 (starts
7000, 7019), zop_global_seed1@50 000 (7000), fop_state_seed0_100k@50 000 (7000) against their
validation files, and (1.85, 25.12) on 7000 and 7008 and (0.10, 10) on 7000 against the map;
lap time, max |n|, `track_012` and step count bitwise, else the chain stops. (On the laptop the
constants and the per-lap actor reproduce bitwise, the state actors do not: the VM's CPU differs
and the state SAC-FOP actor amplifies 1e-7 differences into a different exit outcome.)

**Reported.** Per policy: laps inside of 60, mean lap over them, exits and their positions, the
one-sided 95 % upper bound of the exit rate, and the per-start pairing with the best constant and
with the initial pair (`formal/mpcc_margin_schedule/evaluate.paired`: mean lap gain on starts where
both are inside with a bootstrap interval, McNemar on the inside outcomes). Per reference constant:
the same, and its rank on the test starts against its rank on validation. Per arm seeds 0-2 side by
side; median and range; no seed dropped; selected and last both reported.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-11-20 | Supplement: seeds 1 and 2 of the four learners with the seed-0 settings, before any step of these runs; launcher `launch_seeds.sh` | Shuyan / Claude |
| 2026-11-20 | Supplement (b): test-start evaluation of the twelve runs and 13 constants on 8400-8459 (`test60.py`, `chain_test60.sh`), before any test lap | Shuyan / Claude |
| 2026-10-19 | Protocol written before any formal step | Shuyan / Claude |
| 2026-10-19 | One seed per arm instead of three, before any formal step | Shuyan |
| 2026-10-19 | μ box lower end 0.10 → 0.08, before any formal step: in the laptop smoke the anchor 0.10 on the box edge made the alignment's atanh infinite, the policy emitted NaN for ln μ and the fallback drove every lap; the alignment now refuses an anchor on the padded edge | Claude |
| 2026-10-26 | Supplement: SAC-FOP state actor to 100 000 steps and the per-lap SAC-FOP actor (100 000 steps), before any step of these runs; analysis script `fop100k.py` | Shuyan / Claude |
