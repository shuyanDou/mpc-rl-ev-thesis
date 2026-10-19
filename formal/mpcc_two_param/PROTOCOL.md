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

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-19 | Protocol written before any formal step | Shuyan / Claude |
| 2026-10-19 | One seed per arm instead of three, before any formal step | Shuyan |
| 2026-10-19 | μ box lower end 0.10 → 0.08, before any formal step: in the laptop smoke the anchor 0.10 on the box edge made the alignment's atanh infinite, the policy emitted NaN for ln μ and the fallback drove every lap; the alignment now refuses an anchor on the padded edge | Claude |
