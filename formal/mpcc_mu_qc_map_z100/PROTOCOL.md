# Protocol: the constant (μ, q_c) map with every soft constraint's linear slack weight at 100

Written 2026-10-18, before any formal lap of this folder was driven. Shuyan's decisions of
2026-10-18, after the first map (`formal/mpcc_mu_qc_map/`, LEDGER §9):

- every soft constraint needs a large enough linear penalty, otherwise it acts as no constraint:
  the linear slack weights of a_long, a_lat, D and δ go from 0.1 to 100 (|n| already had 100);
- excesses between control instants are not treated for now (no margin is added);
- a failed solve does not count as long as the plant's path is admissible (`track_012`);
- a_lat is not added to the admissibility rule;
- laptop smoke test first, then the map again on the new platform on thesis-vm with all 16 cores;
  then decide on the new map whether to learn one parameter or two, and the box.

## Why (from the first map and the code)

Every stage cost, slack penalties included, is multiplied by dt = 0.1 (acados `cost_scaling`), so
the old weight 0.1 is 0.01 per unit of violation and stage. An L1 penalty reproduces the hard
constraint only if this exceeds the constraint's multiplier; with HPIPM's tau_min = 1e-3 a slack also
settles near tau / (dt z) = 0.1 constraint units even when it is not needed. On the first map the
fastest pairs reached |a_lat| 6.8 m/s² (contiguous best) and 9.0 m/s² (fastest island), while
a_long stayed ≤ 3.6 m/s² and D, δ never reached the plant's saturation.

## Controller (`ctrl.py`)

`formal/mpcc_contour_weight/qc.py`'s OCP unchanged (platform `z100_smooth_b0p10`: MPC bound
0.10 m, `smooth` profile, SQP limit 200, exact Hessian, shifted warm start; stage
q_c n² + (s − θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ, terminal 2 q_c n_N² + 2 (s_N − θ_N)²), then the
linear slack weights of all five soft constraints set to 100; quadratic slack weights unchanged
(0.001). Fallback: the same platform at (μ 0.10, q_c 10), then the last plan, then the brake.

## Laptop smoke (2026-10-18, before this protocol was committed)

- `slack_l1=None` (old weights) repeats §9's seed-0 laps bitwise: (0.22, 1.9953) 5.5421196195 s,
  (0.32, 3.9811) 5.1629895040 s, (0.10, 10) 7.3116574463 s.
- New platform, seed 0, 33 laps over μ 0.10–1.2 and q_c 1–30: a_lat at every control instant
  ≤ 3.99 m/s² except one node of one exit lap (4.29); sub-step maxima up to 4.33 m/s²; 4 failed solves
  (fallback level 1). Laps still improve with μ well past 0.35 (q_c 10: 0.22 6.520 s, 0.45 5.698,
  0.8 5.474, 1.2 5.386 s); exits only at high μ with low q_c ((0.6, 1), (0.8, 1), (1.2, 2)).
  Hence the μ grid is extended.

## Grid

- μ: §9's 0.10, 0.11, …, 0.35 (26, for a cell-by-cell comparison with the first map) plus 0.40,
  0.45, 0.50, 0.60, 0.70, 0.80, 1.0, 1.2, 1.5, 2.0 (10, roughly even in ln μ): 36 values.
- q_c: §9's 16 values (10^(k/10), k = 0…14, and 30).
- 576 pairs.

## Starts and rules

As §9: `seed0` (s = −2 m, n = α = 0) and `val` (seeds 7000–7019, n ~ U[−0.02, 0.02] m, s and α
nominal). `track_012` is the rule; safe pair = 20/20; fastest pair = most validation passes, then the
lowest mean validation lap. a_lat at the control instants and at the sub-steps is reported, not ruled.

## Reported for the decision (no automatic decision)

As §9, with the analysis in (ln μ, ln q_c) normalised to the grid (ln μ over ln 0.1 … ln 2, ln q_c over
0 … ln 30): safe region and contiguous ceiling per q_c, fastest pair, smoothness (quadratic fit,
residuals, neighbour steps), active-subspace direction (iso-lap slope d ln μ / d ln q_c) against the
slope of the safe boundary; a cell-by-cell comparison with §9 on the shared 416 pairs.

## Compute

thesis-vm (t2d-standard-16), all 16 cores (session thesis-27's runs were stopped 17:09 UTC), one
thread per job: `chain.sh` runs the reconcile, then 16 seed-0 shards (576 laps), then 16 validation
shards (11 520 laps). Aggregated on the laptop; the VM is stopped afterwards only if no other
session's `exp-*` unit is active.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-18 | Protocol written before any formal lap; μ grid extended to 2.0 after the laptop smoke | Shuyan / Claude |
