# Protocol: the constant (μ, q_c) map at z = 0.1 and z = 100 on all five soft constraints, uniform μ grid

Written 2026-10-25, before any formal lap of this folder was driven. Shuyan's request of 2026-10-25:
drop the comparison with z = 100 on the track bound alone (formal/mpcc_mu_qc_map, LEDGER §9) from the
thesis; panel (a) of the map figure becomes the map with the leap-c default z = 0.1 on all five soft
constraints, panel (b) the map with z = 100 on all five, panel (c) the mean lap of the pairs
admissible in (b). All three on one uniform μ axis, 0.10 to 2.00 in steps of 0.05, with no region left
unevaluated. Everything else as in the earlier map (LEDGER §11). The thesis text is not changed by this
experiment; the figure is drawn to a new file.

## Controller (unchanged from §11)

`formal/mpcc_mu_qc_map_z100/ctrl.py`: `Z100Planner(mu, slack_l1=z)`, i.e. qc.py's OCP (MPC bound
0.10 m, `smooth` profile with tolerances 1e-6 and tau_min 1e-3, SQP limit 200, exact Hessian, shifted
warm start, N = 20 over 2 s; stage q_c n² + (s − θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ, terminal
2 q_c n_N² + 2 (s_N − θ_N)²; μ compiled in as float32(μ), q_c the run-time parameter) with the linear
slack weight of all five soft constraints set to z; quadratic slack weight 0.001. Fallback:
ctrl.py's, on the same z (re-solve at μ 0.10, q_c 10, then the last plan, then the brake). Plant: the
nominal car, control step 0.1 s in five 0.02 s substeps.

## Grid, starts, rule

- z ∈ {0.1, 100}, the same on a_long, a_lat, |n|, D, δ.
- μ = 0.10, 0.15, …, 2.00 (39 values); q_c = §11's 16 values (10^(k/10), k = 0…14, and 30).
- Starts as §11: seed 0 (s = −2 m, n = α = 0, at rest) and 20 validation starts 7000–7019
  (n ~ U[−0.02, 0.02] m, s and α nominal). The figure uses the validation laps.
- Rule `track_012` (completed, |n| ≤ 0.12 m at every substep, no timeout, no reversing); a pair is
  admissible when all 20 validation laps are inside; failed solves are reported, not ruled.
- 2 × 39 × 16 × 21 = 26 208 laps.

## Checks

- Reconcile (chain stage 1, must be bitwise or the chain stops): z = 100 seed-0 laps of §11 at
  (0.10, 10) 7.4590595049 s, (2.0, 12.5893) 5.2963032271 s, (0.35, 1) 5.6793194652 s.
- At aggregation: every z = 100 lap at a μ that §11 also drove (16 of the 39 values: 0.10–0.50 in
  steps of 0.05, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0) is compared with §11's lap of the same pair and
  start; the count of bitwise-equal laps is reported.
- Laptop smoke (2026-10-25, before this protocol was committed): reconcile 3/3 bitwise; a two-block
  run (z 0.1 μ 2.0 and z 100 μ 0.10, one q_c, two starts) ran through the claim queue; z = 0.1 at
  μ 2.0 takes 60–77 s per lap with 53–58 failed solves.

## Reported (no decision is taken from this map)

Per z: admissible pairs, the contiguous region from μ = 0.10 per q_c (ceiling), isolated admissible
pairs, non-admissible pairs with 0/20 and with 1–19/20 laps inside, exits, failed solves per lap,
inside laps with |a_lat| > 4 m/s² at a control instant, the fastest admissible pair and the range of
admissible laps. Figure: three heat maps in the style of
`thesis-paper/figure/results/make_weight_map_figures.py` (`fig_weight_maps`), drawn to
`figure/results/fig_weight_maps_two_z.pdf`.

## Compute

thesis-vm (t2d-standard-16), one thread per job, `chain.sh` (unit `exp-maptwoz-chain`): the reconcile,
then 16 shards that take (z, μ) blocks (16 q_c × 21 starts each, one compiled controller per block) from a
shared claims directory, heaviest first (z = 0.1, high μ). Estimated 7–8 h (z = 0.1 laps ~10–46 s by μ
in the weight screen, z = 100 ~4.5 s). gce/stop_when_idle.sh (IDLE_MIN 20) alongside; the VM is stopped
after the pull only if no other session's exp-* unit is active.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-25 | Protocol written before any formal lap | Shuyan / Claude |
