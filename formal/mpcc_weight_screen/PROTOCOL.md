# Protocol: MPCC design scans before learning — the slack weight z, then the cost weights one at a time

Written 2026-10-21, before any formal lap of this folder was driven. Shuyan's request of 2026-10-21:
supplementary experiments for the Results chapter that fix the MPCC and its learnable parameters
before SAC-FOP / SAC-ZOP. The story she wants to test:

1. scan the linear weight z of the soft constraints and choose a suitable z;
2. scan each weight of the cost function one at a time — not to find each weight's optimum, but to
   show which weights the lap time depends on, as the reason for learning (μ, q_c).

The outcome is reported as measured, whichever weights it singles out; the choice of the learnable
parameters stays Shuyan's.

## Controller (`ctrl_w.py`)

The platform of LEDGER §11 (`formal/mpcc_mu_qc_map_z100`): MPC bound 0.10 m, `smooth` profile
(tolerances 1e-6, tau_min 1e-3), SQP limit 200, exact Hessian, shifted warm start, N = 20 over
2 s, control step 0.1 s, plant 5 × 0.02 s sub-steps, nominal car. Changes:

- p_global = (μ, q_c, q_l, k_D, k_δ). Stage cost
  q_c n² + q_l (s − θ)² + k_D · 0.005 dD² + k_δ · 0.025 dδ² − μ v_θ, terminal 2 q_c n_N² + 2 q_l (s_N − θ_N)².
  The input-rate weights are r_D = 0.005 k_D and r_δ = 0.025 k_δ; the multipliers keep each fixed term's
  expression of `qc.export_qc_ocp` unchanged at its nominal value. Nominal: μ 0.10, q_c 10, q_l 1,
  r_D 0.005, r_δ 0.025 (the leap-c MPCC defaults).
- z: linear slack weight of all five soft constraints (a_long, a_lat, |n|, D, δ), one compiled solver
  per z; quadratic slack weight 0.001 unchanged.
- Fallback: `formal/mpcc_mu_qc_map_z100/ctrl.py`'s, on the same z (level 1 re-solves at μ 0.10,
  q_c 10, then the last plan, then the brake).
- Per control step the lap record also keeps the primary solve's SQP iterations and time and the
  plan's largest slack per soft constraint (stages 1 … N−1).

Laptop checks (2026-10-21, before this protocol was committed):

- z = 100 with nominal q_l, r_D, r_δ repeats §11's seed-0 laps **bitwise**: (0.10, 10) 7.4590595049 s,
  (2.0, 12.5893) 5.2963032271 s, (0.35, 1) 5.6793194652 s.
- At z = 100 the plan's slacks sit at 1.0e-4 when no constraint needs relaxing, which is
  tau_min / (dt · z) = 1e-3 / (0.1 · 100) — the interior-point offset of the slack.
- Probe, seed 0 only (not formal): at (0.10, 10), r_D × 0.1 / × 10 → 7.179 / 7.878 s, r_δ × 0.1 / × 10 →
  7.315 / 11.636 s, q_l × 0.1 / × 10 → 7.448 / 7.456 s (nominal 7.459); at (2.0, 12.59), r_D → 5.204 / 5.588 s,
  r_δ → 5.271 (exits) / 5.326 s, q_l → 5.250 (exits) / 5.271 (exits) s (nominal 5.296).
- z probe, seed 0 only (not formal), pairs (0.10, 10) / (2.0, 12.59) / (0.6, 1):
  z 0.01: exit / exit / exit (|a_lat| 13.9 m/s² at a control instant already at (0.10, 10));
  z 0.1: 7.286 s / exit (50 failed solves) / exit; z 1: 7.435 / exit / exit; z 10: 7.452 / exit / exit;
  z 100: 7.459 / 5.296 / exit (§11); z 1000: 7.456 / 5.297 / exit; z 10 000: 7.453 / 5.328 / 5.685 s inside.
  So the admissible set may keep growing above z = 100 at high μ and low q_c; z\* below only asks
  for exactness on the pairs admissible at both z and 10 000, and the admissible set per z is reported.
  Low z costs 30-80 s per lap (up to 56 failed solves, 130-150 SQP iterations per step).
- Memory: one process rebuilding six z solvers stays at 2.3 GB resident (no growth per build); jobs are
  capped at 4 GB.

## Starts and rule

As §11: seed 0 (s = −2 m, n = α = 0, at rest) and the 20 validation starts 7000–7019 (n ~ U[−0.02,
0.02] m, s and α nominal). Rule `track_012`: completed, no timeout, not reversing, |n| ≤ 0.12 m at
every sub-step; failed solves are taken over by the fallback and reported, not ruled. A cell is
**admissible** if all 20 validation laps are inside; its lap is the mean over the 20.

## Part A — slack weight z

- z ∈ {10^(k/2), k = −4 … 8} = 0.01, 0.0316, 0.1, 0.316, 1, 3.16, 10, 31.6, 100, 316, 1000, 3162, 10 000
  (13; 0.1 is the leap-c default, 100 the platform since §11).
- (μ, q_c) ∈ {0.10, 0.20, 0.35, 0.60, 1.0, 2.0} × {1, 3.1623, 10, 30} (24 pairs, all on the §11 grid, so the
  504 laps at z = 100 must repeat §11 bitwise); q_l, r_D, r_δ nominal.
- 13 × 24 × 21 = 6552 laps.

Reported per z: admissible pairs (of 24) and inside laps; on the admissible laps the largest |a_lat|,
|a_long|, |n| at the control instants and at the sub-steps, and the number of laps with |a_lat| > 4 at a
control instant; median plan slack per constraint; per-pair mean lap against z = 10 000; exits; failed
solves per lap; SQP iterations and solve time per step.

**z\* (fixed now).** z\* is the smallest grid value from which every larger grid value also satisfies
both: (a) no admissible lap exceeds |a_lat| = 4.04 m/s² (1 % above the limit) at a control instant;
(b) every pair admissible at both z and 10 000 has its mean lap within 20 ms of that at 10 000 (§11's
median start-to-start standard deviation was 19 ms). The platform keeps z = 100 if z\* ≤ 100 (every later
experiment was run with 100); otherwise the result goes to Shuyan before anything else is changed.

## Part B — cost weights one at a time

- Three base points (z = 100, q_l 1, r_D 0.005, r_δ 0.025):
  `initial` (μ 0.10, q_c 10) = the learners' initial pair; `middle` (0.45, 10) = geometric middle of μ
  0.10 … 2.0; `best` (2.0, 12.5893) = the fastest constant pair of §11.
- Each of μ, q_c, q_l, r_D, r_δ in turn is multiplied by 10^(k/10), k = −10 … 10 (21 factors, 0.1 … 10, the same
  two decades for every weight), the others held at the base; terminal weights stay tied (2 q_c, 2 q_l).
  The base point is driven once per base.
- 3 × (5 × 20 + 1) × 21 = 6363 laps.

Reported per base and weight: the curve of mean lap and inside count over the 21 factors; over the
admissible factors the lap span (max − min of the mean lap), the best gain over the base and the
largest loss; the local slope d lap / d ln w by a linear fit over k = −3 … 3 (factors 0.5 … 2) when all
seven are admissible; the Spearman correlation of mean lap with ln w; for q_l also the planned lead
max|θ − s| and the planned 2 s progress (the gauge check of Results 6.2 on this platform). The ranking
of the weights by lap span and by local slope at each base is reported; no threshold decides the
learnable set automatically.

## Compute

thesis-vm (t2d-standard-16), one thread per job, `chain.sh` (unit `exp-wscreen-chain`): reconcile, then
part A in 16 round-robin shards, then part B in 16. Jobs are ordered by z, so a shard compiles each z
once. `gce/stop_when_idle.sh` (IDLE_MIN 20) runs alongside; the VM is stopped after the pull only if no
other session's `exp-*` unit is active. Aggregation on the laptop:
`python -m formal.mpcc_weight_screen.screen --stage aggregate --root gce_results/thesis-vm/formal/mpcc_weight_screen`.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-21 | Protocol written before any formal lap | Shuyan / Claude |
