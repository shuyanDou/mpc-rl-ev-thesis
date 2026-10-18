# Protocol: the constant (μ, q_c) map of the MPCC

Written 2026-10-18, before any formal lap of this folder was driven. Shuyan's request of
2026-10-18, after the contouring-weight sweep (`formal/mpcc_contour_weight/`):

1. a two-dimensional constant sweep, μ 0.10–0.35 in steps of 0.01 (26) × q_c 1–30 on a log grid
   (about 16 values), from the start s = −2 m only;
2. a check of the promising region on 20 perturbed validation starts, to confirm the safe boundary
   and the fastest constant pair (one start has steps and cannot select). Shuyan's supervisor: the
   perturbation is on n only, because the race start has the same heading and the same longitudinal
   position every time; only the lateral offset differs;
3. then decide how many parameters to learn: if the safe region is smooth in some direction, learn μ
   and q_c together (q_c through ln q_c, to be decided on these results); if the lap depends mainly on
   one combination, learn only that one. The μ-only controller is no longer a reference (Shuyan:
   "当它不存在").

## Controller

`formal/mpcc_contour_weight/qc.py` unchanged: the platform `z100_smooth_b0p10` (MPC bound 0.10 m,
|n| slack weight 100, `smooth` profile, SQP limit 200, exact Hessian, shifted warm start, fallback
unchanged) with

    stage     q_c n² + 1 (s − θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ        (× dt = 0.1 per stage)
    terminal  2 q_c n_N² + 2 (s_N − θ_N)²

q_c is the run-time parameter (float32), μ is compiled per solver (float32(μ)).

## Grid

- μ ∈ {0.10, 0.11, …, 0.35}: 26 values.
- q_c ∈ {10^(k/10) : k = 0, …, 14} ∪ {30}: 1, 1.2589, 1.5849, 1.9953, 2.5119, 3.1623, 3.9811,
  5.0119, 6.3096, 7.9433, 10, 12.589, 15.849, 19.953, 25.119, 30 (16 values; ten per decade, so it
  contains 1 and 10; the end 30 added because 10^1.5 = 31.6 is outside the requested range). Rounded to
  4 decimals.
- 416 pairs.

## Starts

| Set | Seeds | Initial state | Use |
|---|---|---|---|
| `seed0` | 0 | s = −2 m, n = 0, α = 0, at rest | step 1: the map from the original start |
| `val` | 7000–7019 (20) | s = −2 m, **n ~ U[−0.02, 0.02] m**, α = 0, at rest | step 2: safe boundary and fastest pair |

The validation starts use the environment's jitter with half-widths (s, n, α) = (0, 0.02, 0): the
same three uniform draws as every earlier validation start, so each seed has the same n as before
and α = 0 instead of its earlier U[−0.05, 0.05] draw. No test starts are driven under this protocol.

Step 2 drives the whole grid, not a region read off step 1: one start has steps (a region chosen on it
would carry its noise), and the safe boundary needs both sides. 8320 laps.

## Rules

- `track_012` (completed, |n| ≤ 0.12 m at every plant sub-step, no timeout, never v < 0) is the
  admissibility rule; `pass_012` (also no solver failure, no fallback) is reported.
- Safe pair: 20/20 `track_012` on the validation starts.
- Fastest constant pair: most `track_012` validation laps, then the lowest mean validation lap over
  them; ties to the smaller μ, then the smaller q_c.

## What is reported for step 3 (analysis, no automatic decision)

- Per pair: seed-0 lap and rule; validation pass counts, mean / min / max lap over the passing starts,
  largest |n|, mean |n|, failed solves.
- Maps of lap time and pass count over (μ, ln q_c); the safe region and its boundary.
- Smoothness inside the safe region: a quadratic fit of the mean validation lap in (μ, ln q_c) (R²,
  residual size) and how many grid neighbours differ by more than 50 ms against the fit's prediction.
- One combination or two: the active-subspace eigenvalues of the fitted lap's gradient over the safe
  region, in coordinates scaled to the grid ranges (μ over 0.10–0.35, ln q_c over 0–ln 30); the
  dominant direction is reported as (Δμ, Δln q_c) and compared with the direction of the safe
  boundary.

## Compute

thesis-vm (t2d-standard-16), one thread per job: step 1 in 16 shards, then step 2 in 16 shards
(contiguous chunks of the job list ordered by μ, so each shard compiles at most a few μ). `chain.sh`
runs both unattended; aggregated on the laptop from the pulled copy; the VM is stopped afterwards.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-18 | Protocol written before any formal lap | Shuyan (supervisor: n-only perturbation) / Claude |
