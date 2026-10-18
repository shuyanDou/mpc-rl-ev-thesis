# Protocol: MPCC lap performance against the lag weight q_l

Written 2026-10-18, before any formal lap of this folder was driven. Shuyan's request of
2026-10-18: sweep the weight of the lag error (s − θ)² in the stage cost over [0.1, 10] in steps
of 0.2, one constant per lap (no straight/corner schedule), the terminal weight of
(s_N − θ_N)² always twice the stage weight, |n| slack weight z = 100, MPC bound 0.10 m, from the
original start s = −2 m only, on the VM. (A first message named the contouring weight of n²,
range [1, 30]; Shuyan corrected it to the lag weight before any formal lap.)

## Controller

The platform of `formal/mpcc_track_bound` (MPC bound 0.10 m, linear slack weight 100 on |n|,
`smooth` solver profile, SQP limit 200, exact Hessian, shifted warm start, fallback unchanged),
with q_l as the only run-time parameter (`lag.py`):

    stage     10 n² + q_l (s − θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ        (× dt = 0.1 per stage)
    terminal  20 n_N² + 2 q_l (s_N − θ_N)²

All constraints, solver options, plant, fallback and lap rules are those of
`formal/mpcc_track_bound/PROTOCOL.md` (platform `z100_smooth_b0p10`). q_l = 1 is the platform's
value; the reconcile drives q_l = 1 against the platform's μ-only controller at every μ.

## The progress weight μ (Claude, 2026-10-18)

Shuyan's stage cost has no −μ v_θ term. A laptop check (q_c sweep code, q_l = 1, 2026-10-18)
showed that the car still completes the lap without it (11.927 s, mean 0.73 m/s, |n| ≤ 0.022 m),
because moving along the centre line at constant speed with θ following s costs almost nothing:
the speed then comes from the initial guess (target 1.2 m/s) and the warm start, not from the
cost. μ is therefore kept as a compile-time constant per lap and swept at five levels, μ = 0
being the cost exactly as written:

| μ | Why |
|---|---|
| 0 | Shuyan's cost as written (no progress term) |
| 0.10 | the platform default and the fallback's μ |
| 0.20 | middle of the region where every constant stays inside 0.12 m |
| 0.241 | fastest constant inside 0.12 m on all 80 validation + test starts |
| 0.35 | the validation-selected constant of phase 2 (58/60 test laps inside) |

## Grid and start

- q_l ∈ {0.1, 0.3, …, 9.9} (50 values, step 0.2 from 0.1) plus 1.0 (platform) and 10.0 (the
  range end, which the steps from 0.1 do not hit): 52 values. q_l is passed as float32.
- One lap per (μ, q_l) from start seed 0: s = −2 m, n = α = 0, at rest (no jitter). The closed
  loop is deterministic, so one lap is the whole answer for that start. 260 sweep laps plus 10
  reconcile laps.

## What is reported (no selection, no decision rule)

Per lap: `track_012` (completed, |n| ≤ 0.12 m at every plant sub-step, no timeout, never v < 0),
`pass_012`, lap time, largest |n| (sub-steps and step ends), mean and 90th-percentile |n| on the
lap, mean and maximum speed, largest |a_lat|, the planned lag (largest |s − θ| over the horizon,
lap mean and maximum), planned 2 s progress of s and of θ, v_θ saturation, failed solves and
fallbacks, wall time. Per μ: admissible count, fastest admissible q_l, the lap at q_l = 1 and
the admissible run of q_l around 1. Figure: lap time, largest |n| and planned lag against q_l.

This is an exploratory sweep from one start; any choice of q_l made from it is to be confirmed
on jittered starts before it is used.

## Compute

thesis-vm (t2d-standard-16), one thread per job: 5 μ × 3 shards + the reconcile = 16 jobs
(`launch.sh`). Output `output/formal/mpcc_lag_weight/`; aggregated on the laptop from the pulled
copy (`sweep --stage aggregate --root gce_results/thesis-vm/formal/mpcc_lag_weight`). The VM is
stopped afterwards.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-18 | Protocol written before any formal lap; parameter corrected from q_c to q_l before any formal lap | Shuyan / Claude |
