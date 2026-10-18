# Protocol: MPCC lap performance against the contouring weight q_c, at mu = 0 and 0.10

Written 2026-10-18, before any formal lap of this folder was driven. Shuyan's request of
2026-10-18, after the lag-weight sweep (`formal/mpcc_lag_weight/`): sweep the weight of n² in the
stage cost at μ = 0 and μ = 0.1, then discuss whether q_c and μ should be learned together. The
range and the terminal rule are those of her first request of the same day: q_c ∈ [1, 30] in steps
of 0.2, one constant per lap, terminal weight of n_N² always 2 q_c, |n| slack weight 100, MPC bound
0.10 m, start s = −2 m only, on the VM.

## Controller

The platform of `formal/mpcc_track_bound` (`z100_smooth_b0p10`), with q_c as the only run-time
parameter (`qc.py`; fallback, lap statistics and constants imported from
`formal/mpcc_lag_weight/lag.py`):

    stage     q_c n² + 1 (s − θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ        (× dt = 0.1 per stage)
    terminal  2 q_c n_N² + 2 (s_N − θ_N)²

q_c = 10 is the platform's value; the reconcile drives q_c = 10 against the platform's μ-only
controller at both μ.

Note from the lag-weight sweep: with v_θ off its bounds, the optimal θ equals s at every interior
node and leads s_N by μ/(4 q_l) at the end, so the θ part of the cost reduces to −μ (s_N − s_0) −
μ²/(8 q_l). The progress term is therefore a reward of μ per metre of planned arc length at the end
of the horizon, traded against q_c n², 2 q_c n_N², the input-rate terms and the slack penalties. At
μ = 0 there is no such reward; the speed then comes from the initial guess and the warm start.

## Grid and start

- q_c ∈ {1.0, 1.2, …, 30.0} (146 values, 10 included), passed as float32; μ ∈ {0, 0.10}
  compiled per solver (μ stored as float32(μ)).
- One lap per (μ, q_c) from start seed 0: s = −2 m, n = α = 0, at rest. 292 sweep laps plus 4
  reconcile laps.

## What is reported (no selection, no decision rule)

As in `formal/mpcc_lag_weight/PROTOCOL.md`: per lap `track_012`, `pass_012`, lap time, largest
|n| (sub-steps and step ends), mean and 90th-percentile |n|, mean and maximum speed, largest
|a_lat|, planned lag and progress, failed solves and fallbacks, wall time; per μ the admissible
count, the fastest admissible q_c, the lap at q_c = 10 and the admissible run around 10; a figure of
lap time, largest |n| and mean |n| against q_c. Exploratory, one start: any value read off it is to
be confirmed on jittered starts before use.

## Compute

thesis-vm (t2d-standard-16), one thread per job: 2 μ × 7 shards + the reconcile = 15 jobs
(`launch.sh`); aggregated on the laptop from the pulled copy; the VM is stopped afterwards.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-18 | Protocol written before any formal lap | Shuyan / Claude |
