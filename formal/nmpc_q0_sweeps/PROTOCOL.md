# Protocol: Q[0] sweeps on the tracking NMPC

Written and committed before the formal runs. The code that implements every item is
`formal/common/nmpc.py` (platform, lap record, admissibility, selection rule) and
`formal/nmpc_q0_sweeps/sweep.py` (the three sweeps). Results are read with `analyze.py`.

## Platform

| Item | Setting |
|---|---|
| Controller | leap-c `race_car_q0` (`leap_c/examples/race_car/acados_ocp.py`, `param_interface="q0_only"`), unchanged |
| Horizon | N = 50 stages over T = 1.0 s; terminal arc-length target 3 m ahead (`sref_lookahead`) |
| Cost | NONLINEAR_LS, Gauss-Newton Hessian; W = (N/T) diag(Q, R), W_e = Qe / (N/T); Q = [Q[0], 1e-8, 1e-8, 1e-8, 1e-3, 5e-3], R = [1e-3, 5e-3], Qe = [5, 10, 1e-8, 1e-8, 5e-3, 2e-3] |
| Learnable parameter | Q[0], passed as sqrt(Q[0] N/T); box [0.01, 0.17]; leap-c default 0.10. Sweeps do not clip to the box |
| Dynamics in the OCP | Frenet bicycle model, discrete RK4 with 3 substeps per stage (`integrate_erk4`) |
| Constraints | u: derD in [-10, 10], derDelta in [-2, 2] (hard); a_long in [-4, 4] (soft), a_lat in [-4, 4], n in [-0.12, 0.12] (soft), D in [-1, 1], delta in [-0.40, 0.40]; soft-constraint weights zl = zu = 100, Zl = Zu = 1; loose soft box on n of +-12 |
| NLP solver | SQP, at most **50** iterations (leap-c and the acados example: 200), tol 1e-4 |
| QP solver | PARTIAL_CONDENSING_HPIPM, `qp_solver_ric_alg = 1` |
| Integrator type | DISCRETE (the RK4 above) |
| Warm start | the previous step's solution (`ctx` threaded through the lap); the first solve starts from leap-c's zero initializer; a failed solve is retried once from the initializer |
| Batch solver | 1 thread, 1 pre-allocated solver (leap-c defaults: 4 and 256); a batch-1 solve is bitwise identical either way (`reconcile.py`) |
| Plant | `RaceCarEnv` with the MPC's own vehicle parameters (curriculum stage 2): one RK4 step per control step |
| Control step | dt = 0.02 s, at most 1000 steps (20 s) |
| Track | leap-c default track, length 8.710 m; the car starts at s = -2 m, standing |
| Reward | 120 per metre of progress (paid only while v > 0) - 186 per second + 30 on completion - 150 on leaving the track |
| Floating point | every lap is deterministic; one OpenMP thread per process; all formal runs on the same VM type |

Apart from the iteration limit, these solver settings are those of the development runs that
used this controller (the lap-constant and state-dependent SAC-FOP runs and the schedule
sweeps). With leap-c's 200 iterations, the fixed-Q[0] laps from the un-jittered start
reproduce those runs (`reconcile.py`, parts 1 and 2): Q[0] = 0.10 gives score 100.72 (old 100.7),
Q[0] = 0.16 gives 6.38 s and 131.51 (old 6.38 s, 131.5), Q[0] = 0.0196 gives 6.92 s (old 6.92 s),
Q[0] = 0.17 leaves the track after 2.40 s (old 2.40 s).

## Starts and vehicles

- Start = the leap-c start [s, n, alpha] = [-2, 0, 0], v = 0, with n and alpha drawn from
  U[-0.02, 0.02] m and U[-0.05, 0.05] rad (s is not jittered; same jitter as the MPCC
  platform), using the environment's own generator seeded with the start seed.
- Validation starts: seeds 1000-1004 (5). Used only to select.
- Test starts: seeds 2000-2004 (5). Used only to report.
- Vehicle starts: seeds 3000-3004, the same 5 starts on every vehicle.
- The un-jittered start is run for every fixed Q[0] as a link to the old single-start numbers.
  It is not part of selection or reporting.
- Vehicles of the per-vehicle sweep: Cm1, Cr0, Cr2 each scaled by U[0.90, 1.10], drawn once
  with seed 20261004 (the first 3 of this draw are used):

  | car | Cm1 | Cr0 | Cr2 |
  |---|---|---|---|
  | car00 | 0.9098 | 0.9813 | 1.0246 |
  | car01 | 1.0866 | 0.9174 | 1.0901 |
  | car02 | 0.9512 | 1.0913 | 1.0957 |

  The range matches the largest test perturbation (+-10 %) of the MPCC protocol.

## Admissible lap

A lap passes when it is completed (s passes the finish line), the car never leaves the
track (|n| <= 0.17 m at every control step, the environment's own check), never moves
backwards (no step with v < 0), and finishes within 20 s.

**Solver status.** The protocol asked for "no solver failure". On this platform every lap
contains non-converged solves: about 10 % of the steps stop at the 200-iteration limit
(acados status 2) and a few end in a QP failure (status 4), at every Q[0] including the leap-c
default, and the laps still complete normally. The strict clause therefore rejects every lap.
Measured on 4 laps (1294 steps): a converged solve needs 7 SQP iterations (median; 95 % within
18, 99 % within 37, at most 143). A status-2 step failed twice, warm-started and again from
leap-c's cold-start retry, i.e. 400 iterations and about 0.6 s, against 19 ms for a converged
step; its returned iterate is far from converged (stationarity residual median 2e-2, 90th
percentile 0.2, tol 1e-4; dynamics defect median 4e-3) but satisfies the inequalities. The
status-4 steps return a diverged iterate (residuals up to 1e19), whose first control is
clipped to the input bounds by the plant. About 80 % of the computing time of a lap goes into
the non-converged 11 % of the steps.
The iteration limit is 50 because of these numbers (Shuyan, 2026-10-04): it cuts 0.6 % of the
solves that would converge, makes the lap about 2.7 times cheaper, and makes a SAC-FOP update
(batch 64) 2.7 times cheaper (4.9 s to 1.8 s on the laptop), while the share of batch samples
whose solves both succeed drops from 80.4 % to 78.1 %. `reconcile.py` part 3 records how the
reference laps change between 200 and 50 iterations.

Each lap records the count of each status, and three rules are computed:

| Rule | Definition |
|---|---|
| `pass_track` | the conditions above; solver status recorded, not gating |
| `pass_no_qp_fail` | `pass_track` and no status other than 0 and 2 |
| `pass_strict` | `pass_track` and every solve returned status 0 |

Selection inside the sweeps uses `pass_track`. Which rule is primary in the thesis is an
open decision; `analyze.py` reports every result under all three.

Lap time = the interpolated time at which the arc length passes the finish line, counted
from the standing start. The line-to-line time (s = 0 to s = 8.71 m) is recorded as
`flying_time`.

## Selection rule

The same rule selects every constant and every schedule: first the higher pass rate, then
the lower mean lap time over the passing laps; ties go to the smaller mean Q[0].

## The three sweeps

**Fixed Q[0] (run `fixed`).** Q[0] = 0.010, 0.015, ..., 0.170 (33 values), nominal vehicle,
on the 5 validation starts, the 5 test starts and the un-jittered start. The validation
constant is selected on the validation starts and reported on the test starts. The constant
frontier (no other constant has a higher pass rate and a lower mean lap time) is reported on
the test starts.

Supplement, outside the requested grid (run `fixed_above_box`): Q[0] = 0.175, ..., 0.250
(16 values) on the same starts, reported separately, so the box can be judged from above
as well.

**Straight / corner schedule (run `schedule`).** Q[0] = q_straight while the curvature
`lead` metres ahead of the car is below 0.5 (the track is 0 or +-4), else q_corner. The
switch is a single step, no rate limit.
1. Round 1, validation starts: q_straight and q_corner each on 0.01, 0.03, ..., 0.17,
   q_straight != q_corner (72 schedules), lead 0.2 m.
2. Round 2, validation starts: q_straight and q_corner each within +-0.02 of the round-1
   winner in steps of 0.01 (inside the box), at leads 0.0, 0.2 and 0.4 m, constants excluded.
3. The winner over rounds 1 and 2 is reported on the test starts (and the round-1 winner as
   well when it differs), and compared with the validation constant of the fixed sweep on
   the same test starts.

**Per-vehicle constant (run `per_vehicle`).** The 33 values of the fixed sweep on each of the
3 vehicles, 5 starts each. Per vehicle: the best constant chosen on all 5 starts (an
optimistic ceiling) and, out of sample, chosen on starts 3000-3001 and reported on
3002-3004. Each is compared with the validation constant of the fixed sweep on the same
vehicle and starts.

## Statistics

Pass rates with Wilson 95 % intervals. Lap-time comparisons are paired by start (and
vehicle), over the starts where both policies pass, with a bootstrap 95 % interval of the
mean difference (10 000 resamples, seed 0). The unit is the start. With 5 starts a pass rate
of 5/5 has the Wilson interval 0.57-1.00, so these sweeps locate the landscape and cannot
show small differences in pass rate; that needs the larger start sets planned later.

## Budget

About 1750 laps at about 10 s of one core each (5 core-hours); run on the GCE VM
(t2d-standard-16), one process per sweep, one single-threaded worker per lap.

## Changes

- 2026-10-04, before any formal result was read: Shuyan reduced the sizes from 30
  validation / 30 test starts, 10 vehicles x 10 starts to 5 / 5 starts and 3 vehicles x 5
  starts. The first launch with the old sizes (commit 86e8afe) was stopped after about 10
  minutes; its partial output is kept on the VM as `*_30starts_stopped/` and is not analysed.
- 2026-10-04, after the 5-start sweeps had finished with 200 iterations (commit 9e3b148) and
  before their results were read: Shuyan set the SQP iteration limit to 50. Those runs are kept
  as `*_maxiter200/` and are reported only as a comparison of the two limits; the formal
  sweeps are the 50-iteration runs.
