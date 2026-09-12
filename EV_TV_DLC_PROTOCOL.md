# EV torque-vectoring DLC experiment protocol

**Status: PAUSED by the author on 2026-09-03.** Do not launch experiments or continue
implementation until the author explicitly selects a next step in
[`PLAN_2026-09-03_EV_TV_DLC_STEP_BY_STEP.md`](PLAN_2026-09-03_EV_TV_DLC_STEP_BY_STEP.md).

This document records the frozen scientific protocol. It supersedes
`PLAN_2026-09-03_diagnostic.md` for day-to-day work.  The diagnostic plan and all
miniature-race-car results remain archived; no new mini-car experiment is in scope.

## Thesis claim and research questions

Working title:

> Comparative Evaluation of MPC, Reinforcement Learning, and Residual MPC--RL for
> Torque-Vectoring Control of an Over-Actuated Electric Vehicle in a Double-Lane-Change
> Manoeuvre

The thesis compares pure MPC, pure SAC, and residual SAC+MPC under the same full-size
EV plant, reference, longitudinal speed loop, actuator limits, and evaluation code.

1. Compare completion, tracking, stability, and computation in the nominal DLC.
2. Measure the incremental effect of enabling direct-yaw-moment torque vectoring.
3. Measure zero-shot degradation under low friction and reduced tyre cornering stiffness.

The result matrix is the stopping condition.  A learned controller is not required to
beat MPC.  CarMaker, additional hybrid architectures, a 23-state body model, energy
optimisation, and new LEAP-C mini-car runs are explicitly out of scope.

## Locked plant and controller contract

- Plant state: `[X, Y, psi, vx, vy, yaw_rate, steering_angle]` in SI units.
- Lateral command: `[steering_rate, requested_yaw_moment]`.
- A shared PI speed loop requests total longitudinal force; it is not part of the method
  comparison.
- The nonlinear plant is a four-contact-patch double-track model with static vertical
  loads and combined-slip brush saturation.  Wheel-speed, roll, pitch, suspension, and
  dynamic load-transfer states are excluded.
- The MPC prediction model is a dynamic single-track model with linear lateral tyres and
  direct yaw moment.  This deliberate fidelity gap is part of the plant/model mismatch.
- The allocator maps requested total longitudinal force and yaw moment to four bounded
  wheel torques.  TV-off forces zero requested yaw moment and equal left/right torques.
- If official ISO 3888-1 geometry cannot be verified, the experiment is named
  `ISO 3888-1-inspired DLC` in code, figures, and prose.

## Locked evaluation matrix

- Methods: `mpc`, `sac`, `residual_sac_mpc`.
- Torque vectoring: `off`, `on`.
- Plant conditions: nominal; `mu=0.7`; front/rear cornering stiffness scaled by `0.8`.
- Learned methods train only on the nominal plant.
- Three training seeds per learned method/TV mode and ten paired evaluation seeds.
- Preferred speed is 70 km/h.  If nominal TV-on MPC has less than 95% success, use the
  highest common speed in `{70, 60, 50}` km/h meeting that threshold.

Every episode record must include configuration identifiers, training/evaluation seeds,
completion, tracking and stability KPIs, tyre utilisation, commanded/achieved yaw moment,
controller timing, and the Git commit when available.

## Time and change budget

Work is budgeted at six focused hours per day, six days per week.  Engineering is capped
at 150 focused hours.  M1 (plant) is 36 h, M2 (MPC) 40 h, M3 (evaluation) 12 h, and
M4--M5 (learning and final experiments) 56 h.  A phase exceeding its estimate by 50%
must lose detail or training volume; it may not gain another controller or experiment.

From weeks 1--5, each workday reserves about 1.5 h for the thesis.  The experiment
matrix, rather than a positive hybrid result, triggers the experiment freeze.

## Implementation checkpoint (2026-09-03)

| Gate | State | Evidence |
|---|---|---|
| M0 scope and branch | complete | branch `ev-tv-dlc`; this locked protocol |
| M1 reference, tyre, allocator, plant | complete | unit tests plus `exp09_ev_plant_smoke.py` |
| M2 pure MPC | complete | 70 km/h TV-off/on both complete with zero solver failures |
| M3 environment and KPI pipeline | complete | common `DLCEnv`, episode CSV, manifests, plots |
| M4 learning interfaces | smoke passed | pure SAC and residual SAC both traverse train/validation/checkpoint loops |
| M5 formal statistics | smoke passed | 6-cell MPC matrix and paired bootstrap analysis |
| Formal learned-policy runs | not started | 12 runs: 2 methods x 2 TV modes x 3 seeds |
| Complete manuscript | in progress | title, RQs and methods retargeted to EV-DLC |

The single-seed MPC smoke is diagnostic evidence only.  It must not be presented as the
final statistical result.

## Reproducible commands

Run the fast gates before any training:

```bash
source activate.sh
pytest tests -q
python experiments/exp09_ev_plant_smoke.py
python experiments/exp10_ev_dlc_mpc.py --speed-kmh 70
```

Run a 20k throughput/reward smoke for each method and TV mode before scheduling the
formal jobs:

```bash
python experiments/exp11_ev_dlc_sac.py --method pure_sac --tv on --seed 0 --train-steps 20000 --single-stage
python experiments/exp11_ev_dlc_sac.py --method pure_sac --tv off --seed 0 --train-steps 20000 --single-stage
python experiments/exp11_ev_dlc_sac.py --method residual_sac --tv on --seed 0 --train-steps 20000 --single-stage
python experiments/exp11_ev_dlc_sac.py --method residual_sac --tv off --seed 0 --train-steps 20000 --single-stage
```

After checking measured steps/s, launch the formal jobs with the default step budgets.
Use seeds 0, 1, and 2 and never let two jobs share an output directory.  When all twelve
checkpoints exist, freeze the code and run:

```bash
python experiments/exp12_ev_dlc_evaluate.py
python experiments/exp13_ev_dlc_analyze.py
```

The expected focused-human budget still remaining after this checkpoint is about 46 h:
8 h to inspect the 20k smokes and launch/monitor jobs, 12 h for formal evaluation and
analysis, and 26 h to integrate figures and finish the first manuscript draft.  The
40--100 h training estimate is machine time and should run overnight.
