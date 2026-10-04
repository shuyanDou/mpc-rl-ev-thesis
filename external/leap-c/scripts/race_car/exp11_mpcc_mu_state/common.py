"""Isolated exp11 (state-dependent mu actor) configuration; artifacts live in OUTPUT.

exp11 starts from exp10 (the P0-fixed *global* mu actor) and changes exactly three things
about the learning problem, each annotated with the plan section that asks for it:

* the actor sees the state (curvature preview + ``race_car_actor`` extractor + an MLP), so
  it can emit ``mu(s)`` instead of one global scalar                              (plan 2/3)
* ``a_lat`` is a first-class safety quantity: measured against the PLANT parameters,
  reported, part of checkpoint ordering, and optionally part of the reward       (plan 9)
* the replay tuple carries mu and the safety diagnostics, so boundary data can be
  stratified and a risk model can be trained on it                             (plan 5/7)

The controller (OCP, horizon, tolerances, solver) is UNCHANGED from exp10 -- the model name
suffix below still says ``exp10`` on purpose, so "the MPC is the same one" is checkable by
name rather than by claim. The plant (dt, substeps, saturation, mismatch) is unchanged too.
"""
from __future__ import annotations

import os
import sys
import json
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'output/exp11_mpcc_mu_state'
ACADOS = ROOT.parent / 'acados'
if str(ACADOS / 'lib') not in os.environ.get('LD_LIBRARY_PATH', '').split(':'):
    os.environ['ACADOS_SOURCE_DIR'] = str(ACADOS)
    os.environ['LD_LIBRARY_PATH'] = str(ACADOS / 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', '')
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / 'mplconfig').mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT / 'mplconfig'))
sys.path.insert(0, str(ROOT / 'scripts/race_car'))

import gymnasium as gym
import numpy as np
import torch
from leap_c.examples.race_car.env import RaceCarEnv, RaceCarEnvConfig, RaceCarRewardConfig
from leap_c.examples.race_car.dynamics import RaceCarDynamicsParameters
from sac_race_car_mixin import make_mismatched_dynamics_params
from leap_c.examples.race_car.mpcc_learnable_planner_v2 import (LearnableFrenetMpccPlannerV2,
    LearnableFrenetMpccPlannerV2Config, _solver_profile_suffix)
from leap_c.examples.race_car.mpcc_learnable_acados_ocp_v2 import export_learnable_mpcc_v2_frenet_ocp
from leap_c.examples.race_car.mpcc_model_v2 import NX_MPCC_V2, NU_MPCC_V2, V_THETA_MAX_DEFAULT
from leap_c.examples.race_car.bicycle_model import (define_a_long_a_lat_exprs, ALAT_MAX_DEFAULT,
                                                   VEHICLE_PARAMS_DEFAULT)
from mu_params import create_exp10_mu_only_params, UPSTREAM_MU_DEFAULT
from leap_c.examples.race_car.mpcc_initializer_v2 import FrenetMpccV2FeasibleInitializer
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.ocp.acados.parameters import AcadosParameterManager
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch
from leap_c.planner import ControllerFromPlanner

# ---------------------------------------------------------------- experiment constants

DT = 0.1                    # 4.1 environment control period (exp09: 0.2)
MAX_STEPS = 200             # 4.2 same 20 s of physical time per episode (exp09: 100)
N_HORIZON = 20              # 4.3 same 2 s prediction horizon (exp09: 10)
T_HORIZON = 2.0             # 4.3 unchanged
MU_DEFAULT = 0.10           # == mpcc_acados_ocp_v2.MU; mu_bounds must contain it

# 3.1 two separately reported boundaries. The ENVIRONMENT keeps exp09's tolerance band
# (violation/truncation at |n| > n_max + margin = 0.17); 0.12 is the nominal track
# half-width and is only *reported*, plus it is the checkpoint-acceptance criterion.
NOMINAL_N_MAX = 0.12
HARD_N_MAX = 0.17

# 6.1 the environment executes `reward -= w_violation`, so the sign is NOT written here.
REWARD = RaceCarRewardConfig(w_progress=120., w_time=186., w_bonus=30., w_violation=600.)
# 6.2 timeout is not an environment concept; it is added by ExpTaskWrapper so that the
# baseline sweep and the training loop see exactly the same return definition.
TIMEOUT_PENALTY = 600.

# 5.3 pinned by integration_sweep.py; PROVISIONAL until that sweep has run.
PLANT_SUBSTEPS = 5
# 5.4 'per_substep' = hard actuator saturation inside the integration (D/delta can never
# leave their box); 'per_step' = exp09 behaviour (clip once, after the whole 0.1 s step).
SATURATION = 'per_substep'

# 16 coarse scan grid; the fine scan and the final actor box are decided from its results.
MU_COARSE = [round(i / 100, 4) for i in range(1, 21)]
# The learnable-parameter Box used when *scanning*. Wide enough to contain every scan
# point. Note: mu is an acados p_global, so the box never enters the generated C code --
# changing it does not force a recompile and is not part of the model name suffix.
MU_BOX_SCAN = (0.01, 0.20)

# 16 / user decision (docs/05, docs/08): the actor box and the training start.
# Measured safe set at dt=0.1/N=20 (docs/04): [0.035, 0.080] contiguous, plus isolated
# 0.090 and 0.130. The box deliberately overhangs BOTH failure modes so that the reward's
# violation term and the timeout term are both reachable:
#   0.030-0.035  too slow  -> timeout   (exercises TIMEOUT_PENALTY)
#   0.035-0.080  all safe, lap time monotone, best a_lat-compliant point 0.080
#   0.085        off-track (the sieve hole)
#   0.090        completes, but exceeds a_lat at 2 steps
MU_BOX_TRAIN = (0.03, 0.09)
MU_START = 0.05                 # residual anchor and the initial deterministic mu
ORACLE_MU_A_LAT_COMPLIANT = 0.080   # 7.3810 s, max|a_lat| = 3.999, 0 steps over the limit
ORACLE_MU_ACCEPTANCE_RULE = 0.090   # 6.9668 s, strictly acceptable by 3.2, but a_lat +2 steps

# 10 / docs/07 section 3: the checklist heading says "keep the discount's physical time
# scale" but prescribes gamma=0.99, which HALVES it when dt goes 0.2 -> 0.1
# (effective horizon dt/(1-gamma): 20 s -> 10 s). 0.995 is what the heading actually asks for.
GAMMA = 0.995
# docs/07 section 4: bit-identical to threads=1 (max|du| = max|dJ| = 0, identical status),
# 2.6x faster per SAC update. Pure speed, no semantic change.
BATCH_SOLVER_THREADS = 8

V_THETA_MAX = V_THETA_MAX_DEFAULT

# =============================================================== exp11 additions

# plan 2: the curvature preview that turns the actor's input from "which point of THIS
# track am I on" into "what does the road ahead look like". Distances in metres of arc
# length. 1.6 m is a little under the MPC's own lookahead at racing speed (N*dt*v ~ 2 s *
# 1.9 m/s), so the actor never sees more of the map than the controller it is tuning.
CURVATURE_PREVIEW = (0.0, 0.2, 0.4, 0.8, 1.6)

# plan 3: the actor network. exp10 had hidden_dims=None, i.e. two global scalars.
ACTOR_HIDDEN_DIMS = (256, 256, 256)
ACTOR_ACTIVATION = 'relu'
ACTOR_WEIGHT_INIT = 'orthogonal'
# exp10's initial exploration width: mlp.param was zeros(2), so log_std started at 0.0
# (std = 1 in the pre-tanh z coordinate). Kept identical so the only change is the mean head.
ACTOR_LOG_STD_INIT = 0.0

# plan 9: the grip limit is a SOFT path constraint in the OCP (idxsh, zl=0.1), so the MPC
# may buy progress by exceeding it. exp10 measured exactly that: mu=0.090 completes 0.41 s
# faster than mu=0.080 but spends 2 steps above the limit. exp11 makes the limit a
# first-class safety quantity instead of a footnote.
ALAT_MAX = float(ALAT_MAX_DEFAULT)      # 4.0 m/s^2
# Two grip penalties, both per SECOND (the wrapper multiplies by dt, matching every other
# dense weight in RaceCarRewardConfig). Setting both to 0 reproduces exp10's reward exactly.
#
# W_ALAT_EVENT charges a step in which the limit was exceeded at all. Its value is NOT fitted:
# it is w_violation, i.e. exceeding the friction ellipse is charged at the same per-second rate
# as leaving the track. Re-scoring exp10's whole 28-point mu scan under it (docs/02) shows why
# some such term is necessary and why this one suffices:
#
#   without it   argmax score = mu 0.130 (-299.95, 7 steps over grip), then 0.090 (-326.49,
#                4 steps over). The reward RANKED grip-infeasible laps above the fastest
#                feasible one, so "0.080 is the safe oracle" contradicted the training signal.
#   minimum      19.51 per step is the smallest penalty that reverses both.
#   chosen       60.0 per step (= w_violation * dt), a 3x margin, and mu 0.080 becomes the
#                global argmax over all 28 scanned mu with the order monotone in lap time.
#
# It is deliberately a CLIFF, exactly like the off-track penalty: the excess at mu=0.090 is
# 0.013 m/s^2, so any dense term steep enough to matter would have to be ~10^4, and a policy
# cannot feel a cliff by sampling near it. Giving the policy a smooth signal about APPROACHING
# the limit is the risk model's job (boundary.py), not the reward's.
W_ALAT_EVENT = 600.0
# W_ALAT is the optional dense companion, w_alat * max(0, |a_lat| - ALAT_MAX). Off by default;
# the numbers above are why it cannot carry this on its own.
W_ALAT = 0.0

# plan 7: what counts as "near the boundary" for the stratified replay. Fractions of the
# respective limit, measured on the PLANT, at any sub-step of the environment step.
NEAR_BOUNDARY_ALAT_FRACTION = 0.90      # |a_lat| > 3.6
NEAR_BOUNDARY_N_FRACTION = 0.85         # |n|     > 0.102  (0.85 * NOMINAL_N_MAX)
# plan 7: a transition is also "near boundary" if a violation follows within this many steps.
RISK_HORIZON = 15
# plan 9: one episode in HOLDOUT_EVERY of the prefill is kept out of training and used
# only to evaluate the risk head. Split by EPISODE because consecutive steps of a lap are
# near-duplicates -- a per-transition split would report a meaningless AUROC.
HOLDOUT_EVERY = 5

# ================================================================ Exp11-R1 run switches
#
# Every switch below has a value that reproduces exp11 as it ran up to 2026-09-27 (first in
# each comment) and is set per run by ``configure_run`` from the script's command line, then
# written to that run's config -- evaluation code reads the run's recorded value, never the
# module default, so a later change of default cannot silently reinterpret an old run.
#
# ALAT_MODE        'hard' | 'report'. 'hard': |a_lat| > 4 on the plant is an event penalty
#                  (W_ALAT_EVENT, 60/step), a checkpoint-acceptance gate and a risk event.
#                  'report': the OCP's SOFT limit is the only enforcement -- a slight excess
#                  paid for with slack is acceptable; a_lat is recorded but charges nothing,
#                  gates nothing and is not a risk event. R1 uses 'report'.
# PLANT_MODE       'mismatch' | 'nominal'. 'nominal': plant == the MPC's own model
#                  (RaceCarDynamicsParameters(), identical to VEHICLE_PARAMS_DEFAULT).
# WARM_START_MODE  'shifted' | 'canonical'. 'canonical' ignores any ctx and re-initialises
#                  from the current state alone, so the solve is a function of (state, mu).
# SOLVER_PROFILE   'current' | 'tight' | 'smooth', see SOLVER_PROFILES.
ALAT_MODE = 'hard'
PLANT_MODE = 'mismatch'
WARM_START_MODE = 'shifted'
SOLVER_PROFILE = 'current'
SOLVER_PROFILES = {
    # the mixed tolerances every exp10/exp11 run used; QP tolerances and tau_min left to acados
    'current': dict(tol_stat=1e-4, tol_eq=1e-3, tol_ineq=1e-3, tol_comp=1e-3,
                    qp_tol=None, tau_min=None),
    'tight': dict(tol_stat=1e-6, tol_eq=1e-6, tol_ineq=1e-6, tol_comp=1e-6,
                  qp_tol=1e-6, tau_min=0.0),
    # tau_min > 0 keeps HPIPM's barrier from reaching 0: a smoothed solution map
    'smooth': dict(tol_stat=1e-6, tol_eq=1e-6, tol_ineq=1e-6, tol_comp=1e-6,
                   qp_tol=1e-6, tau_min=1e-3),
}
LOG_FILE = OUTPUT / 'EXPERIMENT_LOG.md'


def configure_run(alat_mode: str | None = None, plant_mode: str | None = None,
                  warm_start_mode: str | None = None, solver_profile: str | None = None,
                  log_file: Path | None = None) -> dict:
    """Set the R1 switches for this process and return them for the run config.

    ``alat_mode`` also sets the two grip reward weights (report -> 0, hard -> exp11's 600/0)
    and whether ``boundary.is_risk_event`` counts a grip excess.
    """
    global ALAT_MODE, PLANT_MODE, WARM_START_MODE, SOLVER_PROFILE, W_ALAT_EVENT, W_ALAT, LOG_FILE
    if alat_mode is not None:
        if alat_mode not in ('hard', 'report'):
            raise ValueError(alat_mode)
        ALAT_MODE = alat_mode
        W_ALAT_EVENT = 600.0 if alat_mode == 'hard' else 0.0
        W_ALAT = 0.0
        import boundary
        boundary.ALAT_IS_RISK_EVENT = alat_mode == 'hard'
    if plant_mode is not None:
        if plant_mode not in ('mismatch', 'nominal'):
            raise ValueError(plant_mode)
        PLANT_MODE = plant_mode
    if warm_start_mode is not None:
        if warm_start_mode not in ('shifted', 'canonical'):
            raise ValueError(warm_start_mode)
        WARM_START_MODE = warm_start_mode
    if solver_profile is not None:
        if solver_profile not in SOLVER_PROFILES:
            raise ValueError(solver_profile)
        SOLVER_PROFILE = solver_profile
    if log_file is not None:
        LOG_FILE = Path(log_file)
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    return run_switches()


def log_file_for(name: str) -> Path:
    """R1 runs are named 'r1/<run>' and log to r1/EXPERIMENT_LOG.md; everything else to the top log."""
    parts = Path(name).parts
    return OUTPUT / parts[0] / 'EXPERIMENT_LOG.md' if len(parts) > 1 else OUTPUT / 'EXPERIMENT_LOG.md'


def run_switches() -> dict:
    """The switches as they are now, for writing into a run config."""
    return dict(alat_mode=ALAT_MODE, plant_mode=PLANT_MODE, warm_start_mode=WARM_START_MODE,
                solver_profile=SOLVER_PROFILE, solver_profile_values=SOLVER_PROFILES[SOLVER_PROFILE],
                w_alat_event=W_ALAT_EVENT, w_alat=W_ALAT,
                backward_sensitivity_regularize='NO_REGULARIZE (leap_c create_solver.'
                'make_ocp_sensitivity_compatible, unchanged)')


def plant_params(plant_mode: str | None = None) -> RaceCarDynamicsParameters:
    """The plant's dynamics parameters for ``plant_mode`` (default: the process switch)."""
    mode = PLANT_MODE if plant_mode is None else plant_mode
    return RaceCarDynamicsParameters() if mode == 'nominal' else make_mismatched_dynamics_params()


def add_run_arguments(parser) -> None:
    """The R1 switches as command-line options (defaults reproduce exp11 so far)."""
    parser.add_argument('--alat-mode', default=None, choices=['hard', 'report'])
    parser.add_argument('--plant-mode', default=None, choices=['mismatch', 'nominal'])
    parser.add_argument('--warm-start-mode', default=None, choices=['shifted', 'canonical'])
    parser.add_argument('--solver-profile', default=None, choices=list(SOLVER_PROFILES))


class AlatCalc:
    """``|a_lat|`` and ``|a_long|`` of a 6-state Frenet state, for a given parameter set.

    Two instances are used throughout exp11 and they are NOT interchangeable:

    ``plant``  built from ``env.cfg.dynamics_params`` -- the TRUE vehicle. This is the one
               that decides whether a lap was physically safe.
    ``mpc``    built from ``VEHICLE_PARAMS_DEFAULT`` -- what the controller believes. This
               is the one whose limit the soft path constraint enforces.

    exp10 reported only the second (``why_exp09_safe.py`` passes ``vp=None``), which under a
    Cm1/Cr0/Cr2 mismatch is not the physical answer. Both are reported here.
    """

    def __init__(self, vp: dict[str, float] | None = None) -> None:
        import casadi as ca
        x = ca.SX.sym('x', 6)
        a_long, a_lat = define_a_long_a_lat_exprs(x, vp)
        self._f = ca.Function('a', [x], [a_long, a_lat])
        self.vp = dict(VEHICLE_PARAMS_DEFAULT) if vp is None else dict(vp)

    def __call__(self, x) -> tuple[float, float]:
        a_long, a_lat = self._f(np.asarray(x, dtype=np.float64).reshape(-1)[:6])
        return float(a_long), float(a_lat)

    def batch(self, X) -> np.ndarray:
        """``(k, 6)`` states -> ``(k, 2)`` of ``[a_long, a_lat]``."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, np.shape(X)[-1])[:, :6]
        return np.array([self(x) for x in X], dtype=np.float64)


def log(title, body):
    with LOG_FILE.open('a') as f:
        f.write(f'\n## {title}\n\n{datetime.now(ZoneInfo("Europe/Berlin")).isoformat()}\n\n{body}\n')


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def save_csv(path, rows):
    import csv
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------------ plant / env

class SubstepPlant:
    """Replaces ``env.integrator`` with ``substeps`` RK4 sub-steps (checklist 5.1/5.4).

    Also records what a step-end-only view cannot see: the largest ``|n|`` reached at any
    sub-step, and how often the actuator box was hit inside the step.
    """

    def __init__(self, env: RaceCarEnv, substeps: int, saturation: str) -> None:
        if saturation not in ('per_substep', 'per_step'):
            raise ValueError(saturation)
        self.raw = env.integrator
        self.cfg = env.cfg
        self.substeps = int(substeps)
        self.saturation = saturation
        self.max_abs_n = 0.0
        self.substep_saturation_hits = 0
        # plan 9: the grip check must use the parameters of the vehicle that actually moves.
        dp = env.cfg.dynamics_params
        self.alat_plant = AlatCalc(dp.to_dict() if dp is not None else None)
        self.alat_mpc = AlatCalc(None)
        self.max_abs_a_lat = 0.0            # plant parameters -- the physical answer
        self.max_abs_a_long = 0.0
        self.max_abs_a_lat_mpc = 0.0        # default parameters -- what the OCP constrains
        self.substep_states: list[np.ndarray] = []

    def __call__(self, x, u, dt):
        h = dt / self.substeps
        self.max_abs_n = abs(float(x[1]))
        self.substep_saturation_hits = 0
        # The grip scan includes the step's START state: a_lat is a function of (v, D, delta)
        # alone, so the value carried into the step is as real as the ones inside it.
        self.substep_states = [np.asarray(x, dtype=np.float64).reshape(-1)[:6].copy()]
        for _ in range(self.substeps):
            x = self.raw(x, u, h)
            if self.saturation == 'per_substep':
                d = min(max(float(x[4]), self.cfg.throttle_min), self.cfg.throttle_max)
                s = min(max(float(x[5]), self.cfg.delta_min), self.cfg.delta_max)
                if d != float(x[4]) or s != float(x[5]):
                    self.substep_saturation_hits += 1
                x = np.asarray(x, dtype=np.float64).copy()
                x[4], x[5] = d, s
            self.max_abs_n = max(self.max_abs_n, abs(float(x[1])))
            self.substep_states.append(np.asarray(x, dtype=np.float64).reshape(-1)[:6].copy())
        a_plant = self.alat_plant.batch(self.substep_states)
        a_mpc = self.alat_mpc.batch(self.substep_states)
        self.max_abs_a_long = float(np.abs(a_plant[:, 0]).max())
        self.max_abs_a_lat = float(np.abs(a_plant[:, 1]).max())
        self.max_abs_a_lat_mpc = float(np.abs(a_mpc[:, 1]).max())
        return x


class ExpTaskWrapper(gym.Wrapper):
    """Failure taxonomy, timeout penalty and per-episode summary (checklist 3.1/6.2/23.2).

    ``info['exp']`` gains, every step:
        violation                   env off-track flag (|n| > HARD_N_MAX at the step end)
        hard_environment_violation  same thing, named as in the checklist
        nominal_boundary_violation  |n| > NOMINAL_N_MAX at ANY sub-step of this step
        timeout                     truncated by the step budget, not off-track, not done
        done_for_value              terminated OR violation OR timeout  (7.1)
        max_abs_n_substep           largest |n| inside the step, not just at its end
        max_abs_a_lat               largest |a_lat| inside the step, PLANT parameters (plan 9)
        max_abs_a_lat_mpc           the same under the OCP's parameters, for comparison
        a_lat_violation             max_abs_a_lat > ALAT_MAX
        a_lat_excess                max(0, max_abs_a_lat - ALAT_MAX)
        near_boundary               within NEAR_BOUNDARY_* of either limit (plan 7)
        alat_penalty                the reward already subtracted for grip excess

    A grip excess is deliberately NOT a termination: the car does not leave the track when
    it slides, it leaves the track a few steps LATER. Terminating on it would destroy exactly
    the delayed-consequence structure the risk model has to learn.
    """

    def __init__(self, env: gym.Env, plant: SubstepPlant, timeout_penalty: float,
                 w_alat: float = 0.0, w_alat_event: float = 0.0) -> None:
        super().__init__(env)
        self.plant = plant
        self.timeout_penalty = float(timeout_penalty)
        self.w_alat = float(w_alat)
        self.w_alat_event = float(w_alat_event)
        self._steps = 0
        self._return = 0.0
        self._max_abs_n = 0.0
        self._nominal = 0
        self._saturation_steps = 0
        self._max_a_lat = 0.0
        self._max_a_lat_mpc = 0.0
        self._a_lat_steps = 0
        self._a_lat_penalty = 0.0

    def reset(self, *, seed=None, options=None):
        self._steps = 0
        self._return = 0.0
        self._max_abs_n = 0.0
        self._nominal = 0
        self._saturation_steps = 0
        self._max_a_lat = 0.0
        self._max_a_lat_mpc = 0.0
        self._a_lat_steps = 0
        self._a_lat_penalty = 0.0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        violation = bool(info['task']['violation'])
        timeout = bool(truncated and not violation and not terminated)
        if timeout:
            reward = float(reward) - self.timeout_penalty
        max_abs_n = float(self.plant.max_abs_n)
        nominal = bool(max_abs_n > NOMINAL_N_MAX)
        # plan 9: grip, on the plant's own parameters.
        a_lat = float(self.plant.max_abs_a_lat)
        a_lat_mpc = float(self.plant.max_abs_a_lat_mpc)
        excess = max(0.0, a_lat - ALAT_MAX)
        a_lat_violation = excess > 0.0
        penalty = ((self.w_alat * excess + self.w_alat_event * float(a_lat_violation))
                   * float(self.plant.cfg.dt))
        if penalty:
            reward = float(reward) - penalty
        near = bool(a_lat > NEAR_BOUNDARY_ALAT_FRACTION * ALAT_MAX
                    or max_abs_n > NEAR_BOUNDARY_N_FRACTION * NOMINAL_N_MAX)
        self._steps += 1
        self._return += float(reward)
        self._max_abs_n = max(self._max_abs_n, max_abs_n)
        self._nominal += int(nominal)
        self._saturation_steps += int(self.plant.substep_saturation_hits > 0)
        self._max_a_lat = max(self._max_a_lat, a_lat)
        self._max_a_lat_mpc = max(self._max_a_lat_mpc, a_lat_mpc)
        self._a_lat_steps += int(a_lat_violation)
        self._a_lat_penalty += penalty
        info['exp'] = {
            'violation': violation,
            'hard_environment_violation': violation,
            'nominal_boundary_violation': nominal,
            'timeout': timeout,
            'done_for_value': bool(terminated or violation or timeout),
            'max_abs_n_substep': max_abs_n,
            'substep_saturation_hits': int(self.plant.substep_saturation_hits),
            'max_abs_a_lat': a_lat,
            'max_abs_a_lat_mpc': a_lat_mpc,
            'max_abs_a_long': float(self.plant.max_abs_a_long),
            'a_lat_violation': a_lat_violation,
            'a_lat_excess': excess,
            'near_boundary': near,
            'alat_penalty': penalty,
        }
        if terminated or truncated:
            info['train_episode'] = {
                'elapsed_s': self._steps * float(self.plant.cfg.dt),
                'lap_return': self._return,
                'steps': self._steps,
                'completion': float(bool(terminated)),
                'violation': float(violation),
                'timeout': float(timeout),
                'nominal_boundary_violations': float(self._nominal),
                'max_abs_n': self._max_abs_n,
                'saturation_steps': float(self._saturation_steps),
                'a_lat_violations': float(self._a_lat_steps),
                'max_abs_a_lat': self._max_a_lat,
                'max_abs_a_lat_mpc': self._max_a_lat_mpc,
                'a_lat_penalty_total': self._a_lat_penalty,
            }
        return obs, reward, terminated, truncated, info


def configure(dt: float | None = None, max_steps: int | None = None,
              substeps: int | None = None, saturation: str | None = None) -> dict:
    """Rebind the plant/episode constants (used only by the dt/N ablation).

    Every factory below resolves them at call time, so this is the single switch that turns
    the exp10 configuration into exp09's 0.2 s one without touching leap_c or duplicating code.
    """
    global DT, MAX_STEPS, PLANT_SUBSTEPS, SATURATION
    if dt is not None:
        DT = float(dt)
    if max_steps is not None:
        MAX_STEPS = int(max_steps)
    if substeps is not None:
        PLANT_SUBSTEPS = int(substeps)
    if saturation is not None:
        SATURATION = str(saturation)
    return dict(dt=DT, max_steps=MAX_STEPS, plant_substeps=PLANT_SUBSTEPS, saturation=SATURATION)


def make_env(substeps: int | None = None, saturation: str | None = None,
             max_steps: int | None = None, timeout_penalty: float = TIMEOUT_PENALTY,
             reward: RaceCarRewardConfig | None = None, w_alat: float | None = None,
             curvature_preview: tuple[float, ...] | None = None,
             w_alat_event: float | None = None):
    """exp11's env. Two differences from exp10, both defaulted ON:

    ``curvature_preview``  extends the observation from 6 to 6 + len(preview) entries, which
        is what makes a state-dependent mu possible at all (plan 2). Pass ``()`` to get
        exp10's 6-dim observation back -- ``checks.py`` uses that to prove the 40-step
        no-update rollout is unchanged by everything else in this file.
    ``w_alat`` / ``w_alat_event``  grip penalties (plan 9), per second. Pass 0 for both to
        get exp10's reward back; ``baseline.py --exp10-reward`` does exactly that so the scan
        can be reported under either definition.
    """
    substeps = PLANT_SUBSTEPS if substeps is None else substeps
    saturation = SATURATION if saturation is None else saturation
    max_steps = MAX_STEPS if max_steps is None else max_steps
    w_alat = W_ALAT if w_alat is None else float(w_alat)
    w_alat_event = W_ALAT_EVENT if w_alat_event is None else float(w_alat_event)
    preview = CURVATURE_PREVIEW if curvature_preview is None else tuple(curvature_preview)
    cfg = RaceCarEnvConfig(dt=DT, max_steps=max_steps,
                           reward=REWARD if reward is None else reward,
                           curvature_preview=preview,
                           dynamics_params=plant_params())
    env = RaceCarEnv(cfg=cfg)
    plant = SubstepPlant(env, substeps, saturation)
    env.integrator = plant
    return ExpTaskWrapper(env, plant, timeout_penalty, w_alat=w_alat,
                          w_alat_event=w_alat_event)


# ------------------------------------------------------------------ controller / planner

class ExperimentPlanner(LearnableFrenetMpccPlannerV2):
    """exp09's planner with an explicit warm-start mode (checklist 15).

    The base class shifts the horizon whenever ``ctx`` is not None, which silently also
    shifts when the *same* time index is re-solved from the replay buffer. ``no_shift()``
    makes that case explicit instead of inferring "time advanced" from "ctx exists".
    """

    def __init__(self, solver='SQP', n=N_HORIZON, horizon=T_HORIZON, threads=1, tol=0.0001,
                 rate_scale=10000., exact=True, mu_bounds=MU_BOX_SCAN, mu_default=None,
                 warm_start_mode=None, solver_profile=None):
        mu_default = MU_DEFAULT if mu_default is None else float(mu_default)
        # R1: resolved at construction and stored, so a controller keeps the mode it was built
        # with even if the process switch changes later.
        self.warm_start_mode = WARM_START_MODE if warm_start_mode is None else warm_start_mode
        if self.warm_start_mode not in ('shifted', 'canonical'):
            raise ValueError(self.warm_start_mode)
        self.solver_profile = solver_profile
        prof = None if solver_profile is None else SOLVER_PROFILES[solver_profile]
        if prof is not None:
            tol = prof['tol_stat']      # the profile owns every tolerance, stat included
        self.cfg = LearnableFrenetMpccPlannerV2Config(N_horizon=n, T_horizon=horizon,
            learnable_weights='mu', mu_bounds=tuple(mu_bounds), nlp_solver=solver,
            num_threads_batch_solver=threads, nlp_solver_tol_stat=tol,
            **({} if prof is None else dict(
                nlp_solver_tol_eq=prof['tol_eq'], nlp_solver_tol_ineq=prof['tol_ineq'],
                nlp_solver_tol_comp=prof['tol_comp'], qp_tol=prof['qp_tol'],
                tau_min=prof['tau_min'])))
        parameters = create_exp10_mu_only_params(tuple(mu_bounds), mu_default)
        for parameter in parameters:
            if parameter.name == 'r_diag_sqrt':
                parameter.default = parameter.default * np.sqrt(rate_scale)
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        # mu is an acados p_global, so mu_bounds does NOT enter the generated code and is
        # deliberately absent from the suffix: scan and training share one compilation.
        # The suffix still says exp10 ON PURPOSE. exp11 changes the actor, the reward
        # instrumentation and the replay, but NOT one line of the OCP -- and an identical
        # model name is a claim a reader can check against exp10's generated code instead of
        # taking on trust.
        suffix = f'_exp10_{solver}_n{n}_t{round(horizon*1000)}_r{rate_scale:g}_tol{tol:.0e}'.replace('-', 'm').replace('.', 'p')
        # R1: every non-historical tolerance / tau_min gets its own library name ('' for the
        # 'current' profile, so exp10/exp11 controllers keep theirs). Warm-start mode is a
        # Python-side choice and does not change the generated code.
        c = self.cfg
        suffix += _solver_profile_suffix(c.nlp_solver_tol_eq, c.nlp_solver_tol_ineq,
                                         c.nlp_solver_tol_comp, c.qp_tol, c.tau_min)
        ocp = export_learnable_mpcc_v2_frenet_ocp(pm, N_horizon=n, T_horizon=horizon,
            nlp_solver=solver, nlp_solver_tol_stat=tol, model_name_suffix=suffix,
            nlp_solver_tol_eq=c.nlp_solver_tol_eq, nlp_solver_tol_ineq=c.nlp_solver_tol_ineq,
            nlp_solver_tol_comp=c.nlp_solver_tol_comp, qp_tol=c.qp_tol, tau_min=c.tau_min)
        self.model_name = ocp.model.name + ('_exact' if exact else '')
        if exact:
            ocp.model.name += '_exact'
            ocp.model.cost_expr_ext_cost_custom_hess = None
            ocp.solver_options.hessian_approx = 'EXACT'
            ocp.solver_options.regularize_method = 'PROJECT'
            ocp.solver_options.reg_epsilon = 1e-6
            ocp.solver_options.qp_solver_ric_alg = 0
        initializer = FrenetMpccV2FeasibleInitializer(ocp)
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        # verbose=False only silences acados' code-generation printout (tens of MB of `cc`
        # lines per controller in exp09's logs); it changes no solver behaviour.
        #
        # No export_directory: leap-c's default gives every solver a private mkdtemp() dir,
        # deleted at exit. A shared dir let two processes rebuild the same .so at once (one
        # dlopened it half-written and died), and acados' hash-based code reuse never fired
        # for it anyway: _setup_code_generation_context rewrites the serialized
        # disc_dyn_expr after the reuse check, so the forward solver recompiled every time.
        # output/exp11_mpcc_mu_state/controller_code/ keeps the last shared build for reading.
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer,
            num_threads_batch_solver=threads, dtype=torch.float32, verbose=False)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)

    def forward(self, obs, action=None, param=None, ctx=None):
        """R1: ``canonical`` drops the warm start, so the solve depends on (state, mu) only.

        The returned ctx is still the solution's, so sensitivities and the replay's stored
        context are unaffected; it is only never used as an initial guess.
        """
        if self.warm_start_mode == 'canonical':
            ctx = None
        return super().forward(obs, action=action, param=param, ctx=ctx)

    @contextmanager
    def no_shift(self):
        """Solve without advancing the horizon: same time index, warm start from its own solution."""
        previous = self.cfg.shift_warm_start
        self.cfg.shift_warm_start = False
        try:
            yield self
        finally:
            self.cfg.shift_warm_start = previous


def make_controller(**kwargs):
    return ControllerFromPlanner(ExperimentPlanner(**kwargs))


@contextmanager
def no_shift(controller):
    """``with no_shift(controller):`` for a ControllerFromPlanner or a HierachicalMPCActor."""
    planner = controller.planner if hasattr(controller, 'planner') else controller.controller.planner
    with planner.no_shift():
        yield


CONTROLLER_KEYS = ['solver', 'n', 'horizon', 'tol', 'rate_scale', 'exact', 'mu_bounds',
                   'threads', 'mu_default', 'warm_start_mode', 'solver_profile']


def controller_kwargs(**overrides) -> dict:
    """The standard controller kwargs with the R1 switches made EXPLICIT (for run configs)."""
    kw = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
              exact=True, mu_bounds=MU_BOX_SCAN, mu_default=MU_DEFAULT,
              threads=BATCH_SOLVER_THREADS, warm_start_mode=WARM_START_MODE,
              solver_profile=SOLVER_PROFILE)
    kw.update(overrides)
    if kw.get('solver_profile') is not None:
        kw['tol'] = SOLVER_PROFILES[kw['solver_profile']]['tol_stat']
    return kw


# ------------------------------------------------------------------------ diagnostics

def solver_residuals(controller, index: int = 0):
    """acados KKT residuals (stat, eq, ineq, comp) of the last forward solve."""
    planner = controller.planner if hasattr(controller, 'planner') else controller
    solver = planner.diff_mpc.diff_mpc_fun.forward_batch_solver.ocp_solvers[index]
    try:
        return np.asarray(solver.get_residuals(), dtype=float).reshape(-1)
    except Exception:
        return np.full(4, np.nan)


def plan_diagnostics(ctx, n=None, dt=None, index: int = 0):
    """mu -> predicted-progress diagnostics for one batch element (checklist 17)."""
    n = N_HORIZON if n is None else n
    dt = DT if dt is None else dt
    x = np.asarray(ctx.iterate.x).reshape(-1, n + 1, NX_MPCC_V2)[index]
    u = np.asarray(ctx.iterate.u).reshape(-1, n, NU_MPCC_V2)[index]
    v_theta = u[:, 2]
    e_c = x[:, 1]
    e_l = x[:, 0] - x[:, 6]
    return dict(
        sum_v_theta_pred=float(v_theta.sum()),
        dt_sum_v_theta_pred=float(dt * v_theta.sum()),
        theta_terminal=float(x[n, 6]),
        predicted_s_terminal=float(x[n, 0]),
        predicted_physical_progress=float(x[n, 0] - x[0, 0]),
        mean_predicted_v=float(x[:, 3].mean()),
        max_contour_error=float(np.abs(e_c).max()),
        max_lag_error=float(np.abs(e_l).max()),
        v_theta_saturation_fraction=float((v_theta >= V_THETA_MAX - 1e-6).mean()),
    )


# --------------------------------------------------------------------------- fallback

class Fallback:
    """Layered fallback in front of ``env.step`` (checklist 18).

    1. re-solve with the default mu on a dedicated controller (never the primary solver,
       so a failed primary solve cannot overwrite the plan we fall back to);
    2. the next control of the last successful plan;
    3. emergency: command maximum deceleration and straighten the wheel.

    ``resolve`` returns ``(executed_action, ctx_to_carry, record)``. ``ctx_to_carry`` is the
    context of the plan actually being followed, so replay warm starts match deployment.
    """

    def __init__(self, controller_kwargs: dict, env_cfg: RaceCarEnvConfig,
                 default_mu: float = MU_DEFAULT, enabled: bool = True) -> None:
        self.kwargs = dict(controller_kwargs)
        self.env_cfg = env_cfg
        self.default_mu = float(default_mu)
        self.enabled = enabled
        self._controller = None
        self.reset()

    def reset(self):
        self._plan = None          # (N, 2) physical controls of the last successful solve
        self._plan_age = 0

    @property
    def controller(self):
        if self._controller is None:
            self._controller = make_controller(**self.kwargs)
        return self._controller

    def note_success(self, ctx, index: int = 0):
        n = int(self.kwargs.get('n', N_HORIZON))
        u = np.asarray(ctx.iterate.u).reshape(-1, n, NU_MPCC_V2)[index]
        self._plan = u[:, :2].astype(np.float64).copy()
        self._plan_age = 0

    def _emergency(self, obs):
        cfg = self.env_cfg
        delta = float(obs[5])
        return np.array([cfg.dthrottle_min,
                         float(np.clip(-delta / cfg.dt, cfg.ddelta_min, cfg.ddelta_max))],
                        dtype=np.float64)

    def resolve(self, obs, status, action, ctx, ctx_before=None):
        """``obs`` 1-D, ``action`` (2,) numpy, ``status`` int, ``ctx`` primary context."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        ok = int(status) == 0 and bool(np.isfinite(action).all())
        record = dict(primary_status=int(status), primary_u0=float(action[0]),
                      primary_u1=float(action[1]), fallback_used=0, fallback_type='none',
                      fallback_status=-1, plan_age=self._plan_age)
        if ok:
            self.note_success(ctx)
            record.update(executed_u0=float(action[0]), executed_u1=float(action[1]))
            return action, ctx, record
        self._plan_age += 1
        if not self.enabled:
            record.update(fallback_type='disabled', executed_u0=float(action[0]),
                          executed_u1=float(action[1]))
            return action, ctx, record
        # level 1: default mu, independent solver, warm started exactly like the primary
        ob = torch.as_tensor(np.asarray(obs, dtype=np.float32))[None]
        with torch.no_grad():
            fb_ctx, fb_action = self.controller(
                ob, torch.tensor([[self.default_mu]], dtype=torch.float32), ctx=ctx_before)
        fb_status = int(np.asarray(fb_ctx.status).reshape(-1)[0])
        fb_np = fb_action.numpy()[0].astype(np.float64)
        if fb_status == 0 and np.isfinite(fb_np).all():
            self.note_success(fb_ctx)
            record.update(fallback_used=1, fallback_type='default_mu', fallback_status=fb_status,
                          executed_u0=float(fb_np[0]), executed_u1=float(fb_np[1]))
            return fb_np, fb_ctx, record
        # level 2: next control of the last successful plan
        if self._plan is not None and self._plan_age < self._plan.shape[0]:
            u = self._plan[self._plan_age].copy()
            record.update(fallback_used=1, fallback_type='last_plan', fallback_status=fb_status,
                          executed_u0=float(u[0]), executed_u1=float(u[1]))
            return u, ctx, record
        # level 3: emergency
        u = self._emergency(obs)
        record.update(fallback_used=1, fallback_type='emergency', fallback_status=fb_status,
                      executed_u0=float(u[0]), executed_u1=float(u[1]))
        return u, ctx, record


# ---------------------------------------------------------------------------- rollout

def rollout(controller, mu=MU_DEFAULT, policy=None, substeps=None,
            saturation=None, seed=0, fallback: Fallback | None = None,
            max_steps=None, diagnostics=True, env=None):
    """One closed-loop episode. ``policy`` None = pure MPCC at a fixed mu.

    ``env`` lets a caller supply a prepared env (``evaluate.py``'s perturbation test set); it is
    closed at the end like the default one.
    """
    env = make_env(substeps, saturation, max_steps) if env is None else env
    substeps = env.plant.substeps
    saturation = env.plant.saturation
    obs, _ = env.reset(seed=seed)
    if fallback is not None:
        fallback.reset()
    ctx = None
    rows = []
    done = False
    n_horizon = int(getattr(getattr(controller, 'planner', controller), 'cfg').N_horizon)
    while not done:
        before = obs.copy()
        ctx_before = ctx
        with torch.no_grad():
            ob = torch.tensor(obs, dtype=torch.float32)[None]
            if policy is None:
                ctx, action = controller(ob, torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
                actual_mu = float(mu)
            else:
                result = policy(ob, ctx, deterministic=True)
                ctx, action = result.ctx, result.action
                actual_mu = float(result.param.item())
        status = int(np.asarray(ctx.status).reshape(-1)[0])
        residuals = solver_residuals(controller) if diagnostics else np.full(4, np.nan)
        diag = plan_diagnostics(ctx, n=n_horizon) if diagnostics else {}
        u_np = action.numpy()[0]
        if fallback is not None:
            u_np, ctx, fb = fallback.resolve(before, status, u_np, ctx, ctx_before=ctx_before)
        else:
            fb = dict(primary_status=status, primary_u0=float(u_np[0]), primary_u1=float(u_np[1]),
                      fallback_used=0, fallback_type='none', fallback_status=-1, plan_age=0,
                      executed_u0=float(u_np[0]), executed_u1=float(u_np[1]))
        obs, reward, terminated, truncated, info = env.step(u_np)
        assert np.isfinite(obs).all(), 'nonfinite plant state'
        exp = info['exp']
        rows.append(dict(step=len(rows) + 1, mu=actual_mu, reward=float(reward), status=status,
            kkt_stat=float(residuals[0]), kkt_eq=float(residuals[1]),
            kkt_ineq=float(residuals[2]), kkt_comp=float(residuals[3]),
            **{f'x{i}': float(v) for i, v in enumerate(before)},
            **{f'next_x{i}': float(v) for i, v in enumerate(obs)},
            u0=float(u_np[0]), u1=float(u_np[1]),
            max_abs_n_substep=exp['max_abs_n_substep'],
            nominal_boundary_violation=int(exp['nominal_boundary_violation']),
            substep_saturation_hits=exp['substep_saturation_hits'],
            max_abs_a_lat=exp['max_abs_a_lat'],
            max_abs_a_lat_mpc=exp['max_abs_a_lat_mpc'],
            max_abs_a_long=exp['max_abs_a_long'],
            a_lat_violation=int(exp['a_lat_violation']),
            a_lat_excess=exp['a_lat_excess'],
            near_boundary=int(exp['near_boundary']),
            alat_penalty=exp['alat_penalty'],
            **fb, **diag))
        done = terminated or truncated
    # Crossing times separate a real lap (s=0 to L) from the -2 m approach.
    states = np.array([r['x0'] for r in rows] + [float(obs[0])])

    def cross(s):
        ix = np.flatnonzero((states[:-1] <= s) & (states[1:] > s))
        if not len(ix):
            return None
        i = int(ix[0])
        return DT * (i + (s - states[i]) / (states[i + 1] - states[i]))

    t0, tf = cross(0.), cross(env.unwrapped._pathlength)
    episode = info.get('train_episode', {})
    result = dict(mu=float(mu) if policy is None else float(np.mean([r['mu'] for r in rows])),
        mu_std=float(np.std([r['mu'] for r in rows])),
        steps=len(rows), elapsed_s=len(rows) * DT, score=sum(r['reward'] for r in rows),
        completion=bool(terminated), violation=bool(info['task']['violation']),
        timeout=bool(info['exp']['timeout']), truncated=bool(truncated),
        done_for_value=bool(info['exp']['done_for_value']),
        solver_failures=sum(r['status'] != 0 for r in rows),
        fallback_count=sum(r['fallback_used'] for r in rows),
        fallback_types={t: sum(r['fallback_type'] == t for r in rows)
                        for t in sorted({r['fallback_type'] for r in rows}) if t != 'none'},
        nominal_boundary_violations=int(sum(r['nominal_boundary_violation'] for r in rows)),
        hard_environment_violation=bool(info['task']['violation']),
        max_abs_n=max(r['max_abs_n_substep'] for r in rows),
        max_abs_n_step_end=max(abs(r['next_x1']) for r in rows),
        # plan 9: grip, on the plant parameters (max_abs_a_lat) and on the OCP's (…_mpc).
        a_lat_violations=int(sum(r['a_lat_violation'] for r in rows)),
        max_abs_a_lat=max(r['max_abs_a_lat'] for r in rows),
        max_abs_a_lat_mpc=max(r['max_abs_a_lat_mpc'] for r in rows),
        max_a_lat_excess=max(r['a_lat_excess'] for r in rows),
        max_abs_a_long=max(r['max_abs_a_long'] for r in rows),
        near_boundary_steps=int(sum(r['near_boundary'] for r in rows)),
        a_lat_penalty_total=float(sum(r['alat_penalty'] for r in rows)),
        saturation_steps=int(episode.get('saturation_steps', 0)),
        max_kkt_stat=float(np.nanmax([r['kkt_stat'] for r in rows])),
        max_v_theta_saturation=float(np.nanmax([r.get('v_theta_saturation_fraction', np.nan) for r in rows])) if diagnostics else None,
        min_v=float(min(r['next_x3'] for r in rows)),
        stalled=bool(min(abs(r['next_x3']) for r in rows[-10:]) < 0.01) if len(rows) >= 10 else False,
        reverse_fraction=float(np.mean([r['next_x3'] < 0 for r in rows])),
        s_end=float(obs[0]), plant_substeps=substeps, saturation=saturation,
        finish_time_interp_s=tf, lap_time_interp_s=tf - t0 if tf is not None and t0 is not None else None)
    # plan 9: is mu actually state dependent? Needs the curvature preview; a run configured
    # with the exp10-shaped 6-dim observation simply has no phase columns to report on.
    if len(env.unwrapped.cfg.curvature_preview) >= 2:
        result.update(mu_phase_report(rows, env.unwrapped.cfg.curvature_preview))
    env.close()
    return result, rows


# ------------------------------------------------------- exp11: actor init / probe states

def actor_last_linear(pi):
    """The output ``nn.Linear`` of the actor MLP, or ``None`` for exp10's global actor."""
    if pi.mlp.param is not None:
        return None
    return [m for m in pi.mlp.mlp if isinstance(m, torch.nn.Linear)][-1]


def align_actor_to_anchor(pi, mu_anchor: float, log_std_init: float = ACTOR_LOG_STD_INIT) -> dict:
    """Make the DETERMINISTIC policy emit exactly ``mu_anchor`` for every state (plan 3).

    exp10 could write ``pi.mlp.param[0] = ...`` because with ``hidden_dims=None`` the actor
    IS two scalars. With an MLP, ``Mlp.__init__`` sets ``param = None`` (mlp.py:153) and that
    line raises ``TypeError``; worse, an orthogonally initialised network would add a
    different random offset to mu in every state, so step 0 would not reproduce any baseline.

    The fix is the standard zero-initialised output layer: zero the whole final weight matrix
    and put the anchor in its bias. At init the network is therefore EXACTLY exp10's global
    actor (same mu, same exploration width) and the only thing that has changed is that it
    now *can* become state dependent. Consequences, both intended:

    * the hidden layers see zero gradient on the very first update (the path to them runs
      through the zeroed W), and start moving from the second one;
    * mu(s) is constant until the output layer moves off zero, so any state dependence found
      later is learned, not an artefact of the initialisation.

    Both the mean and the log-std row are zeroed. Leaving the log-std row random would give
    the initial policy a state-dependent exploration width that exp10 did not have.

    Returns a dict recorded verbatim in ``run_config.json``.
    """
    d = pi.param_distribution
    anchor = torch.as_tensor([float(mu_anchor)], dtype=d.loc.dtype, device=d.loc.device)
    lo, hi = float(d.loc[0] - d.scale[0]), float(d.loc[0] + d.scale[0])
    if not lo <= float(mu_anchor) <= hi:
        raise ValueError(f'anchor {mu_anchor} outside the mu box [{lo}, {hi}]')
    # `inverse` pads with (1 + 2p) while the forward squash pads with (1 - 2p), so the two do
    # not cancel: the bias has to carry the difference or step 0 lands next to the anchor.
    desired = torch.atanh((anchor - d.loc) / (d.scale * (1.0 - 2.0 * d.padding)))
    bias_mean = desired - d.inverse(anchor) if pi.residual else desired
    with torch.no_grad():
        last = actor_last_linear(pi)
        if last is None:
            pi.mlp.param[0] = bias_mean[0]
            pi.mlp.param[1] = float(log_std_init)
            mode = 'global_param'
        else:
            if last.out_features != 2:
                raise ValueError(f'expected [mean, log_std] output, got {last.out_features}')
            last.weight.zero_()
            last.bias[0] = bias_mean[0]
            last.bias[1] = float(log_std_init)
            mode = 'mlp_output_layer_zeroed'
    return dict(mode=mode, mu_anchor=float(mu_anchor), residual=bool(pi.residual),
                mean_bias=float(bias_mean[0]), log_std_init=float(log_std_init),
                mu_box=[lo, hi])


PHASE_NAMES = ('straight', 'corner_entry', 'apex', 'corner_exit')
# The track's curvature is PIECEWISE CONSTANT: measured on assets/track.txt, |kappa| takes
# exactly two values, 0.0 (25% of the lap) and 4.0 (75%, radius 0.25 m). So "am I on the
# straight / entering / in the corner / leaving" is an EXACT question here, not a threshold
# choice -- anything between the two values separates them. 0.5 is the midpoint-ish value
# that would still work on a track with smooth curvature transitions.
STRAIGHT_KAPPA = 0.5


def classify_phases(traj: list[dict], preview=None) -> np.ndarray:
    """Per-step track phase of a trajectory, as an array of ``PHASE_NAMES`` / ``'launch'``.

    Uses only the curvature-preview columns of the observation -- the actor's own inputs --
    so the label answers "what did the policy see", not "where on this track was it".
    ``here`` is kappa at the car, ``far`` is kappa at the last preview distance.
    """
    preview = CURVATURE_PREVIEW if preview is None else tuple(preview)
    if len(preview) < 2:
        raise ValueError('phase classification needs a curvature preview of at least 2 points')
    k0, kn = 6, 6 + len(preview) - 1
    if f'x{kn}' not in traj[0]:
        raise ValueError(f'trajectory has no column x{kn}; was the preview enabled?')
    here = np.array([abs(float(r[f'x{k0}'])) for r in traj])
    far = np.array([abs(float(r[f'x{kn}'])) for r in traj])
    s_arc = np.array([float(r['x0']) for r in traj])
    straight_here, straight_far = here < STRAIGHT_KAPPA, far < STRAIGHT_KAPPA
    out = np.where(straight_here & straight_far, 'straight',
          np.where(straight_here & ~straight_far, 'corner_entry',
          np.where(~straight_here & ~straight_far, 'apex', 'corner_exit')))
    out[s_arc <= 0.0] = 'launch'        # the s = -2 approach, before the start line
    return out


def select_track_phases(traj: list[dict], preview=None, quantile: float = 0.5,
                        near_rank: int = 0) -> dict[str, int]:
    """One representative step index per phase, for the plan-3 static test.

    The MIDDLE step of each phase's steps is taken rather than an extremum, so the probe
    state is typical of the phase instead of sitting on its edge. ``near_boundary`` is the
    largest ``|n|`` of the lap and ``launch`` is step 0, as in ``audit.py``.

    ``quantile`` / ``near_rank`` pick a DIFFERENT occurrence instead: each phase recurs in
    several separate segments of the lap (four corner entries, three straights), so quantile
    0.25 lands in another corner than 0.5, and ``near_rank=1`` is the second-highest ``|n|``
    peak at least ``NEAR_PEAK_SEPARATION`` steps from the first. ``prefill_boundary.py`` uses
    this so a second branch seed branches from new states, not from the first seed's again.
    """
    phase = classify_phases(traj, preview)
    n = np.array([abs(float(r['x1'])) for r in traj])
    out = {'launch': 0}
    for name in PHASE_NAMES:
        idx = np.flatnonzero(phase == name)
        if len(idx):
            out[name] = int(idx[min(len(idx) - 1, int(len(idx) * quantile))])
    on_track = np.flatnonzero(np.array([float(r['x0']) for r in traj]) > 0.0)
    peaks: list[int] = []
    for i in on_track[np.argsort(-n[on_track])]:
        if all(abs(int(i) - p) >= NEAR_PEAK_SEPARATION for p in peaks):
            peaks.append(int(i))
        if len(peaks) > near_rank:
            break
    if peaks:
        out['near_boundary'] = peaks[min(near_rank, len(peaks) - 1)]
    return out


NEAR_PEAK_SEPARATION = 10


def mu_phase_report(traj: list[dict], preview=None) -> dict:
    """Is mu actually state dependent? (plan 9, "state actor is really learning mu(s)")

    Reports, over the on-track part of one episode:
        mu_<phase>            mean mu in each track phase
        mu_phase_spread       max - min of those means; 0 for a global actor BY CONSTRUCTION
        mu_step_std           std of mu over time
        mu_rate_mean/max      |mu_t - mu_{t-1}|, the jitter the plan asks to watch before
                              deciding whether a rate penalty is needed (plan 11)
        mu_kappa_corr         correlation of mu with the curvature at the car
        mu_kappa_far_corr     ... and with the curvature one preview window ahead
    """
    preview = CURVATURE_PREVIEW if preview is None else tuple(preview)
    phase = classify_phases(traj, preview)
    mu = np.array([float(r['mu']) for r in traj])
    on = phase != 'launch'
    out = {}
    means = []
    for name in PHASE_NAMES:
        sel = (phase == name)
        out[f'mu_{name}'] = float(mu[sel].mean()) if sel.any() else float('nan')
        out[f'n_{name}'] = int(sel.sum())
        if sel.any():
            means.append(out[f'mu_{name}'])
    out['mu_phase_spread'] = float(max(means) - min(means)) if len(means) > 1 else float('nan')
    out['mu_step_std'] = float(mu[on].std()) if on.sum() > 1 else float('nan')
    d = np.abs(np.diff(mu)) if len(mu) > 1 else np.array([0.0])
    out['mu_rate_mean'] = float(d.mean())
    out['mu_rate_max'] = float(d.max())
    k0, kn = 6, 6 + len(preview) - 1
    here = np.array([abs(float(r[f'x{k0}'])) for r in traj])
    far = np.array([abs(float(r[f'x{kn}'])) for r in traj])
    corr = lambda a, b: (float(np.corrcoef(a, b)[0, 1])
                         if a.std() > 1e-12 and b.std() > 1e-12 else float('nan'))
    out['mu_kappa_corr'] = corr(mu[on], here[on])
    out['mu_kappa_far_corr'] = corr(mu[on], far[on])
    return out


def phase_observations(traj: list[dict], obs_dim: int, preview=None):
    """``(names, (k, obs_dim) float32 array)`` of the phase probe states of ``traj``."""
    idx = select_track_phases(traj, preview)
    names = list(idx)
    obs = np.array([[float(traj[idx[nm]][f'x{i}']) for i in range(obs_dim)] for nm in names],
                   dtype=np.float32)
    return names, obs


# ------------------------------------------------------------- checkpoint acceptance

# plan 9: grip enters the ordering between the lateral-error terms and timeout. Without it
# exp10's ordering called mu=0.090 "strictly acceptable" although it exceeded the friction
# limit twice -- i.e. it ranked a physically infeasible lap above the fastest feasible one.
ACCEPT_ORDER = ['completion', 'hard_environment_violation', 'nominal_boundary_violations',
                'a_lat_violations', 'max_a_lat_excess',
                'timeout', 'solver_failures', 'fallback_count', 'lap_time_interp_s']
N_ACCEPT_GATES = 8          # every key before lap_time_interp_s must be zero


def acceptance_key(result: dict, nominal_boundary: bool = True, a_lat: bool | None = None):
    """Lexicographic checkpoint/baseline ordering (checklist 3.2 + plan 9). Smaller is better.

    ``a_lat=False`` reproduces exp10's ordering exactly, so the two can be compared on the
    same runs instead of by argument (``analyze.py`` reports both). ``a_lat=None`` follows
    ALAT_MODE ('hard' -> True, 'report' -> False); callers judging a recorded run should pass
    that run's own mode (``alat_gate(cfg)``) rather than rely on the process default.
    """
    if a_lat is None:
        a_lat = ALAT_MODE == 'hard'
    inf = float('inf')
    lap = result.get('lap_time_interp_s')
    excess = result.get('max_a_lat_excess')
    if excess is None:
        excess = max(0.0, float(result.get('max_abs_a_lat', 0.0)) - ALAT_MAX)
    return (
        0 if result.get('completion') else 1,
        int(bool(result.get('hard_environment_violation', result.get('violation')))),
        int(result.get('nominal_boundary_violations', 0)) if nominal_boundary else 0,
        int(result.get('a_lat_violations', 0)) if a_lat else 0,
        float(excess) if a_lat else 0.0,
        int(bool(result.get('timeout'))),
        int(result.get('solver_failures', 0)),
        int(result.get('fallback_count', 0)),
        inf if lap is None else float(lap),
    )


def is_acceptable(result: dict, nominal_boundary: bool = True, a_lat: bool | None = None) -> bool:
    if a_lat is None:
        a_lat = ALAT_MODE == 'hard'
    key = acceptance_key(result, nominal_boundary, a_lat)[:N_ACCEPT_GATES]
    return not any(key)


def boundary_usage(result: dict) -> dict:
    """Report use of the soft 0.12 m band and violation of the absolute 0.17 m limit."""
    steps = max(1, int(result.get('steps', 0)))
    nominal_steps = int(result.get('nominal_boundary_violations', 0))
    max_abs_n = float(result.get('max_abs_n', float('inf')))
    return {
        'nominal_boundary_steps': nominal_steps,
        'nominal_boundary_fraction': nominal_steps / steps,
        'max_nominal_boundary_excess': max(0.0, max_abs_n - NOMINAL_N_MAX),
        'hard_boundary_excess': max(0.0, max_abs_n - HARD_N_MAX),
        'hard_boundary_substep_violation': bool(max_abs_n > HARD_N_MAX + 1e-12),
    }


def hard_max_acceptance_key(result: dict, a_lat: bool = False):
    """Ordering with 0.12 m as a soft/report-only band and 0.17 m as the hard limit.

    The environment checks 0.17 m only at control-step ends.  ``max_abs_n`` includes all plant
    integration substeps, so it is the authoritative quantity for the user's maximum boundary.
    Nominal-band usage is deliberately absent from the ordering and is reported separately by
    :func:`boundary_usage`.
    """
    inf = float('inf')
    lap = result.get('lap_time_interp_s')
    max_abs_n = float(result.get('max_abs_n', inf))
    excess = result.get('max_a_lat_excess')
    if excess is None:
        excess = max(0.0, float(result.get('max_abs_a_lat', 0.0)) - ALAT_MAX)
    return (
        0 if result.get('completion') else 1,
        int(bool(result.get('hard_environment_violation', result.get('violation')))
            or max_abs_n > HARD_N_MAX + 1e-12),
        int(result.get('a_lat_violations', 0)) if a_lat else 0,
        float(excess) if a_lat else 0.0,
        int(bool(result.get('timeout'))),
        int(result.get('solver_failures', 0)),
        int(result.get('fallback_count', 0)),
        inf if lap is None else float(lap),
    )


def hard_max_is_acceptable(result: dict, a_lat: bool = False) -> bool:
    return not any(hard_max_acceptance_key(result, a_lat=a_lat)[:-1])

def alat_gate(cfg: dict | None) -> bool:
    """Whether a_lat gates acceptance for a RECORDED run (its config's alat_mode).

    Runs written before R1 carry no alat_mode; they all ran with the grip gate on ('hard').
    """
    mode = ((cfg or {}).get('switches') or {}).get('alat_mode') or (cfg or {}).get('alat_mode')
    return (mode or 'hard') == 'hard'
