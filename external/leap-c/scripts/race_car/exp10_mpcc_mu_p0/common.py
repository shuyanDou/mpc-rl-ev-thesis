"""Isolated exp10 (P0-fixed MPCC-mu) configuration; all generated artifacts live in OUTPUT.

Differences from exp09 are exactly the items of ``P0_OPTIMIZATION_CHECKLIST.md`` that touch
the environment, the controller or the reward. Every one of them is annotated with the
section it implements so the diff can be audited against the checklist.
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
OUTPUT = ROOT / 'output/exp10_mpcc_mu_p0'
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
from sac_race_car_mixin import make_mismatched_dynamics_params
from leap_c.examples.race_car.mpcc_learnable_planner_v2 import LearnableFrenetMpccPlannerV2, LearnableFrenetMpccPlannerV2Config
from leap_c.examples.race_car.mpcc_learnable_acados_ocp_v2 import export_learnable_mpcc_v2_frenet_ocp
from leap_c.examples.race_car.mpcc_model_v2 import NX_MPCC_V2, NU_MPCC_V2, V_THETA_MAX_DEFAULT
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


def log(title, body):
    with (OUTPUT / 'EXPERIMENT_LOG.md').open('a') as f:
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

    def __call__(self, x, u, dt):
        h = dt / self.substeps
        self.max_abs_n = abs(float(x[1]))
        self.substep_saturation_hits = 0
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
    """

    def __init__(self, env: gym.Env, plant: SubstepPlant, timeout_penalty: float) -> None:
        super().__init__(env)
        self.plant = plant
        self.timeout_penalty = float(timeout_penalty)
        self._steps = 0
        self._return = 0.0
        self._max_abs_n = 0.0
        self._nominal = 0
        self._saturation_steps = 0

    def reset(self, *, seed=None, options=None):
        self._steps = 0
        self._return = 0.0
        self._max_abs_n = 0.0
        self._nominal = 0
        self._saturation_steps = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        violation = bool(info['task']['violation'])
        timeout = bool(truncated and not violation and not terminated)
        if timeout:
            reward = float(reward) - self.timeout_penalty
        max_abs_n = float(self.plant.max_abs_n)
        nominal = bool(max_abs_n > NOMINAL_N_MAX)
        self._steps += 1
        self._return += float(reward)
        self._max_abs_n = max(self._max_abs_n, max_abs_n)
        self._nominal += int(nominal)
        self._saturation_steps += int(self.plant.substep_saturation_hits > 0)
        info['exp'] = {
            'violation': violation,
            'hard_environment_violation': violation,
            'nominal_boundary_violation': nominal,
            'timeout': timeout,
            'done_for_value': bool(terminated or violation or timeout),
            'max_abs_n_substep': max_abs_n,
            'substep_saturation_hits': int(self.plant.substep_saturation_hits),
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
             reward: RaceCarRewardConfig | None = None):
    substeps = PLANT_SUBSTEPS if substeps is None else substeps
    saturation = SATURATION if saturation is None else saturation
    max_steps = MAX_STEPS if max_steps is None else max_steps
    cfg = RaceCarEnvConfig(dt=DT, max_steps=max_steps,
                           reward=REWARD if reward is None else reward,
                           dynamics_params=make_mismatched_dynamics_params())
    env = RaceCarEnv(cfg=cfg)
    plant = SubstepPlant(env, substeps, saturation)
    env.integrator = plant
    return ExpTaskWrapper(env, plant, timeout_penalty)


# ------------------------------------------------------------------ controller / planner

class ExperimentPlanner(LearnableFrenetMpccPlannerV2):
    """exp09's planner with an explicit warm-start mode (checklist 15).

    The base class shifts the horizon whenever ``ctx`` is not None, which silently also
    shifts when the *same* time index is re-solved from the replay buffer. ``no_shift()``
    makes that case explicit instead of inferring "time advanced" from "ctx exists".
    """

    def __init__(self, solver='SQP', n=N_HORIZON, horizon=T_HORIZON, threads=1, tol=0.0001,
                 rate_scale=10000., exact=True, mu_bounds=MU_BOX_SCAN, mu_default=None):
        mu_default = MU_DEFAULT if mu_default is None else float(mu_default)
        self.cfg = LearnableFrenetMpccPlannerV2Config(N_horizon=n, T_horizon=horizon,
            learnable_weights='mu', mu_bounds=tuple(mu_bounds), nlp_solver=solver,
            num_threads_batch_solver=threads, nlp_solver_tol_stat=tol)
        parameters = create_exp10_mu_only_params(tuple(mu_bounds), mu_default)
        for parameter in parameters:
            if parameter.name == 'r_diag_sqrt':
                parameter.default = parameter.default * np.sqrt(rate_scale)
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        # mu is an acados p_global, so mu_bounds does NOT enter the generated code and is
        # deliberately absent from the suffix: scan and training share one compilation.
        suffix = f'_exp10_{solver}_n{n}_t{round(horizon*1000)}_r{rate_scale:g}_tol{tol:.0e}'.replace('-', 'm').replace('.', 'p')
        ocp = export_learnable_mpcc_v2_frenet_ocp(pm, N_horizon=n, T_horizon=horizon,
            nlp_solver=solver, nlp_solver_tol_stat=tol, model_name_suffix=suffix)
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
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer, export_directory=OUTPUT / 'controller_code',
            num_threads_batch_solver=threads, dtype=torch.float32, verbose=False)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)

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
                   'threads', 'mu_default']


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
            max_steps=None, diagnostics=True):
    """One closed-loop episode. ``policy`` None = pure MPCC at a fixed mu."""
    env = make_env(substeps, saturation, max_steps)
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
        saturation_steps=int(episode.get('saturation_steps', 0)),
        max_kkt_stat=float(np.nanmax([r['kkt_stat'] for r in rows])),
        max_v_theta_saturation=float(np.nanmax([r.get('v_theta_saturation_fraction', np.nan) for r in rows])) if diagnostics else None,
        min_v=float(min(r['next_x3'] for r in rows)),
        stalled=bool(min(abs(r['next_x3']) for r in rows[-10:]) < 0.01) if len(rows) >= 10 else False,
        reverse_fraction=float(np.mean([r['next_x3'] < 0 for r in rows])),
        s_end=float(obs[0]), plant_substeps=substeps, saturation=saturation,
        finish_time_interp_s=tf, lap_time_interp_s=tf - t0 if tf is not None and t0 is not None else None)
    env.close()
    return result, rows


# ------------------------------------------------------------- checkpoint acceptance

ACCEPT_ORDER = ['completion', 'hard_environment_violation', 'nominal_boundary_violations',
                'timeout', 'solver_failures', 'fallback_count', 'lap_time_interp_s']


def acceptance_key(result: dict, nominal_boundary: bool = True):
    """Lexicographic checkpoint/baseline ordering (checklist 3.2). Smaller is better."""
    inf = float('inf')
    lap = result.get('lap_time_interp_s')
    return (
        0 if result.get('completion') else 1,
        int(bool(result.get('hard_environment_violation', result.get('violation')))),
        int(result.get('nominal_boundary_violations', 0)) if nominal_boundary else 0,
        int(bool(result.get('timeout'))),
        int(result.get('solver_failures', 0)),
        int(result.get('fallback_count', 0)),
        inf if lap is None else float(lap),
    )


def is_acceptable(result: dict, nominal_boundary: bool = True) -> bool:
    return acceptance_key(result, nominal_boundary)[:6] == (0, 0, 0, 0, 0, 0)
