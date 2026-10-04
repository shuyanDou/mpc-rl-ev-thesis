"""Isolated exp09 configuration; all generated artifacts live in OUTPUT."""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'output/exp09_mpcc_mu'
ACADOS = ROOT.parent / 'acados'
if str(ACADOS / 'lib') not in os.environ.get('LD_LIBRARY_PATH', '').split(':'):
    os.environ['ACADOS_SOURCE_DIR'] = str(ACADOS)
    os.environ['LD_LIBRARY_PATH'] = str(ACADOS / 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', '')
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT / 'mplconfig'))
sys.path.insert(0, str(ROOT / 'scripts/race_car'))

import numpy as np
import torch
from leap_c.examples.race_car.env import RaceCarEnv, RaceCarEnvConfig, RaceCarRewardConfig
from sac_race_car_mixin import make_mismatched_dynamics_params
from episode_stats_wrapper import RaceCarEpisodeStats
from leap_c.examples.race_car.mpcc_learnable_planner_v2 import LearnableFrenetMpccPlannerV2, LearnableFrenetMpccPlannerV2Config
from leap_c.examples.race_car.mpcc_learnable_acados_ocp_v2 import export_learnable_mpcc_v2_frenet_ocp
from leap_c.examples.race_car.mpcc_weights_v2 import create_mpcc_v2_mu_only_params
from leap_c.examples.race_car.mpcc_initializer_v2 import FrenetMpccV2FeasibleInitializer
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.ocp.acados.parameters import AcadosParameterManager
from leap_c.ocp.acados.planner import AcadosPlanner
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch
from leap_c.planner import ControllerFromPlanner

DT = 0.2
MU_VALUES = [i / 100 for i in range(8, 21)]
REWARD = RaceCarRewardConfig(w_progress=120., w_time=186., w_bonus=30., w_violation=150.)

def log(title, body):
    with (OUTPUT / 'EXPERIMENT_LOG.md').open('a') as f:
        f.write(f'\n## {title}\n\n{datetime.now(ZoneInfo("Europe/Berlin")).isoformat()}\n\n{body}\n')

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))

def make_env(substeps=10):
    cfg = RaceCarEnvConfig(dt=DT, max_steps=100, reward=REWARD,
        dynamics_params=make_mismatched_dynamics_params())
    env = RaceCarEnv(cfg=cfg)
    original = env.integrator
    def integrate(x, u, dt):
        for _ in range(substeps):
            x = original(x, u, dt / substeps)
        return x
    env.integrator = integrate
    return RaceCarEpisodeStats(env)

class ExperimentPlanner(LearnableFrenetMpccPlannerV2):
    def __init__(self, solver='SQP', n=10, horizon=2., threads=1, tol=0.0001, rate_scale=10000., exact=True):
        self.cfg = LearnableFrenetMpccPlannerV2Config(N_horizon=n, T_horizon=horizon,
            learnable_weights='mu', mu_bounds=(0.08, 0.20), nlp_solver=solver,
            num_threads_batch_solver=threads, nlp_solver_tol_stat=tol)
        parameters = create_mpcc_v2_mu_only_params(mu_bounds=(0.08, 0.20))
        for parameter in parameters:
            if parameter.name == 'r_diag_sqrt':
                parameter.default = parameter.default * np.sqrt(rate_scale)
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        suffix = f'_exp09_{solver}_n{n}_t{round(horizon*1000)}_r{rate_scale:g}_tol{tol:.0e}'.replace('-', 'm').replace('.', 'p')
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
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer, export_directory=OUTPUT / 'controller_code',
            num_threads_batch_solver=threads, dtype=torch.float32)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)

def make_controller(**kwargs):
    return ControllerFromPlanner(ExperimentPlanner(**kwargs))

def rollout(controller, mu=0.1, policy=None, substeps=10):
    env = make_env(substeps)
    obs, _ = env.reset(seed=0)
    ctx = None
    rows = []
    done = False
    while not done:
        before = obs.copy()
        with torch.no_grad():
            ob = torch.tensor(obs, dtype=torch.float32)[None]
            if policy is None:
                ctx, action = controller(ob, torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
                actual_mu = mu
            else:
                result = policy(ob, ctx, deterministic=True)
                ctx, action = result.ctx, result.action
                actual_mu = result.param.item()
        obs, reward, terminated, truncated, info = env.step(action.numpy()[0])
        assert np.isfinite(obs).all(), 'nonfinite plant state'
        rows.append(dict(step=len(rows)+1, mu=actual_mu, reward=reward,
            status=int(np.asarray(ctx.status).reshape(-1)[0]),
            **{f'x{i}': float(v) for i,v in enumerate(before)},
            **{f'next_x{i}': float(v) for i,v in enumerate(obs)},
            u0=float(action[0,0]), u1=float(action[0,1])))
        done = terminated or truncated
    # Crossing times distinguish a real lap (s=0 to L) from the -2 m approach.
    states = np.array([r['x0'] for r in rows] + [float(obs[0])])
    def cross(s):
        ix = np.flatnonzero((states[:-1] <= s) & (states[1:] > s))
        if not len(ix): return None
        i = int(ix[0]); return DT*(i+(s-states[i])/(states[i+1]-states[i]))
    t0, tf = cross(0.), cross(env.unwrapped._pathlength)
    result = dict(mu=mu if policy is None else float(np.mean([r['mu'] for r in rows])),
        steps=len(rows), elapsed_s=len(rows)*DT, score=sum(r['reward'] for r in rows),
        completion=bool(terminated), violation=bool(info['task']['violation']),
        truncated=bool(truncated), solver_failures=sum(r['status'] != 0 for r in rows),
        max_abs_n=max(abs(r['next_x1']) for r in rows), s_end=float(obs[0]),
        finish_time_interp_s=tf, lap_time_interp_s=tf-t0 if tf is not None and t0 is not None else None)
    env.close()
    return result, rows

def save_csv(path, rows):
    import csv
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
