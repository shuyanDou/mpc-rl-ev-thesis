"""Layer-1 sensitivity benchmark: a scalar QP whose solution map is known in closed form.

    min_u  0.5 (u - p)^2 + 0.5 eps x_1^2     s.t.  -1 <= u <= 1,  x_1 = x_0 + u,  x_0 = 0

    =>  u*(p) = clip(p / (1 + eps), -1, 1),    du*/dp = 1/(1+eps) on (-1, 1), 0 outside,
        undefined at p = +-1 (the active set changes there).

``eps`` (1e-6) only keeps the terminal Hessian positive definite. The problem is built as a
one-stage acados OCP through leap-c's own ``AcadosParameterManager`` / ``AcadosDiffMpcTorch``,
so it exercises exactly the plumbing the race-car actor's du/dmu goes through:

* is ``p`` passed to acados as the learnable p_global it is declared as?
* does the backward solver's ``du0_dp_global`` equal torch autograd's dp.grad (VJP wiring)?
* does a central finite difference of the forward solution agree -- i.e. is the FD code sign
  and scale right?
* is a point within h of an active-set change marked "nondifferentiable" instead of compared?

A second variant sets HPIPM's ``tau_min`` > 0 (the R1 'smooth' profile idea): the barrier then
never reaches zero, the solution map is smoothed around p = +-1, and the derivative there moves
continuously between 0 and 1 instead of jumping.

Run:  python test_diff_mpc_scalar_qp.py     (or pytest; exits non-zero on any failure)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ACADOS = ROOT.parent / 'acados'
if str(ACADOS / 'lib') not in os.environ.get('LD_LIBRARY_PATH', '').split(':'):
    os.environ['ACADOS_SOURCE_DIR'] = str(ACADOS)
    os.environ['LD_LIBRARY_PATH'] = str(ACADOS / 'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', '')
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])

import casadi as ca
import gymnasium as gym
import numpy as np
import torch
from acados_template import AcadosOcp

from leap_c.ocp.acados.parameters import AcadosParameter, AcadosParameterManager
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch

EPS = 1e-6
H = 1e-4
P_GRID = (-2.0, -1.5, -1.05, -1.0, -0.9, -0.5, 0.0, 0.3, 0.9, 1.0, 1.05, 1.5, 2.0)
TOL = 1e-4


def build(tau_min: float | None, tag: str) -> AcadosDiffMpcTorch:
    params = [AcadosParameter('p', default=np.array([0.0]),
                              space=gym.spaces.Box(low=np.array([-3.0]), high=np.array([3.0]),
                                                   dtype=np.float64),
                              interface='learnable', splits='global')]
    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = 1
    ocp.solver_options.tf = 1.0
    pm = AcadosParameterManager(parameters=params, N_horizon=1)
    pm.assign_to_ocp(ocp)
    ocp.model.name = f'scalar_qp_{tag}'
    x, u = ca.SX.sym('x', 1), ca.SX.sym('u', 1)
    ocp.model.x, ocp.model.u = x, u
    ocp.model.disc_dyn_expr = x + u
    p = pm.get('p')
    ocp.cost.cost_type_0 = 'EXTERNAL'
    ocp.model.cost_expr_ext_cost_0 = 0.5 * (u - p) ** 2
    ocp.cost.cost_type_e = 'EXTERNAL'
    ocp.model.cost_expr_ext_cost_e = 0.5 * EPS * x ** 2
    ocp.constraints.x0 = np.array([0.0])
    ocp.constraints.lbu, ocp.constraints.ubu = np.array([-1.0]), np.array([1.0])
    ocp.constraints.idxbu = np.array([0])
    o = ocp.solver_options
    o.integrator_type = 'DISCRETE'
    o.nlp_solver_type = 'SQP'
    o.hessian_approx = 'EXACT'
    o.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
    o.nlp_solver_tol_stat = o.nlp_solver_tol_eq = o.nlp_solver_tol_ineq = o.nlp_solver_tol_comp = 1e-10
    o.qp_solver_tol_stat = o.qp_solver_tol_eq = o.qp_solver_tol_ineq = o.qp_solver_tol_comp = 1e-10
    o.qp_solver_iter_max = 200
    o.with_value_sens_wrt_params = True
    o.with_solution_sens_wrt_params = True
    o.with_batch_functionality = True
    if tau_min is not None:
        o.tau_min = tau_min
    return AcadosDiffMpcTorch(ocp, dtype=torch.float64, verbose=False)


def solve(dm, p: float, grad: bool = False):
    pt = torch.tensor([[p]], dtype=torch.float64, requires_grad=grad)
    ctx, u0, *_ = dm(torch.zeros(1, 1, dtype=torch.float64), p_global=pt)
    return pt, ctx, u0


def check(dm, smooth: bool) -> list[dict]:
    rows = []
    for p in P_GRID:
        pt, ctx, u0 = solve(dm, p, grad=True)
        u0.sum().backward()
        autograd = float(pt.grad[0, 0])
        sens = float(np.asarray(dm.sensitivity(ctx, 'du0_dp_global')).reshape(-1)[0])
        with torch.no_grad():
            up = float(solve(dm, p + H)[2][0, 0])
            um = float(solve(dm, p - H)[2][0, 0])
        fd = (up - um) / (2 * H)
        exact_u = float(np.clip(p / (1 + EPS), -1, 1))
        kink = abs(abs(p) - 1.0) <= H
        exact_d = None if kink else (1.0 / (1 + EPS) if abs(p) < 1 else 0.0)
        r = dict(p=p, u0=float(u0[0, 0]), exact_u0=exact_u, du_dp_backward=sens,
                 du_dp_autograd=autograd, du_dp_fd=fd, exact_du_dp=exact_d,
                 status=int(np.asarray(ctx.status).reshape(-1)[0]),
                 class_='nondifferentiable (active-set change within h)' if kink else 'smooth')
        r['ok_solution'] = smooth or abs(r['u0'] - exact_u) < TOL
        r['ok_backward_eq_autograd'] = abs(sens - autograd) < TOL
        if smooth:
            # tau_min > 0: no closed form, but the map must be monotone with 0 <= du/dp <= 1
            # and the backward derivative must still agree with the FD of the forward map
            r['ok_derivative'] = -TOL <= sens <= 1 + TOL and abs(sens - fd) < 1e-2
        else:
            r['ok_derivative'] = kink or (abs(sens - exact_d) < TOL and abs(fd - exact_d) < TOL)
        rows.append(r)
    return rows


def run() -> dict:
    out = {}
    for name, tau in (('exact_qp', None), ('smooth_tau1e-3', 1e-3)):
        dm = build(tau, name.replace('-', 'm').replace('.', 'p'))
        rows = check(dm, smooth=tau is not None)
        out[name] = dict(rows=rows, passed=all(r['ok_solution'] and r['ok_backward_eq_autograd']
                                               and r['ok_derivative'] for r in rows))
        print(f'\n== {name} ==  passed={out[name]["passed"]}')
        print('     p      u0   backward  autograd        fd   exact   class')
        for r in rows:
            print(f"{r['p']:6.2f} {r['u0']:7.4f} {r['du_dp_backward']:9.5f} {r['du_dp_autograd']:9.5f} "
                  f"{r['du_dp_fd']:9.5f} {str(r['exact_du_dp'])[:7]:>7}   {r['class_']}"
                  + ('' if r['ok_solution'] and r['ok_backward_eq_autograd'] and r['ok_derivative']
                     else '   <-- FAIL'))
    return out


def test_scalar_qp():
    res = run()
    assert all(v['passed'] for v in res.values()), res


if __name__ == '__main__':
    res = run()
    dest = ROOT / 'output/exp11_mpcc_mu_state/r1/phase1/scalar_qp_benchmark.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1))
    print('->', dest)
    sys.exit(0 if all(v['passed'] for v in res.values()) else 1)
