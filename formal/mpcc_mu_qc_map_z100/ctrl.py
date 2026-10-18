"""The q_c controller of formal/mpcc_contour_weight with every soft constraint's linear slack weight
at 100 (PROTOCOL.md).

``export_qc_ocp`` is used unchanged; afterwards the linear slack weights of all five soft
constraints (a_long, a_lat, |n|, D, delta) are set to ``SLACK_L1`` (the |n| bound already had 100;
the other four had COST_SCALE * 100 = 0.1). The quadratic slack weights (0.001) and everything else
stay as they were. ``slack_l1=None`` keeps the old weights, which reproduces qc.py's controller
(the reconcile stage of ``map.py`` checks this on laps).

The fallback is the same controller at the platform defaults (mu 0.10, q_c 10), so a failed solve
is taken over on the new platform, not on the old one.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from formal.common import mpcc as P
from formal.mpcc_track_bound import bound as B
from formal.mpcc_contour_weight import qc as Q
from formal.mpcc_mu_qc_map import map as M

import common as exp12                                     # scripts/exp12
from leap_c.examples.race_car.mpcc_initializer_v2 import FrenetMpccV2FeasibleInitializer
from leap_c.examples.race_car.mpcc_learnable_planner_v2 import (
    LearnableFrenetMpccPlannerV2, LearnableFrenetMpccPlannerV2Config,
)
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.ocp.acados.parameters import AcadosParameter, AcadosParameterManager
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch
from leap_c.planner import ControllerFromPlanner

SLACK_L1 = 100.0                        # linear slack weight of all five soft constraints
SOFT_NAMES = ("a_long", "a_lat", "n", "D", "delta")   # order of con_h_expr
MU_FALLBACK = 0.10                      # the platform defaults for the fallback re-solve
QC_FALLBACK = Q.QC_DEFAULT              # 10


class Z100Planner(exp12.ExperimentPlanner):
    """qc.QcPlanner with the linear slack weights overridden after the OCP is exported."""

    def __init__(self, mu: float, slack_l1: float | None = SLACK_L1, threads: int = 1) -> None:
        self.warm_start_mode = "shifted"
        self.solver_profile = Q.SOLVER_PROFILE
        prof = exp12.SOLVER_PROFILES[Q.SOLVER_PROFILE]
        n, horizon = exp12.N_HORIZON, exp12.T_HORIZON
        self.cfg = LearnableFrenetMpccPlannerV2Config(
            N_horizon=n, T_horizon=horizon, learnable_weights="mu", mu_bounds=Q.QC_BOX,
            nlp_solver="SQP", num_threads_batch_solver=threads,
            nlp_solver_tol_stat=prof["tol_stat"], nlp_solver_tol_eq=prof["tol_eq"],
            nlp_solver_tol_ineq=prof["tol_ineq"], nlp_solver_tol_comp=prof["tol_comp"],
            qp_tol=prof["qp_tol"], tau_min=prof["tau_min"])
        parameters = [AcadosParameter(
            "q_c", default=np.array([Q.QC_DEFAULT]),
            space=gym.spaces.Box(low=np.array([Q.QC_BOX[0]]), high=np.array([Q.QC_BOX[1]]),
                                 dtype=np.float64),
            interface="learnable", splits="global")]
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        suffix = (f"_mu{Q.tag(Q.mu_compiled(mu))}_nz{Q.tag(Q.N_SLACK_L1)}_nb{Q.tag(Q.N_BOUND)}"
                  f"_{Q.SOLVER_PROFILE}_exact")
        if slack_l1 is not None:
            suffix += f"_zall{Q.tag(slack_l1)}"
        ocp = Q.export_qc_ocp(pm, mu=mu, N_horizon=n, T_horizon=horizon,
                              tol_stat=prof["tol_stat"], tol_eq=prof["tol_eq"],
                              tol_ineq=prof["tol_ineq"], tol_comp=prof["tol_comp"],
                              qp_tol=prof["qp_tol"], tau_min=prof["tau_min"],
                              model_name_suffix=suffix)
        if slack_l1 is not None:
            z = float(slack_l1) * np.ones(len(SOFT_NAMES))
            ocp.cost.zl = z
            ocp.cost.zu = z.copy()
        self.slack_l1 = slack_l1
        self.model_name = ocp.model.name
        self.mu = Q.mu_compiled(mu)
        initializer = FrenetMpccV2FeasibleInitializer(ocp)
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer, num_threads_batch_solver=threads,
                                dtype=torch.float32, verbose=False)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)


def make_controller(mu: float, slack_l1: float | None = SLACK_L1, threads: int = 1):
    return ControllerFromPlanner(Z100Planner(mu, slack_l1=slack_l1, threads=threads))


class _Fallback(exp12.Fallback):
    """exp12's layered fallback whose level-1 re-solve uses this platform at (mu 0.10, q_c 10)."""

    def __init__(self, slack_l1: float | None) -> None:
        super().__init__(dict(n=exp12.N_HORIZON), exp12.make_env().unwrapped.cfg,
                         default_mu=QC_FALLBACK)
        self._slack_l1 = slack_l1

    @property
    def controller(self):
        if self._controller is None:
            self._controller = make_controller(MU_FALLBACK, slack_l1=self._slack_l1)
        return self._controller


def make_fallback(slack_l1: float | None = SLACK_L1):
    """slack_l1 None = the old platform's fallback (qc.make_fallback), for the reconcile."""
    return Q.make_fallback() if slack_l1 is None else _Fallback(slack_l1)


def a_lat_of(x: np.ndarray) -> float:
    """a_lat = C2 v^2 delta + F sin(C1 delta) / m of a 6-state, nominal vehicle (= the OCP's)."""
    from leap_c.examples.race_car.bicycle_model import VEHICLE_PARAMS_DEFAULT as vp
    v, D, delta = float(x[3]), float(x[4]), float(x[5])
    F = (vp["Cm1"] - vp["Cm2"] * v) * D - vp["Cr2"] * v * v - vp["Cr0"] * np.tanh(5 * v)
    return vp["C2"] * v * v * delta + F * np.sin(vp["C1"] * delta) / vp["m"]


def drive(controller, fallback, q_c: float, seed: int) -> dict:
    """map.drive (this protocol's starts and lap record) plus a_lat at the control instants."""
    env = M.make_env(seed)
    result, rows = exp12.rollout(controller, mu=q_c, fallback=fallback, env=env, seed=seed,
                                 diagnostics=True)
    rec = B.lap_record(result, rows, seed)
    for k in [k for k in rec if k.startswith("mu")]:
        rec.pop(k)
    node = np.abs([a_lat_of([r[f"next_x{i}"] for i in range(6)]) for r in rows])
    rec.update(q_c=float(q_c), n0=float(rows[0]["x1"]), alpha0=float(rows[0]["x2"]),
               max_abs_a_lat_node=float(node.max()), a_lat_node_over=int((node > 4.0 + 1e-9).sum()),
               max_abs_a_long_lap=float(max(r["max_abs_a_long"] for r in rows)),
               saturation_steps=int(result.get("saturation_steps", 0)),
               fallback_levels=[str(r["fallback_type"]) for r in rows if r.get("fallback_used")],
               **Q.lap_extras(rows), **Q.plan_extras(rows))
    return rec
