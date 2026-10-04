"""The tracking-NMPC race-car platform: one place that fixes the env, the controller, the
starts, the vehicles, the lap record and the admissibility rules.

Every formal NMPC experiment (the Q[0] sweeps now, the two SAC-FOP learners later) imports
this module, so a lap means the same thing in all of them. The settings are written out in
formal/nmpc_q0_sweeps/PROTOCOL.md; a change here is a change of protocol.

Controller: leap-c's Frenet NMPC `race_car_q0` (acados_ocp.py, param_interface "q0_only"):
N = 50, T = 1.0 s, Gauss-Newton Hessian (NONLINEAR_LS), SQP with tol 1e-4,
PARTIAL_CONDENSING_HPIPM, and at most NLP_MAX_ITER = 50 SQP iterations instead of leap-c's 200.
Only Q[0], the weight on the arc-length error, is set from outside; it is passed as
sqrt(Q[0] * N / T) because that is the parameter the OCP carries. The value is not clipped to the learnable box [0.01, 0.17], so sweeps can look above it.

Plant: RaceCarEnv with the MPC's own bicycle model (curriculum stage 2), dt = 0.02 s,
at most 1000 steps (20 s). Vehicles other than the nominal one scale Cm1, Cr0 and Cr2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from leap_c.examples.race_car.bicycle_model import DEFAULT_TRACK_FILE, get_track
from leap_c.examples.race_car.dynamics import RaceCarDynamicsParameters
from leap_c.examples.race_car.env import RaceCarEnv, RaceCarEnvConfig, RaceCarRewardConfig

CONTROLLER = "race_car_q0"
N_HORIZON = 50
T_HORIZON = 1.0
UNSCALE = N_HORIZON / T_HORIZON  # Q[0] = q_diag_sqrt_0**2 / UNSCALE (acados_ocp.py)

DT = 0.02
MAX_STEPS = 1000  # 20 s; a lap that has not finished by then is a timeout
N_LIMIT = 0.17  # env truncates at |n| > n_max + n_violation_margin = 0.12 + 0.05

# SQP iteration limit, set by Shuyan on 2026-10-04 (leap-c / acados example: 200). A converged
# solve needs 7 iterations (median; 99 % within 37), while about 11 % of the steps never
# converge and used to burn 2 x 200 iterations (warm start, then leap-c's cold retry), about
# 80 % of the computing time of a lap.
NLP_MAX_ITER = 50

Q0_BOX = (0.01, 0.17)  # the learnable box of race_car_q0
Q0_DEFAULT = 0.10  # the leap-c / acados example value

# 120 per metre of forward progress, -186 per second, +30 on completion, -150 on leaving the
# track. Progress is paid only while v > 0, so a lap driven backwards earns no progress.
REWARD = RaceCarRewardConfig(
    w_progress=120.0, w_time=186.0, w_bonus=30.0, w_violation=150.0,
    progress_forward_only=True,
)

# Starts: the car stands 2 m before the start line, as in leap-c, with (n, alpha) drawn
# uniformly within these half-widths; s stays at -2 m. Same jitter as the MPCC platform.
INIT_JITTER = (0.0, 0.02, 0.05)
# Sizes set by Shuyan on 2026-10-04 (were 30 / 30 / 10 starts and 10 vehicles): a pass rate
# on 5 starts cannot separate 100 % from about 60 %, so the experiments that need many
# starts, vehicles or seeds come later.
START_SEEDS = {
    "val": tuple(range(1000, 1005)),  # 5 starts, used only to select
    "test": tuple(range(2000, 2005)),  # 5 starts, used only to report
    "vehicle": tuple(range(3000, 3005)),  # 5 starts per vehicle of the per-vehicle sweep
}
NOMINAL_START = "nominal"  # the un-jittered leap-c start, kept as a reference to old runs

# Vehicles of the per-vehicle sweep: Cm1, Cr0, Cr2 each scaled by U[0.90, 1.10], drawn once.
VEHICLE_SEED = 20261004
VEHICLE_SCALE_RANGE = (0.90, 1.10)
N_VEHICLES = 3  # the first 3 of the same draw as the earlier 10-vehicle fleet

# The track's curvature is 0 on straights and +-4 in corners; anything below this is straight.
STRAIGHT_KAPPA = 0.5

# acados status codes that appear on this platform
STATUS_OK, STATUS_NAN, STATUS_MAXITER, STATUS_MINSTEP, STATUS_QP = 0, 1, 2, 3, 4


@dataclass(frozen=True)
class Vehicle:
    vehicle_id: str
    cm1: float = 1.0
    cr0: float = 1.0
    cr2: float = 1.0

    def params(self) -> RaceCarDynamicsParameters:
        p = RaceCarDynamicsParameters()
        return RaceCarDynamicsParameters(
            m=p.m, C1=p.C1, C2=p.C2, Cm1=p.Cm1 * self.cm1, Cm2=p.Cm2,
            Cr0=p.Cr0 * self.cr0, Cr2=p.Cr2 * self.cr2,
        )


NOMINAL = Vehicle("nominal")


def sampled_vehicles() -> list[Vehicle]:
    """The fixed fleet of the per-vehicle sweep (same list on every machine)."""
    rng = np.random.default_rng(VEHICLE_SEED)
    lo, hi = VEHICLE_SCALE_RANGE
    return [
        Vehicle(f"car{i:02d}", *(round(float(x), 6) for x in rng.uniform(lo, hi, size=3)))
        for i in range(N_VEHICLES)
    ]


def q0_to_param(q0: float) -> float:
    return float(np.sqrt(q0 * UNSCALE))


def make_controller(num_threads_batch_solver: int | None = 1, n_batch_init: int | None = 1,
                    nlp_solver_max_iter: int = NLP_MAX_ITER):
    """race_car_q0 with leap-c's default solver settings; code in a private temp dir.

    A sweep solves one OCP at a time, so it needs one solver and one thread (leap-c's defaults,
    256 pre-allocated solvers and 4 threads, take 1.6 GB per process and spin idle threads).
    Neither changes a batch-1 solve; reconcile.py checks that bitwise. None = leap-c default.
    """
    from leap_c.examples import create_controller

    kwargs = {"nlp_solver_max_iter": nlp_solver_max_iter}
    if num_threads_batch_solver is not None:
        kwargs["num_threads_batch_solver"] = num_threads_batch_solver
    if n_batch_init is not None:
        kwargs["n_batch_init"] = n_batch_init
    return create_controller(CONTROLLER, None, **kwargs)


def make_env(vehicle: Vehicle = NOMINAL, jitter: bool = True) -> RaceCarEnv:
    cfg = RaceCarEnvConfig(
        dt=DT, max_steps=MAX_STEPS, reward=REWARD, dynamics_params=vehicle.params(),
        randomize_init_state=jitter, init_state_jitter=INIT_JITTER if jitter else (0.0,) * 3,
    )
    return RaceCarEnv(cfg=cfg)


# ------------------------------------------------------------------- track position

def _kappa_fn():
    s, _, _, _, kappa = get_track(DEFAULT_TRACK_FILE)
    length = float(s[-1])
    s_ext = np.concatenate([s - length, s, s + length])
    k_ext = np.concatenate([kappa, kappa, kappa])
    return (lambda q: np.interp(np.asarray(q, dtype=float), s_ext, k_ext)), length


KAPPA, TRACK_LENGTH = _kappa_fn()


def on_straight(s: float, lead: float = 0.0) -> bool:
    """True when the track `lead` metres ahead of arc length s is straight."""
    return bool(abs(float(KAPPA(s + lead))) < STRAIGHT_KAPPA)


class ConstantQ0:
    def __init__(self, q0: float):
        self.q0 = float(q0)

    def __call__(self, obs: np.ndarray) -> float:
        return self.q0


class StraightCornerQ0:
    """Q[0] = q_straight while the track `lead` metres ahead is straight, else q_corner.

    The weight switches in one step (no rate limit); the old K-hold sweep found the weight
    needs no bandwidth, so a step switch costs nothing a smooth one would save.
    """

    def __init__(self, q_straight: float, q_corner: float, lead: float):
        self.q_straight, self.q_corner, self.lead = float(q_straight), float(q_corner), float(lead)

    def __call__(self, obs: np.ndarray) -> float:
        return self.q_straight if on_straight(float(obs[0]), self.lead) else self.q_corner


# ------------------------------------------------------------------- one lap

def _crossing_time(s: np.ndarray, level: float) -> float:
    """Interpolated time at which the arc length first passes `level`; nan if never."""
    ix = np.flatnonzero((s[:-1] <= level) & (s[1:] > level))
    if not len(ix):
        return float("nan")
    i = int(ix[0])
    return DT * (i + (level - s[i]) / (s[i + 1] - s[i]))


def rollout(controller, env: RaceCarEnv, q0_policy, start: int | str) -> dict:
    """One closed-loop lap; `start` is a start seed or NOMINAL_START. Deterministic."""
    import torch

    if start == NOMINAL_START:
        obs, _ = env.reset(state_0=env.cfg.init_state)
    else:
        obs, _ = env.reset(seed=int(start))
    x0 = obs[:6].copy()
    ctx = None
    s_hist, v_hist, n_hist, q0_hist, status = [float(obs[0])], [], [], [], []
    score = 0.0
    terminated = truncated = violation = False
    t0 = time.perf_counter()
    while not (terminated or truncated):
        q0 = float(q0_policy(obs))
        q0_hist.append(q0)
        param = torch.tensor([[q0_to_param(q0)]], dtype=torch.float32)
        ctx, action = controller(torch.tensor(obs, dtype=torch.float32)[None], param, ctx=ctx)
        status.append(int(np.asarray(ctx.status).reshape(-1)[0]))
        obs, reward, terminated, truncated, info = env.step(action[0].detach().cpu().numpy())
        score += float(reward)
        violation |= bool(info["task"]["violation"])
        s_hist.append(float(obs[0]))
        v_hist.append(float(obs[3]))
        n_hist.append(abs(float(obs[1])))
    wall = time.perf_counter() - t0

    s = np.array(s_hist)
    st = np.array(status)
    q = np.array(q0_hist)
    v = np.array(v_hist)
    fail = np.flatnonzero(st != STATUS_OK)
    straight = np.array([on_straight(x) for x in s[:-1]])
    rec = dict(
        s0=float(x0[0]), n0=float(x0[1]), alpha0=float(x0[2]),
        steps=len(st), elapsed_s=len(st) * DT,
        completed=bool(terminated), violation=violation,
        timeout=bool(truncated and not violation),
        lap_time=_crossing_time(s, TRACK_LENGTH),  # from the standing start to the finish line
        flying_time=_crossing_time(s, TRACK_LENGTH) - _crossing_time(s, 0.0),  # line to line
        score=score,
        max_abs_n=float(max(n_hist)),
        min_v=float(v.min()),
        reverse_fraction=float((v < 0.0).mean()),
        n_status_nonzero=int(len(fail)),
        n_status_maxiter=int((st == STATUS_MAXITER).sum()),
        n_status_qp=int((st == STATUS_QP).sum()),
        n_status_other=int(((st != STATUS_OK) & (st != STATUS_MAXITER) & (st != STATUS_QP)).sum()),
        first_fail_step=int(fail[0]) if len(fail) else -1,
        q0_mean=float(q.mean()), q0_min=float(q.min()), q0_max=float(q.max()),
        q0_std=float(q.std()),
        frac_straight=float(straight.mean()),
        wall_s=round(wall, 2),
    )
    rec.update(admissibility(rec))
    return rec


# ------------------------------------------------------------------- admissibility

# Every lap of this controller contains non-converged solves: about 10 % of the steps end at
# the 200-iteration limit (status 2) and a few in a QP failure (status 4), at every Q[0] and
# also at the leap-c default. The protocol's "no solver failure" clause therefore rejects
# every lap. All three readings are recorded; which one is primary is a protocol decision
# (see PROTOCOL.md). Selection inside the sweeps uses RULE_SELECT.
RULES = ("pass_track", "pass_no_qp_fail", "pass_strict")
RULE_SELECT = "pass_track"


def admissibility(rec: dict) -> dict:
    """pass_track: completed, never off the track, never backwards, within 20 s.
    pass_no_qp_fail: pass_track and no status other than 0 or 2 (iteration limit).
    pass_strict: pass_track and every solve returned status 0.
    """
    track = bool(
        rec["completed"] and not rec["violation"] and rec["reverse_fraction"] == 0.0
        and rec["max_abs_n"] <= N_LIMIT and np.isfinite(rec["lap_time"])
        and rec["lap_time"] <= MAX_STEPS * DT
    )
    no_qp = track and rec["n_status_qp"] == 0 and rec["n_status_other"] == 0
    return dict(pass_track=track, pass_no_qp_fail=no_qp,
                pass_strict=track and rec["n_status_nonzero"] == 0)


# ------------------------------------------------------------------- selection rule

def rank_key(laps: list[dict], rule: str = RULE_SELECT) -> tuple[float, float]:
    """Lexicographic: higher pass rate first, then lower mean lap time of the passing laps.

    Smaller key = better. Used for every constant and every schedule.
    """
    passed = [r for r in laps if r[rule]]
    rate = len(passed) / len(laps) if laps else 0.0
    mean_t = float(np.mean([r["lap_time"] for r in passed])) if passed else float("inf")
    return (-rate, mean_t)
