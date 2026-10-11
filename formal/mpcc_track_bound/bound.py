"""Shared pieces of formal/mpcc_track_bound (PROTOCOL.md): starts, the platform configurations
of phase 1, the lap record with track exits and solver failures counted apart, and one lap.

The controller, plant, fallback and start jitter are formal/common/mpcc.py's, unchanged; a
configuration only sets the linear slack weight of the |n| <= 0.12 m bound (n_slack_l1), the
solver profile (tau_min 1e-3 'smooth' or 0 'tight') and the SQP iteration limit.
"""

from __future__ import annotations

import re

import numpy as np

from formal.common import mpcc as P

import common as exp12                                     # scripts/exp12 (path set by P)

from formal.mpcc_margin_schedule import margin as M

EXPERIMENT = "mpcc_track_bound"

# ----------------------------------------------------------------------------- starts

TUNE_STARTS = tuple(range(5000, 5020))          # phase 1 only (platform choice)
VALIDATION_STARTS = M.VALIDATION_STARTS          # 7000-7019, selection only
TEST_STARTS = tuple(range(8100, 8160))           # 60, reports only, each policy driven once
SPLITS = {"tune": TUNE_STARTS, "val": VALIDATION_STARTS, "test": TEST_STARTS}

# ------------------------------------------------------------------------------ rules

N_MAX = 0.12
RULES = ("pass_012", "track_012")
PRIMARY_RULE = "pass_012"

# ------------------------------------------------------------------- configurations

PROFILES = ("smooth", "tight")                   # exp12.SOLVER_PROFILES: tau_min 1e-3 / 0
Z_VALUES = (10.0, 30.0, 100.0, 1000.0)
BASE_MAX_ITER = P.SQP_MAX_ITER                   # 200


def config_name(z: float | None, profile: str, max_iter: int = BASE_MAX_ITER) -> str:
    """'z0p1_smooth' (z None = the current platform's 0.1), 'z100_tight', 'z30_smooth_it400'."""
    ztxt = "0p1" if z is None else f"{z:g}".replace(".", "p")
    name = f"z{ztxt}_{profile}"
    return name if max_iter == BASE_MAX_ITER else f"{name}_it{max_iter}"


def parse_config(name: str) -> dict:
    m = re.fullmatch(r"z([0-9p]+)_(smooth|tight)(?:_it(\d+))?", name)
    if m is None:
        raise ValueError(f"not a configuration name: {name}")
    z = None if m.group(1) == "0p1" else float(m.group(1).replace("p", "."))
    return dict(name=name, n_slack_l1=z, solver_profile=m.group(2),
                max_iter=int(m.group(3)) if m.group(3) else BASE_MAX_ITER)


CURRENT = config_name(None, "smooth")            # the platform of every earlier formal run
PHASE1_CONFIGS = tuple([CURRENT, config_name(None, "tight")]
                       + [config_name(z, p) for z in Z_VALUES for p in PROFILES])


def controller_kwargs(config: dict | str, **overrides) -> dict:
    """formal/common/mpcc.py's controller with this configuration's three settings.

    The current platform (z None, smooth, 200) gives exactly ``P.controller_kwargs(threads=1)``.
    """
    c = parse_config(config) if isinstance(config, str) else config
    kw = P.controller_kwargs(threads=1, solver_profile=c["solver_profile"],
                             nlp_solver_max_iter=c["max_iter"])
    kw["tol"] = exp12.SOLVER_PROFILES[c["solver_profile"]]["tol_stat"]
    if c["n_slack_l1"] is not None:
        kw["n_slack_l1"] = float(c["n_slack_l1"])
    kw.update(overrides)
    return kw


# ----------------------------------------------------------------------- one lap

def lap_record(result: dict, rows: list[dict], seed: int) -> dict:
    """margin.py's record (pass_012, pass_017) plus exits and solver failures apart."""
    rec = M.lap_record(result, rows, seed)
    exit_ = float(rec["max_abs_n"]) > N_MAX
    rec["exit_012"] = bool(exit_)
    rec["solver_fail"] = bool(rec["solver_failures"] > 0 or rec["fallback_count"] > 0)
    rec["track_012"] = bool(rec["completion"] and not exit_ and not rec["timeout"]
                            and not rec["reverse"])
    out = [r for r in rows if r["max_abs_n_substep"] > N_MAX]
    rec["exit_s"] = float(out[0]["x0"]) if out else None
    rec["fail_s"] = [round(float(r["x0"]), 3) for r in rows if r["status"] != 0]
    rec["fail_status"] = [int(r["status"]) for r in rows if r["status"] != 0]
    return rec


def drive(controller, fallback, seed: int, mu: float | None = None, policy=None) -> dict:
    """One evaluation lap from ``seed`` on the nominal car (constant ``mu`` or a ``policy``)."""
    env = P.make_start_env(seed)
    if policy is None:
        result, rows = exp12.rollout(controller, mu=mu, fallback=fallback, env=env, seed=seed,
                                     diagnostics=False)
    else:
        result, rows = exp12.rollout(controller, policy=policy, fallback=fallback, env=env,
                                     seed=seed, diagnostics=False)
    return lap_record(result, rows, seed)


def summarise(laps: list[dict], rule: str) -> dict:
    """``P.summarise`` under ``rule`` plus exit / solver-failure counts and wall time."""
    s = P.summarise([dict(r, passed=r[rule]) for r in laps])
    s.update(exit_laps=int(sum(r["exit_012"] for r in laps)),
             solver_fail_laps=int(sum(r["solver_fail"] for r in laps)),
             wall_s_mean=float(np.mean([r["wall_s"] for r in laps])) if laps else float("nan"),
             max_abs_n_median=float(np.median([r["max_abs_n"] for r in laps])) if laps else float("nan"))
    return s


def selection_key(summary: dict) -> tuple:
    return P.selection_key(summary)


def configure_evaluation() -> dict:
    """The platform's process switches, and a sub-step beyond 0.17 m ends the lap (as in every
    earlier evaluation of this platform; no passing lap reaches 0.17 m)."""
    return M.configure_evaluation()
