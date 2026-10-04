"""The MPCC progress-weight (mu) platform shared by every formal race-car MPCC experiment.

The platform is the development setting of exp12 and exp13 task 1 (code in
external/leap-c/scripts/exp12, committed with the vendored leap-c), which Shuyan chose on
2026-10-05 over the 0.02 s / N = 50 variant (that variant left 26-30 % of the SQP solves
unconverged and took 15 times longer per lap). Everything below is imported from scripts/exp12,
never copied; this module only pins the switches and owns the start seeds and vehicle lists.

Controller   learnable Frenet MPCC v2, only mu learnable, box [0.08, 0.14], default 0.10;
             N = 20 stages over T = 2 s; full SQP, exact Hessian, PROJECT regularisation 1e-6,
             funnel L1 line search, HPIPM partial condensing; the "smooth" profile: all four
             tolerances and the QP tolerance 1e-6, HPIPM tau_min 1e-3; shifted warm start;
             SQP iteration limit SQP_MAX_ITER.
Plant        the MPC's own vehicle ("nominal" plant mode), control step 0.1 s integrated in 5
             substeps of 0.02 s with per-substep actuator saturation; at most 200 steps (20 s).
Fallback     1. re-solve with the default mu 0.10 on a separate solver, 2. next control of the
             last successful plan, 3. emergency brake and straighten.
Pass         lap completed, |n| <= 0.17 m at every plant substep, no solver failure, no
             fallback, no timeout, never moving backwards (v < 0 at no step).

All start seeds below are disjoint from the seeds used in development (0, 101, 102, 3000-3029,
4000-4029, 6000-6059), so no formal validation or test lap was seen while the settings were
being developed.
"""

from __future__ import annotations

import sys

import numpy as np

from formal.common.paths import LEAPC_ROOT, REPO_ROOT

EXP12_DIR = LEAPC_ROOT / "scripts" / "exp12"
if str(EXP12_DIR) not in sys.path:
    sys.path.insert(0, str(EXP12_DIR))   # exp12's common.py adds scripts/race_car itself

import common as exp12  # noqa: E402  (scripts/exp12/common.py; needs the sys.path entry above)
from prefill_boundary import INIT_JITTER, make_perturbed_env  # noqa: E402

# ------------------------------------------------------------------------- controller

MU_BOX = (0.08, 0.14)
MU_INIT = 0.10            # initial deterministic mu of every actor, and the fallback's mu
# 200, the development value. Shuyan's list said 50, but on this platform 50 leaves solves
# unconverged in every lap (0 of 49 development sweep laps pass at 50, 22 of 49 at 200,
# and every lap at 200 is bitwise identical to the development sweep; PROTOCOL.md).
SQP_MAX_ITER = 200
SWITCHES = dict(alat_mode="report", plant_mode="nominal", warm_start_mode="shifted",
                solver_profile="smooth")
assert exp12.MU_DEFAULT == MU_INIT, "the fallback re-solves at common.MU_DEFAULT"


def configure(log_file=None) -> dict:
    """Set the exp12 process switches for this platform; returns them for the run config."""
    return exp12.configure_run(log_file=log_file, **SWITCHES)


def controller_kwargs(threads: int = 1, **overrides) -> dict:
    kw = exp12.controller_kwargs(mu_bounds=MU_BOX, mu_default=MU_INIT, threads=threads,
                                 warm_start_mode=SWITCHES["warm_start_mode"],
                                 solver_profile=SWITCHES["solver_profile"],
                                 nlp_solver_max_iter=SQP_MAX_ITER)
    kw.update(overrides)
    return kw


# ----------------------------------------------------------------- starts and vehicles

# Start = the leap-c start s = -2 m, standing, with n ~ U[-0.02, 0.02] m and
# alpha ~ U[-0.05, 0.05] rad drawn by the environment's generator seeded with the start seed
# (INIT_JITTER, the same jitter as every development sweep). Seed 0 is the un-jittered start; it
# links the formal numbers to the single-start development numbers and is never used to select
# or to report.
LINK_START = 0
VALIDATION_STARTS = tuple(range(7000, 7005))     # 5 per vehicle, selection only
NOMINAL_TEST_STARTS = tuple(range(8000, 8060))   # 60, nominal-car reports of selected policies
VEHICLE_TEST_STARTS = tuple(range(9000, 9010))   # 10 per test vehicle
VEHICLE_SELECT_STARTS = VEHICLE_TEST_STARTS[:5]  # per-vehicle best constant: chosen on these,
VEHICLE_REPORT_STARTS = VEHICLE_TEST_STARTS[5:]  # reported on these

NOMINAL = (1.0, 1.0, 1.0)                        # (Cm1, Cr0, Cr2) scales
TRAIN_SCALE_RANGE = (0.95, 1.05)                 # random-vehicle training, per episode
VALIDATION_VEHICLE_SEED = 20261005


def validation_vehicles() -> tuple[tuple[float, float, float], ...]:
    """Nominal + 8 vehicles drawn once inside the training range (fixed seed)."""
    rng = np.random.default_rng(VALIDATION_VEHICLE_SEED)
    drawn = rng.uniform(*TRAIN_SCALE_RANGE, size=(8, 3))
    return (NOMINAL,) + tuple(tuple(round(float(x), 4) for x in row) for row in drawn)


SINGLE_PARAMETER_LEVELS = (0.90, 0.92, 0.95, 0.97, 1.03, 1.05, 1.08, 1.10)
MULTI_PARAMETER_TEST = (
    (0.95, 1.05, 1.05),   # weaker drive, more resistance, inside the training range
    (1.05, 0.95, 0.95),   # stronger drive, less resistance, inside
    (0.92, 1.08, 1.08),   # weaker / more, outside
    (1.08, 0.92, 0.92),   # stronger / less, outside
    (0.95, 1.05, 0.95),   # mixed, inside
    (1.05, 0.95, 1.05),   # mixed, inside
)


def test_vehicles() -> tuple[tuple[float, float, float], ...]:
    """The fixed test list: nominal, each scale alone at 8 levels (24), 6 combinations = 31."""
    single = []
    for i in range(3):
        for level in SINGLE_PARAMETER_LEVELS:
            sc = [1.0, 1.0, 1.0]
            sc[i] = level
            single.append(tuple(sc))
    return (NOMINAL,) + tuple(single) + MULTI_PARAMETER_TEST


def in_training_range(scales) -> bool:
    lo, hi = TRAIN_SCALE_RANGE
    return all(lo - 1e-9 <= s <= hi + 1e-9 for s in scales)


def make_start_env(seed: int, scales=NOMINAL):
    """Environment for one evaluation lap: given vehicle, jittered start (un-jittered for 0)."""
    return make_perturbed_env(tuple(scales), None if seed == LINK_START else INIT_JITTER,
                              seed=seed)


# ------------------------------------------------------------------------ lap record

def lap_record(result: dict, rows: list[dict], seed: int, scales=NOMINAL) -> dict:
    """Scalar summary of one lap from exp12's ``rollout``, with the formal pass rule."""
    exp12.annotate_acceptance(result)
    s = np.array([r["x0"] for r in rows])
    mu = np.array([r["mu"] for r in rows])
    on_lap = s > 0.0
    mu_lap = mu[on_lap] if on_lap.any() else mu
    rec = {k: v for k, v in result.items() if not isinstance(v, (dict, list, tuple))}
    rec.update(
        seed=int(seed), scales=[float(x) for x in scales],
        reverse=bool(result["reverse_fraction"] > 0.0),
        passed=bool(result["is_acceptable_hard_max"]) and result["reverse_fraction"] == 0.0,
        mu_lap_mean=float(mu_lap.mean()), mu_lap_p10=float(np.percentile(mu_lap, 10)),
        mu_lap_p90=float(np.percentile(mu_lap, 90)),
        mu_box_lo_fraction=float(np.mean(mu_lap <= MU_BOX[0] + 0.002)),
        mu_box_hi_fraction=float(np.mean(mu_lap >= MU_BOX[1] - 0.002)),
    )
    rec["mu_lap_p90_p10"] = rec["mu_lap_p90"] - rec["mu_lap_p10"]
    return {k: (bool(v) if isinstance(v, np.bool_) else
                float(v) if isinstance(v, np.floating) else
                int(v) if isinstance(v, np.integer) else v) for k, v in rec.items()}


def summarise(laps: list[dict]) -> dict:
    """Pass count and the lap-time / mu statistics used by the selection rule."""
    passed = [r for r in laps if r["passed"]]
    completed = [r for r in laps if r["completion"]]
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
    return dict(
        n_laps=len(laps), pass_count=len(passed),
        pass_rate=len(passed) / len(laps) if laps else float("nan"),
        mean_lap_passed=mean([r["lap_time_interp_s"] for r in passed]),
        mean_lap_completed=mean([r["lap_time_interp_s"] for r in completed]),
        violation_laps=sum(bool(r["violation"]) for r in laps),
        hard_substep_laps=sum(bool(r.get("hard_boundary_substep_violation")) for r in laps),
        solver_failure_laps=sum(r["solver_failures"] > 0 for r in laps),
        fallback_laps=sum(r["fallback_count"] > 0 for r in laps),
        timeout_laps=sum(bool(r["timeout"]) for r in laps),
        reverse_laps=sum(r["reverse"] for r in laps),
        max_abs_n=max(r["max_abs_n"] for r in laps) if laps else float("nan"),
        mu_lap_mean=mean([r["mu_lap_mean"] for r in laps]),
        mu_lap_p90_p10=mean([r["mu_lap_p90_p10"] for r in laps]),
        mu_box_lo_fraction=mean([r["mu_box_lo_fraction"] for r in laps]),
        mu_box_hi_fraction=mean([r["mu_box_hi_fraction"] for r in laps]),
    )


def selection_key(summary: dict) -> tuple:
    """Shared selection rule: more passing laps first, then the lower mean passing lap time."""
    lap = summary["mean_lap_passed"]
    return (-summary["pass_count"], lap if np.isfinite(lap) else float("inf"))


# ------------------------------------------------------------------- pair supervision

# exp13 task 1's merged same-state pair data (combined_multiscale_v1), copied unchanged into
# the repo so every machine trains on the same bytes (sha256 in its summary.json).
PAIR_DATA = REPO_ROOT / "formal" / "data" / "pairs_combined_multiscale_v1"
PAIR_TRAIN = PAIR_DATA / "smooth" / "train.jsonl"
PAIR_HOLDOUT = PAIR_DATA / "smooth" / "holdout.jsonl"
CLIFF_HOLDOUT = PAIR_DATA / "cliff" / "holdout.jsonl"
PAIR_HOLDOUT_H = 0.01      # the held-out pairs are read at h = 0.01, as in development
