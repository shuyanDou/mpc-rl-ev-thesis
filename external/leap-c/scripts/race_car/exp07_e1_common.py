"""Shared lap-validity logic for exp07 E1. Deliberately free of acados/torch imports so the
plotting script can use it without triggering the sweep script's LD_LIBRARY_PATH re-exec.

WHY THIS EXISTS
---------------
``terminated and not truncated and not violation`` is NOT sufficient to call a lap valid.
The env terminates on ``s > pathlength`` without ever checking heading (see the note in
race_car/env.py), so a car that turns around and covers the track backwards still trips the
"lap complete" branch and collects the +30 completion bonus. exp05 already lost a result to
this: its highest-scoring validation lap was a reverse-driven one.

HOW A REVERSE LAP IS IDENTIFIED
-------------------------------
Every genuine forward lap covers the SAME fixed geometry, so with a fixed reward its score
is an affine function of lap time alone:

    score = w_bonus + w_progress * L_forward - w_time * T

Measured over the 79 completed laps of the stage-2 sweep, 74 of them sit on
``score = -183.6 * T + 1302.4`` with a residual standard deviation of 1.39 points -- the
fitted slope recovers ``w_time = 186`` per second. The other five sit 531 to 853 points
BELOW that line, because ``progress_forward_only=True`` pays nothing for ground re-covered
after reversing. There is no ambiguity in the gap: the worst inlier is -8, the best outlier
-531.

Re-simulated and confirmed directly (2026-08-02): those five laps spend 41-65% of their
steps at ``v < 0`` with ``|alpha| > pi/2`` and reach ``v = -2.6 m/s``, while two laps on the
line spend 0.0% of steps at ``v < 0``. The residual test is therefore a measurement of the
same thing the state trajectory shows, not a heuristic.
"""

from __future__ import annotations

import numpy as np

# Separation between inliers (worst -8) and reverse laps (best -531) is two orders of
# magnitude, so this threshold is not a tuned parameter -- anything in [20, 400] gives the
# identical partition.
REVERSE_RESIDUAL_TOL = -50.0


# A forward lap measures exactly 0.0% of steps at v < 0; a reverse lap measures 40-65%.
# Any cut in between gives the same partition.
REVERSE_FRACTION_TOL = 0.05


def flag_reverse_laps(rows, *, score_key="score", time_key="lap_time",
                      valid_key="clean", frac_key="frac_reverse") -> dict[str, float]:
    """Tag every completed lap in ``rows`` with ``is_reverse`` and ``score_residual``.

    Prefers the DIRECT measurement: if a row carries ``frac_reverse`` (the fraction of steps
    with v < 0, recorded by the rollout), that decides it -- an inference should never
    override an observation of the same quantity. The score-residual test is the fallback for
    rows measured before that column existed.

    Mutates the rows in place and returns the fitted line plus its inlier residual spread,
    so the caller can print the evidence rather than assert the conclusion.
    """
    for r in rows:
        r["is_reverse"] = False
        r["score_residual"] = float("nan")

    def measured(r):
        v = r.get(frac_key, "")
        if v in ("", None):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    completed = [r for r in rows if r.get(valid_key) is True]
    direct = [r for r in completed if measured(r) is not None]
    for r in direct:
        r["is_reverse"] = bool(measured(r) > REVERSE_FRACTION_TOL)

    inferred = [r for r in completed if measured(r) is None]
    n_direct_rev = sum(1 for r in direct if r["is_reverse"])
    if not inferred:
        return {"slope": float("nan"), "intercept": float("nan"), "resid_std": float("nan"),
                "n_inlier": len(direct) - n_direct_rev, "n_reverse": n_direct_rev,
                "n_direct": len(direct)}
    if len(completed) < 4:
        return {"slope": float("nan"), "intercept": float("nan"), "resid_std": float("nan"),
                "n_inlier": 0, "n_reverse": n_direct_rev, "n_direct": len(direct)}

    # Theil-Sen: the median of all pairwise slopes. An ordinary least-squares fit fails here
    # whenever the reverse laps are the only points at one end of the time range -- they
    # become high-leverage anchors and rotate the line onto themselves (measured on the E1b
    # set: slope -1099 instead of -184, and one reverse lap then looked like an inlier).
    # Theil-Sen tolerates up to 29% contamination regardless of where the outliers sit.
    T = np.array([float(r[time_key]) for r in completed])
    S = np.array([float(r[score_key]) for r in completed])
    i, j = np.triu_indices(len(T), k=1)
    dT = T[j] - T[i]
    ok = np.abs(dT) > 1e-9
    slope = float(np.median((S[j][ok] - S[i][ok]) / dT[ok])) if ok.any() else 0.0
    intercept = float(np.median(S - slope * T))
    resid = S - (slope * T + intercept)
    for r, e in zip(completed, resid):
        r["score_residual"] = float(e)
        if measured(r) is None:
            r["is_reverse"] = bool(e <= REVERSE_RESIDUAL_TOL)
    keep = resid > REVERSE_RESIDUAL_TOL
    n_rev = sum(1 for r in completed if r["is_reverse"])
    return {"slope": slope, "intercept": intercept,
            "resid_std": float(resid[keep].std()) if keep.any() else float("nan"),
            "n_inlier": int(keep.sum()), "n_reverse": n_rev, "n_direct": len(direct)}
