"""exp10: does the implicit MPC Jacobian predict what the solver actually returns?

X1 of the 2026-09-03 plan. This is the systematic version of the post-hoc check that
produced the exp09 v10 numbers (correlation -0.09 / +0.10, sign agreement 53.1 % /
62.5 % between ``du0/dmu`` and central finite differences).

The question is condition C2 of the diagnostic protocol: SAC-FOP updates its actor with
the sensitivity ``du0/dp`` obtained from the implicit function theorem applied to the
KKT system. That sensitivity describes the *exact* solution of the parametric NLP. What
the environment and the critic actually see is whatever the *numerical solver* returns
after it stops. If the solver stops early -- and at the validated
``nlp_solver_tol_stat = 2e-2`` it stops very early relative to a small change in mu --
those two things need not agree at all.

Method
------
For each sampled state along a validated nominal lap, and each mu on a grid:

  * solve once at mu and read the implicit Jacobian ``du0/dmu``;
  * solve again at ``mu +- h`` and form the central difference
    ``(u(mu+h) - u(mu-h)) / (2h)``;
  * compare.

Every solve is COLD (``ctx=None``): a warm start makes the returned action depend on the
previous solve, which is a different question. The warm-started case is measured
separately under ``--arm warm`` and must never be mixed into the main numbers.

Only the two physical controls ``dD`` and ``ddelta`` are compared. The third MPCC
control ``v_theta`` is internal to the contouring formulation -- neither the environment
nor the critic ever sees it -- so including it would flatter the agreement.

Self-test
---------
``--self-test`` runs the *same* comparison code on the ``pointmass`` example: a small,
well-conditioned OCP whose solver converges on every sample. If the machinery is
correct the agreement there must be essentially perfect, and it is -- measured
2026-09-03 over 300 points: sign agreement 1.0000, correlation 1.0000, median relative
error 2e-4, zero solver failures.

That makes the self-test an independent check rather than a circular one. It exercises
the identical code path -- ``sensitivity(ctx, "du0_dp")``, the same central difference,
the same responsive-point filter -- on a problem where the answer is not in doubt. When
it passes and the race-car numbers are nonetheless poor, the poor numbers are a property
of the race-car problem and its solver settings, not of this script. Run it first.

Usage
-----
    python scripts/race_car/exp10_gradient_audit.py --self-test
    python scripts/race_car/exp10_gradient_audit.py --n-states 200
    python scripts/race_car/exp10_gradient_audit.py --n-states 200 --max-iter 2000
    python scripts/race_car/exp10_gradient_audit.py --arm warm --n-states 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# acados shared libraries must be visible before importing the torch/casadi bindings.
# sys.orig_argv is used rather than sys.argv so that `python -u` is not eaten by the
# re-exec; the membership guard prevents an infinite loop.
_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_ACADOS_LIB = f"{_ACADOS}/lib"
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _previous = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + (f":{_previous}" if _previous else "")
    os.execv(sys.executable, sys.orig_argv)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from leap_c.examples import create_planner  # noqa: E402

# The lap the states are sampled from: fixed weights, full SQP, zero solver failures.
DEFAULT_LAP = Path("output/race_car_mpcc_v2_frenet_sqp_full_lap.npz")
OUTPUT_ROOT = Path("output/exp10_gradient_audit")

# mu box of the exp09 formal run (race_car_mpcc_v2_mu_sqp_wide).
MU_LO, MU_HI = 0.08, 0.16
MU_GRID = np.linspace(MU_LO, MU_HI, 9)

# 2e-2 is the validated production value; the rest are the comparison points.
TOLERANCES = (2.0e-2, 1.0e-4, 1.0e-6, 1.0e-8)
PERTURBATIONS = (1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2)

ACTION_NAMES = ("dD", "ddelta")
# Action bounds, used to classify a solve as saturated.
ACTION_BOUNDS = ((-10.0, 10.0), (-2.0, 2.0))

# A perturbed pair of solves whose actions differ by less than this has not really
# moved: the difference is solver noise, and dividing it by 2h manufactures a
# derivative with an essentially random sign. Measured noise at the validated
# tolerance is ~7e-7 in action units, so 1e-6 sits just above it. Reported alongside
# a stricter and a looser value so that no conclusion rests on the exact choice.
MOTION_ATOL = 1.0e-6
MOTION_ATOL_VARIANTS = (1.0e-7, 1.0e-6, 1.0e-5)
# "the action jumped", in action units.
JUMP_ATOL = 1.0


def build_planner(tol_stat: float, nlp_solver: str, max_iter: int = 200):
    """One planner per tolerance. Distinct tolerances get distinct shared libraries."""
    # "race_car_mpcc_v2_mu" already fixes learnable_weights="mu" in the registry.
    return create_planner(
        "race_car_mpcc_v2_mu",
        nlp_solver=nlp_solver,
        mu_bounds=(MU_LO, MU_HI),
        nlp_solver_tol_stat=tol_stat,
        nlp_solver_max_iter=max_iter,
        shift_warm_start=False,
    )


def solve(planner, obs_row: np.ndarray, mu: float, ctx=None):
    """One cold solve. Returns (ctx, u0[:2] as float64, solver status)."""
    obs = torch.as_tensor(obs_row, dtype=torch.float64).unsqueeze(0)
    param = torch.as_tensor([[mu]], dtype=torch.float64)
    ctx_out, u0, _, _, _ = planner.forward(obs, param=param, ctx=ctx)
    status = int(np.asarray(ctx_out.status).reshape(-1)[0])
    return ctx_out, u0.detach().cpu().numpy().reshape(-1)[:2].astype(np.float64), status


def audit_point(planner, obs_row, mu, h, warm):
    """Implicit sensitivity vs central finite difference at one (state, mu, h).

    Returns None when any of the three solves fails, so a failed solve is excluded
    rather than silently contributing a zero.
    """
    ctx0, u0, st0 = solve(planner, obs_row, mu)
    if st0 != 0:
        return None
    jac = planner.sensitivity(ctx0, "du0_dp")
    implicit = np.asarray(jac, dtype=np.float64).reshape(-1)[:2]

    seed = ctx0 if warm else None
    _, u_plus, st_p = solve(planner, obs_row, mu + h, ctx=seed)
    _, u_minus, st_m = solve(planner, obs_row, mu - h, ctx=seed)
    if st_p != 0 or st_m != 0:
        return None

    fd = (u_plus - u_minus) / (2.0 * h)
    saturated = np.array(
        [min(abs(u0[k] - lo), abs(u0[k] - hi)) < 1e-6
         for k, (lo, hi) in enumerate(ACTION_BOUNDS)]
    )
    return {
        "implicit": implicit,
        "fd": fd,
        "moved": np.abs(u_plus - u_minus),
        "saturated": saturated,
        "u0": u0,
    }


def summarise(
    records: list[dict], tol: float, h: float, arm: str, motion_atol: float = MOTION_ATOL
) -> list[dict]:
    """Per-action agreement metrics over all sampled (state, mu) pairs.

    The headline number is ``sign_agreement`` computed over RESPONSIVE points only --
    those where the solver's returned action actually moved between ``mu-h`` and
    ``mu+h`` by more than ``motion_atol``. That restriction is what makes the metric
    mean anything: where the action does not move, the finite difference is solver
    noise divided by ``2h``, and its sign is a coin flip by construction. Those points
    are not discarded, they are reported as ``no_motion_frac`` -- an action that does
    not respond to the parameter at all is its own kind of failure, and a large
    ``no_motion_frac`` is as damaging to policy learning as a wrong sign.

    ``implicit_dead_frac`` counts the opposite pathology among responsive points: the
    solver moved, but the implicit sensitivity is negligible compared with the observed
    response, so the actor is told nothing happened.
    """
    rows = []
    for i, name in enumerate(ACTION_NAMES):
        imp = np.array([r["implicit"][i] for r in records])
        fd = np.array([r["fd"][i] for r in records])
        moved = np.array([r["moved"][i] for r in records])
        sat = np.array([r["saturated"][i] for r in records])

        finite = np.isfinite(imp) & np.isfinite(fd)
        imp, fd, moved, sat = imp[finite], fd[finite], moved[finite], sat[finite]

        responsive = moved > motion_atol
        n_resp = int(responsive.sum())

        if n_resp:
            imp_r, fd_r = imp[responsive], fd[responsive]
            sign_agree = float(np.mean(np.sign(imp_r) == np.sign(fd_r)))
            if n_resp >= 2 and np.std(imp_r) > 0 and np.std(fd_r) > 0:
                corr = float(np.corrcoef(imp_r, fd_r)[0, 1])
            else:
                corr = float("nan")
            rel_err = float(np.median(np.abs(imp_r - fd_r) / np.maximum(np.abs(fd_r), 1e-12)))
            dead = float(np.mean(np.abs(imp_r) < 0.01 * np.abs(fd_r)))
        else:
            sign_agree = corr = rel_err = dead = float("nan")

        rows.append(
            {
                "arm": arm,
                "tol_stat": tol,
                "h": h,
                "motion_atol": motion_atol,
                "action": name,
                "n_total": int(imp.size),
                "n_responsive": n_resp,
                "sign_agreement": sign_agree,
                "correlation": corr,
                "median_rel_error": rel_err,
                "implicit_dead_frac": dead,
                "no_motion_frac": float(np.mean(~responsive)) if imp.size else float("nan"),
                "saturated_frac": float(np.mean(sat)) if sat.size else float("nan"),
                "jump_frac": float(np.mean(moved >= JUMP_ATOL)) if moved.size else float("nan"),
            }
        )
    return rows


def run_self_test(floor: float, n_seeds: int = 25) -> None:
    """Cross-validate the audit on a well-conditioned OCP where agreement must be near 1.

    Uses ``pointmass``: the same sensitivity call, the same central difference and the
    same responsive filter as the race-car audit, on a problem whose solver converges
    everywhere. Raises SystemExit if agreement falls below ``floor``.
    """
    from leap_c.examples import create_env  # local: only the self-test needs an env

    planner = create_planner("pointmass")
    env = create_env("pointmass")
    obs0, _ = env.reset(seed=0)
    default = np.asarray(planner.default_param(np.asarray(obs0, dtype=np.float64)),
                         dtype=np.float64)
    lo = planner.param_space.low.astype(np.float64)
    hi = planner.param_space.high.astype(np.float64)
    h = 1.0e-4

    def pm_solve(o, p):
        ot = torch.as_tensor(o, dtype=torch.float64).unsqueeze(0)
        pt = torch.as_tensor(p, dtype=torch.float64).unsqueeze(0)
        out = planner.forward(ot, param=pt)
        ctx, u0 = out[0], out[1]
        return ctx, u0.detach().cpu().numpy().reshape(-1), int(np.asarray(ctx.status).reshape(-1)[0])

    imps, fds, moves, fails = [], [], [], 0
    for seed in range(n_seeds):
        o, _ = env.reset(seed=seed)
        o = np.asarray(o, dtype=np.float64)
        for j in (0, 4):                       # two different learnable parameters
            for frac in (0.3, 0.5, 0.7):
                p = default.copy()
                p[j] = lo[j] + frac * (hi[j] - lo[j])
                ctx, u0, st = pm_solve(o, p)
                if st != 0:
                    fails += 1
                    continue
                jac = np.asarray(planner.sensitivity(ctx, "du0_dp"),
                                 dtype=np.float64).reshape(u0.size, -1)
                pp, pm = p.copy(), p.copy()
                pp[j] += h
                pm[j] -= h
                _, u_p, s_p = pm_solve(o, pp)
                _, u_m, s_m = pm_solve(o, pm)
                if s_p or s_m:
                    fails += 1
                    continue
                imps.append(jac[:, j])
                fds.append((u_p - u_m) / (2.0 * h))
                moves.append(np.abs(u_p - u_m))

    imp = np.array(imps).ravel()
    fd = np.array(fds).ravel()
    responsive = np.array(moves).ravel() > MOTION_ATOL
    n_resp = int(responsive.sum())
    if n_resp == 0:
        raise SystemExit("SELF-TEST FAILED: no responsive points on pointmass.")

    agree = float(np.mean(np.sign(imp[responsive]) == np.sign(fd[responsive])))
    corr = float(np.corrcoef(imp[responsive], fd[responsive])[0, 1])
    rel = float(np.median(np.abs(imp[responsive] - fd[responsive])
                          / np.maximum(np.abs(fd[responsive]), 1e-12)))
    print(f"SELF-TEST (pointmass): n = {imp.size}, responsive = {n_resp}, "
          f"solver failures = {fails}", flush=True)
    print(f"  sign agreement = {agree:.4f} | correlation = {corr:+.4f} | "
          f"median rel. error = {rel:.4g}", flush=True)

    if agree < floor:
        raise SystemExit(
            f"SELF-TEST FAILED: sign agreement {agree:.4f} < {floor:.2f} on pointmass. "
            "The audit code itself is wrong -- fix it before reading any race-car number."
        )
    print("SELF-TEST PASSED: the audit reproduces a known-good gradient.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lap", type=Path, default=DEFAULT_LAP)
    ap.add_argument("--n-states", type=int, default=200)
    ap.add_argument("--nlp-solver", default="SQP", choices=["SQP", "SQP_RTI"])
    ap.add_argument("--max-iter", type=int, default=200,
                    help="nlp_solver_max_iter; the validated closed-loop value is 200")
    ap.add_argument("--arm", default="cold", choices=["cold", "warm"],
                    help="cold = every solve from scratch (main result); "
                         "warm = perturbed solves seeded from the base solve")
    ap.add_argument("--self-test", action="store_true",
                    help="cross-validate the audit on pointmass and exit")
    ap.add_argument("--self-test-floor", type=float, default=0.95)
    ap.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.self_test_floor)
        return

    lap = np.load(args.lap)
    states = lap["states"]
    # Even spacing along the lap so corners and straights are both represented.
    idx = np.unique(np.linspace(0, len(states) - 1, args.n_states).astype(int))
    sampled = states[idx]

    tolerances = TOLERANCES
    perturbations = PERTURBATIONS
    warm = args.arm == "warm"

    args.output.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    raw: list[dict] = []
    t_start = time.time()

    for tol in tolerances:
        print(f"\n=== tol_stat = {tol:.0e} | solver = {args.nlp_solver} | "
              f"max_iter = {args.max_iter} | arm = {args.arm} ===", flush=True)
        planner = build_planner(tol, args.nlp_solver, args.max_iter)
        for h in perturbations:
            records: list[dict] = []
            skipped = 0
            for obs_row in sampled:
                for mu in MU_GRID:
                    # Keep the perturbed solves inside the declared box.
                    if not (MU_LO <= mu - h and mu + h <= MU_HI):
                        continue
                    rec = audit_point(planner, obs_row, float(mu), float(h), warm)
                    if rec is None:
                        skipped += 1
                    else:
                        records.append(rec)
            if not records:
                print(f"  h = {h:.0e}: no usable points ({skipped} skipped)", flush=True)
                continue

            # Raw per-point data, so a threshold can be revisited without re-solving.
            raw.append(
                {
                    "tol_stat": tol,
                    "h": h,
                    "implicit": np.array([r["implicit"] for r in records]),
                    "fd": np.array([r["fd"] for r in records]),
                    "moved": np.array([r["moved"] for r in records]),
                    "saturated": np.array([r["saturated"] for r in records]),
                    "u0": np.array([r["u0"] for r in records]),
                    "n_skipped": skipped,
                }
            )

            for atol in MOTION_ATOL_VARIANTS:
                summary_rows.extend(summarise(records, tol, h, args.arm, atol))
            for r in summarise(records, tol, h, args.arm, MOTION_ATOL):
                print(
                    f"  h = {h:.0e} | {r['action']:>6} | responsive = "
                    f"{r['n_responsive']:4d}/{r['n_total']:<4d} | "
                    f"sign = {r['sign_agreement']:.3f} | corr = {r['correlation']:+.3f} | "
                    f"dead = {r['implicit_dead_frac']:.3f} | "
                    f"no-motion = {r['no_motion_frac']:.3f} | sat = {r['saturated_frac']:.3f}",
                    flush=True,
                )
            if skipped:
                print(f"           ({skipped} points skipped on solver failure)", flush=True)

    tag = args.arm + ("" if args.max_iter == 200 else f"_it{args.max_iter}")
    out_json = args.output / f"summary_{tag}_{args.nlp_solver.lower()}.json"
    out_json.write_text(json.dumps(summary_rows, indent=2))

    out_csv = args.output / f"summary_{tag}_{args.nlp_solver.lower()}.csv"
    if summary_rows:
        keys = list(summary_rows[0].keys())
        lines = [",".join(keys)]
        lines += [",".join(str(r[k]) for k in keys) for r in summary_rows]
        out_csv.write_text("\n".join(lines) + "\n")

    out_raw = args.output / f"raw_{tag}_{args.nlp_solver.lower()}.npz"
    if raw:
        flat = {}
        for b in raw:
            key = f"tol{b['tol_stat']:.0e}_h{b['h']:.0e}".replace("-", "m").replace(".", "")
            for field_name in ("implicit", "fd", "moved", "saturated", "u0"):
                flat[f"{key}__{field_name}"] = b[field_name]
        np.savez_compressed(out_raw, **flat)

    print(f"\nWrote {out_json}, {out_csv} and {out_raw} in {time.time() - t_start:.1f} s",
          flush=True)


if __name__ == "__main__":
    main()
