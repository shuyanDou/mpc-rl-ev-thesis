"""MPCC design scans before learning (PROTOCOL.md): part A scans the linear slack weight z of the
five soft constraints over a sub-grid of (mu, q_c); part B scans each of the five cost weights one at
a time around three base points, at z = 100.

    python -m formal.mpcc_weight_screen.screen --stage reconcile          # = section 11, bitwise
    python -m formal.mpcc_weight_screen.screen --stage run --part slack --shard 3/16
    python -m formal.mpcc_weight_screen.screen --stage run --part cost --shard 3/16
    python -m formal.mpcc_weight_screen.screen --stage aggregate --root DIR

Each stage writes run directories with their own manifests under <OUTPUT>/mpcc_weight_screen/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from formal.common import manifest
from formal.common.paths import OUTPUT_ROOT, run_dir
from formal.mpcc_track_bound import bound as B
from formal.mpcc_contour_weight import qc as Q
from formal.mpcc_mu_qc_map_z100 import map as MAPZ
from formal.mpcc_weight_screen import ctrl_w as W

EXPERIMENT = "mpcc_weight_screen"
SEED0 = MAPZ.SEED0                                    # 0: s = -2, n = alpha = 0
VAL_SEEDS = MAPZ.VAL_SEEDS                            # 7000-7019, n ~ U[-0.02, 0.02] m only
SEEDS = (SEED0,) + VAL_SEEDS
RULE = B.PRIMARY_RULE                                 # track_012

# ---------------------------------------------------------------- part A: slack weight z
Z_GRID = tuple(float(f"{10.0 ** (k / 2.0):.6g}") for k in range(-4, 9))   # 0.01 ... 10 000
Z_PLATFORM = 100.0
SLACK_MUS = (0.10, 0.20, 0.35, 0.60, 1.0, 2.0)        # all on the section-11 grid
SLACK_QCS = (1.0, 3.1623, 10.0, 30.0)                 # idem (10^0, 10^0.5, 10^1, 30)
assert len(Z_GRID) == 13 and Z_GRID[2] == 0.1 and Z_GRID[8] == Z_PLATFORM and Z_GRID[-1] == 1e4
assert all(m in MAPZ.MUS for m in SLACK_MUS) and all(q in MAPZ.QCS for q in SLACK_QCS)

# --------------------------------------------------------- part B: one weight at a time
BASES = {"initial": dict(mu=0.10, q_c=10.0),          # the learners' initial pair
         "middle": dict(mu=0.45, q_c=10.0),           # geometric middle of mu 0.10 ... 2.0
         "best": dict(mu=2.0, q_c=12.5893)}           # fastest constant pair of section 11
FACTORS = tuple(10.0 ** (k / 10.0) for k in range(-10, 11))   # 0.1 ... 10, 21 values
K_LOCAL = 3                                           # local slope over factors 10^(+-0.3)


def slack_jobs() -> list[dict]:
    return [dict(part="slack", z=z, mu=mu, q_c=q, seed=s)
            for z in Z_GRID for mu in SLACK_MUS for q in SLACK_QCS for s in SEEDS]


def cost_points() -> list[dict]:
    """(base, weight, k) with the base point once per base (weight 'base', k 0)."""
    pts = []
    for b in BASES:
        pts.append(dict(base=b, weight="base", k=0))
        for name in W.NAMES:
            pts += [dict(base=b, weight=name, k=k) for k in range(-10, 11) if k != 0]
    return pts


def point_weights(pt: dict) -> dict:
    w = W.weights(**BASES[pt["base"]])
    if pt["weight"] != "base":
        w[pt["weight"]] = w[pt["weight"]] * 10.0 ** (pt["k"] / 10.0)
    return w


def cost_jobs() -> list[dict]:
    return [dict(part="cost", z=Z_PLATFORM, seed=s, **pt) for pt in cost_points() for s in SEEDS]


JOBS = {"slack": slack_jobs, "cost": cost_jobs}


def job_weights(job: dict) -> dict:
    if job["part"] == "slack":
        return W.weights(mu=job["mu"], q_c=job["q_c"])
    return point_weights(job)


def shard_jobs(part: str, shard: str) -> list[dict]:
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    # round robin: low-z laps take 30-50 s (vs ~4 s), so contiguous shards would be unbalanced;
    # the job list is ordered by z, so each shard still builds every z once, in order
    return JOBS[part]()[i::n]


def stage_run(part: str, shard: str) -> None:
    i, n = (int(x) for x in shard.split("/"))
    out = run_dir(EXPERIMENT, f"{part}_shard{i:02d}of{n:02d}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    mine = shard_jobs(part, shard)
    current: dict[float, tuple] = {}

    def solvers(z):
        if z not in current:
            current.clear()                              # one z alive at a time
            current[z] = (W.make_controller(z), W.make_fallback(z))
        return current[z]

    cfg = dict(part=part, shard=shard, n_jobs_total=len(JOBS[part]()), n_jobs_shard=len(mine),
               z_grid=list(Z_GRID), slack_mus=list(SLACK_MUS), slack_qcs=list(SLACK_QCS),
               bases=BASES, factors=list(FACTORS), names=list(W.NAMES), nominal=W.NOMINAL,
               r_D_nominal=W.R_D_NOMINAL, r_delta_nominal=W.R_DELTA_NOMINAL, seeds=list(SEEDS),
               n_only_jitter=MAPZ.N_ONLY_JITTER, n_bound=Q.N_BOUND, solver_profile=Q.SOLVER_PROFILE,
               sqp_max_iter=Q.SQP_MAX_ITER, terminal_ratio=W.TERMINAL_RATIO, slack_l2=W.SLACK_L2,
               rule=RULE, fallback="same z, mu 0.10, q_c 10 (formal/mpcc_mu_qc_map_z100/ctrl.py)")
    record = manifest.start(out, EXPERIMENT, cfg)
    status, done, t0 = "failed", 0, time.monotonic()
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for job in mine:
                t = time.monotonic()
                c, fb = solvers(job["z"])
                rec = dict(job=job, **W.drive(c, fb, job_weights(job), job["seed"]))
                rec["wall_s"] = time.monotonic() - t
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
                print(f"[{out.name}] {done}/{len(mine)} {job} track={rec['track_012']} "
                      f"lap={rec['lap_time_interp_s']} max|n|={rec['max_abs_n']:.4f}", flush=True)
        status = "finished"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done,
                        seconds_per_job=(time.monotonic() - t0) / max(done, 1))


# section 11 seed-0 laps (all-100 platform, ctrl.py), bitwise lap times
EARLIER_SEED0 = {(0.10, 10.0): 7.4590595048660076,
                 (2.0, 12.5893): 5.296303227066515,
                 (0.35, 1.0): 5.679319465195074}


def stage_reconcile() -> None:
    """The five-weight controller at z = 100 and nominal q_l, k_D, k_delta must repeat section
    11's seed-0 laps bitwise."""
    out = run_dir(EXPERIMENT, "reconcile")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    record = manifest.start(out, EXPERIMENT, dict(stage="reconcile", pairs=[list(k) for k in EARLIER_SEED0]))
    status, done, t0, results = "failed", 0, time.monotonic(), {}
    try:
        c, fb = W.make_controller(Z_PLATFORM), W.make_fallback(Z_PLATFORM)
        for (mu, q), earlier in EARLIER_SEED0.items():
            rec = W.drive(c, fb, W.weights(mu=mu, q_c=q), SEED0)
            results[f"{mu:g}_{q:g}"] = dict(earlier=earlier, now=rec["lap_time_interp_s"],
                                            equal=rec["lap_time_interp_s"] == earlier)
            print(f"[reconcile] mu {mu} q_c {q}: {results[f'{mu:g}_{q:g}']}", flush=True)
            done += 1
        (out / "reconcile.json").write_text(json.dumps(results, indent=2) + "\n")
        status = "finished" if all(v["equal"] for v in results.values()) else "mismatch"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done, results=results,
                        seconds_per_job=(time.monotonic() - t0) / max(done, 1))


# --------------------------------------------------------------------------- aggregate

def load(root: Path, part: str) -> list[dict]:
    recs = []
    dirs = sorted(p for p in root.glob(f"{part}_shard*of*") if p.is_dir())
    if not dirs:
        raise SystemExit(f"no {part} shards under {root}")
    for d in dirs:
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") != "finished":
            raise SystemExit(f"{d} has status {m.get('status')!r}")
        recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    key = lambda j: json.dumps(j, sort_keys=True)  # noqa: E731
    if sorted(key(r["job"]) for r in recs) != sorted(key(j) for j in JOBS[part]()):
        raise SystemExit(f"{part}: job list incomplete or duplicated")
    return recs


def _group_stats(laps: list[dict]) -> dict:
    """Statistics of one cell (one weight setting) over seed 0 and the 20 validation starts."""
    val = [r for r in laps if r["seed"] != SEED0]
    s0 = [r for r in laps if r["seed"] == SEED0]
    assert len(val) == len(VAL_SEEDS) and len(s0) == 1, (len(val), len(s0))
    ok = [r for r in val if r[RULE]]
    lt = [r["lap_time_interp_s"] for r in ok]
    return dict(
        seed0_track=s0[0][RULE], seed0_lap=s0[0]["lap_time_interp_s"],
        val_track=len(ok), val_lap_mean=float(np.mean(lt)) if lt else None,
        val_lap_std=float(np.std(lt)) if lt else None,
        val_lap_min=min(lt) if lt else None, val_lap_max=max(lt) if lt else None,
        val_exit_laps=sum(r["exit_012"] for r in val), val_timeouts=sum(r["timeout"] for r in val),
        val_reverse=sum(bool(r["reverse"]) for r in val),
        val_exit_s=sorted(round(r["exit_s"], 2) for r in val if r["exit_s"] is not None),
        # constraint behaviour on the admissible laps
        ok_max_a_lat_node=max((r["max_abs_a_lat_node"] for r in ok), default=None),
        ok_max_a_lat_substep=max((r["max_abs_a_lat_lap"] for r in ok), default=None),
        ok_laps_a_lat_node_over=sum(r["a_lat_node_over"] > 0 for r in ok),
        ok_max_abs_n_node=max((r["max_abs_n_node"] for r in ok), default=None),
        ok_max_abs_n_substep=max((r["max_abs_n"] for r in ok), default=None),
        ok_max_a_long=max((r["max_abs_a_long_lap"] for r in ok), default=None),
        ok_plan_max_slack={k: max((r["plan_max_slack"][k] for r in ok), default=None) for k in W.SOFT_NAMES},
        ok_plan_median_slack={k: float(np.median([r["plan_max_slack"][k] for r in ok])) if ok else None
                              for k in W.SOFT_NAMES},
        # solver
        val_failed_solves=sum(r["solver_failures"] for r in val),
        val_fallback_laps=sum(r["fallback_count"] > 0 for r in val),
        sqp_iter_mean=float(np.mean([r["sqp_iter_mean"] for r in val if r["sqp_iter_mean"] is not None])),
        solve_ms_mean=float(np.mean([r["solve_ms_mean"] for r in val])),
        # gauge diagnostics (q_l)
        plan_max_lag_mean=float(np.mean([r["mean_plan_max_lag"] for r in ok])) if ok else None,
        plan_progress_2s_mean=float(np.mean([r["mean_plan_progress_2s"] for r in ok])) if ok else None,
        mean_v_lap=float(np.mean([r["mean_v_lap"] for r in ok])) if ok else None,
    )


def slack_table(recs: list[dict]) -> list[dict]:
    cells: dict[tuple, list] = {}
    for r in recs:
        j = r["job"]
        cells.setdefault((j["z"], j["mu"], j["q_c"]), []).append(r)
    return [dict(z=z, mu=mu, q_c=q, **_group_stats(cells[(z, mu, q)]))
            for z in Z_GRID for mu in SLACK_MUS for q in SLACK_QCS]


def slack_summary(rows: list[dict]) -> dict:
    """Per z: admissible pairs, constraint behaviour, lap change against the largest z, solver
    effort; and z* of PROTOCOL.md."""
    n_val = len(VAL_SEEDS)
    zmax = Z_GRID[-1]
    ref = {(r["mu"], r["q_c"]): r for r in rows if r["z"] == zmax}
    per_z = {}
    for z in Z_GRID:
        zr = [r for r in rows if r["z"] == z]
        safe = [r for r in zr if r["val_track"] == n_val]
        both = [r for r in safe if ref[(r["mu"], r["q_c"])]["val_track"] == n_val]
        d = [1000 * (r["val_lap_mean"] - ref[(r["mu"], r["q_c"])]["val_lap_mean"]) for r in both]
        node = [r["ok_max_a_lat_node"] for r in zr if r["ok_max_a_lat_node"] is not None]
        per_z[f"{z:g}"] = dict(
            z=z, pairs=len(zr), pairs_20of20=len(safe), inside_val_laps=sum(r["val_track"] for r in zr),
            safe_pairs=[[r["mu"], r["q_c"]] for r in safe],
            same_safe_set_as_zmax=sorted((r["mu"], r["q_c"]) for r in safe)
            == sorted(k for k, v in ref.items() if v["val_track"] == n_val),
            max_a_lat_node=max(node) if node else None,
            max_a_lat_substep=max((r["ok_max_a_lat_substep"] for r in zr if r["ok_max_a_lat_substep"] is not None), default=None),
            inside_laps_a_lat_node_over=sum(r["ok_laps_a_lat_node_over"] for r in zr),
            max_abs_n_node=max((r["ok_max_abs_n_node"] for r in zr if r["ok_max_abs_n_node"] is not None), default=None),
            max_a_long=max((r["ok_max_a_long"] for r in zr if r["ok_max_a_long"] is not None), default=None),
            median_plan_slack={k: float(np.median([r["ok_plan_median_slack"][k] for r in zr
                                                   if r["ok_plan_median_slack"][k] is not None]))
                               for k in W.SOFT_NAMES},
            lap_vs_zmax_ms=dict(pairs=len(both), max_abs=float(max(map(abs, d))) if d else None,
                                median=float(np.median(d)) if d else None),
            exit_laps=sum(r["val_exit_laps"] for r in zr),
            failed_solves_per_lap=sum(r["val_failed_solves"] for r in zr) / (len(zr) * n_val),
            sqp_iter_mean=float(np.mean([r["sqp_iter_mean"] for r in zr])),
            solve_ms_mean=float(np.mean([r["solve_ms_mean"] for r in zr])))

    def exact(v):
        return (v["max_a_lat_node"] is not None and v["max_a_lat_node"] <= A_LAT_TOL
                and v["lap_vs_zmax_ms"]["max_abs"] is not None
                and v["lap_vs_zmax_ms"]["max_abs"] <= LAP_TOL_MS)

    z_star = None
    for i, z in enumerate(Z_GRID):
        if all(exact(per_z[f"{zz:g}"]) for zz in Z_GRID[i:]):
            z_star = z
            break
    return dict(per_z=per_z, z_star=z_star, a_lat_tol=A_LAT_TOL, lap_tol_ms=LAP_TOL_MS,
                platform_z=Z_PLATFORM,
                platform_kept=(z_star is not None and z_star <= Z_PLATFORM))


A_LAT_TOL = 4.04          # 1 % above the a_lat limit, at the control instants of admissible laps
LAP_TOL_MS = 20.0         # per-pair mean validation lap within 20 ms of z = 10^4 (section 11: start std 19 ms)


def cost_table(recs: list[dict]) -> list[dict]:
    cells: dict[tuple, list] = {}
    for r in recs:
        j = r["job"]
        cells.setdefault((j["base"], j["weight"], j["k"]), []).append(r)
    rows = []
    for pt in cost_points():
        w = point_weights(pt)
        rows.append(dict(base=pt["base"], weight=pt["weight"], k=pt["k"],
                         factor=10.0 ** (pt["k"] / 10.0), **{f"w_{n}": w[n] for n in W.NAMES},
                         **_group_stats(cells[(pt["base"], pt["weight"], pt["k"])])))
    return rows


def cost_summary(rows: list[dict]) -> dict:
    """Per base and weight: the curve over the 21 factors (the base point at k = 0) and its
    lap-time statistics over the factors admissible on all 20 starts."""
    n_val = len(VAL_SEEDS)
    out = {}
    for b in BASES:
        base = next(r for r in rows if r["base"] == b and r["weight"] == "base")
        out[b] = dict(base_lap=base["val_lap_mean"], base_track=base["val_track"], weights={})
        for name in W.NAMES:
            curve = sorted([r for r in rows if r["base"] == b and r["weight"] == name] + [base],
                           key=lambda r: r["k"])
            ok = [r for r in curve if r["val_track"] == n_val]
            laps = np.array([r["val_lap_mean"] for r in ok])
            ks = np.array([r["k"] for r in ok])
            loc = [r for r in ok if abs(r["k"]) <= K_LOCAL]
            local = None
            if len(loc) == 2 * K_LOCAL + 1:
                x = np.array([r["k"] for r in loc]) / 10.0 * math.log(10.0)        # ln factor
                local = float(np.polyfit(x, [r["val_lap_mean"] for r in loc], 1)[0])
            rho = None
            if len(ok) >= 3:
                rk = np.argsort(np.argsort(ks)); rl = np.argsort(np.argsort(laps))
                rho = float(np.corrcoef(rk, rl)[0, 1])
            best = ok[int(np.argmin(laps))] if len(ok) else None
            out[b]["weights"][name] = dict(
                admissible_factors=len(ok), of=len(curve),
                inadmissible_k=[r["k"] for r in curve if r["val_track"] < n_val],
                lap_span_s=float(laps.max() - laps.min()) if len(ok) else None,
                best_gain_s=float(base["val_lap_mean"] - laps.min()) if len(ok) and base["val_track"] == n_val else None,
                best_k=best["k"] if best else None,
                worst_loss_s=float(laps.max() - base["val_lap_mean"]) if len(ok) and base["val_track"] == n_val else None,
                local_slope_s_per_ln=local, spearman_lap_vs_ln_w=rho,
                curve=[dict(k=r["k"], factor=r["factor"], value=r[f"w_{name}"], val_track=r["val_track"],
                            lap=r["val_lap_mean"], lap_std=r["val_lap_std"], seed0_lap=r["seed0_lap"],
                            seed0_track=r["seed0_track"], failed=r["val_failed_solves"],
                            plan_max_lag=r["plan_max_lag_mean"], plan_progress_2s=r["plan_progress_2s_mean"])
                       for r in curve])
    return out


def stage_aggregate(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rf = root / "reconcile" / "reconcile.json"
    summary = dict(reconcile=json.loads(rf.read_text()) if rf.exists() else None)
    import csv
    for part in ("slack", "cost"):
        if not any(root.glob(f"{part}_shard*of*")):
            continue
        recs = load(root, part)
        assert all(r["alpha0"] == 0.0 for r in recs), "starts must have alpha = 0"
        rows = slack_table(recs) if part == "slack" else cost_table(recs)
        flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows]
        with (out / f"{part}_cells.csv").open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(flat[0]))
            wr.writeheader()
            wr.writerows(flat)
        summary[part] = slack_summary(rows) if part == "slack" else cost_summary(rows)
        if part == "slack":
            summary["slack_reconcile_section11"] = reconcile_section11(recs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    from formal.mpcc_weight_screen.plot import plot_all
    plot_all(summary, out)
    print(f"written to {out}")


SECTION11 = Path(__file__).resolve().parents[2] / "gce_results/thesis-vm/formal/mpcc_mu_qc_map_z100"


def reconcile_section11(recs: list[dict]) -> dict | None:
    """The z = 100 laps of part A against section 11's laps of the same pair and start."""
    if not SECTION11.exists():
        return None
    old = {}
    for f in SECTION11.glob("*_shard*of*/laps.jsonl"):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                old[(r["job"]["mu"], r["job"]["q_c"], r["job"]["seed"])] = (
                    r["lap_time_interp_s"], r["max_abs_n"], r["track_012"])
    mine = [r for r in recs if r["job"]["z"] == Z_PLATFORM]
    same = [old.get((r["job"]["mu"], r["job"]["q_c"], r["job"]["seed"]), "missing")
            == (r["lap_time_interp_s"], r["max_abs_n"], r["track_012"]) for r in mine]
    return dict(laps=len(mine), bitwise_equal=int(sum(same)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["reconcile", "run", "aggregate"])
    ap.add_argument("--part", choices=list(JOBS))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--root", type=Path, default=OUTPUT_ROOT / EXPERIMENT)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.stage == "aggregate":
        stage_aggregate(a.root, a.out or a.root / "summary")
        return
    B.configure_evaluation()
    if a.stage == "reconcile":
        stage_reconcile()
    else:
        if a.part is None:
            raise SystemExit("--part is required for --stage run")
        stage_run(a.part, a.shard)


if __name__ == "__main__":
    main()
