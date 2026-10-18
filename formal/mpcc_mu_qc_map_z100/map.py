"""The constant (mu, q_c) map on the platform with every soft constraint's linear slack weight at
100 (PROTOCOL.md). A copy of formal/mpcc_mu_qc_map/map.py with the controller of ``ctrl.py``, the
mu grid extended to 2.0, a reconcile stage, a_lat at the control instants, and the analysis in
(ln mu, ln q_c).

    python -m formal.mpcc_mu_qc_map_z100.map --stage reconcile                     # old weights = section 9
    python -m formal.mpcc_mu_qc_map_z100.map --stage run --set seed0 --shard 3/16
    python -m formal.mpcc_mu_qc_map_z100.map --stage run --set val --shard 3/16
    python -m formal.mpcc_mu_qc_map_z100.map --stage aggregate --root DIR

Each stage writes run directories with their own manifests under <OUTPUT>/mpcc_mu_qc_map_z100/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from formal.common import manifest
from formal.common import mpcc as P
from formal.common.paths import OUTPUT_ROOT, run_dir
from formal.mpcc_track_bound import bound as B
from formal.mpcc_contour_weight import qc as Q
from formal.mpcc_mu_qc_map_z100 import ctrl as C

import common as exp12                                            # scripts/exp12
from prefill_boundary import make_perturbed_env                   # scripts/exp12

EXPERIMENT = "mpcc_mu_qc_map_z100"
# section 9's 26 values (0.10 ... 0.35) for a cell-by-cell comparison, and 10 more up to 2.0
# (roughly even in ln mu): on this platform the laps still improve at mu 1.2 (laptop smoke)
MUS = tuple(round(0.10 + 0.01 * k, 4) for k in range(26)) + (0.40, 0.45, 0.50, 0.60, 0.70, 0.80,
                                                              1.0, 1.2, 1.5, 2.0)
LN_MU0, LN_MU_W = math.log(0.10), math.log(2.0) - math.log(0.10)  # normalisation of ln mu
QCS = tuple(round(10.0 ** (k / 10.0), 4) for k in range(15)) + (30.0,)
assert MUS[25] == 0.35 and MUS[-1] == 2.0 and len(MUS) == 36 and len(QCS) == 16 and QCS[0] == 1.0 and QCS[10] == 10.0
SEED0 = P.LINK_START                                             # 0: s = -2, n = alpha = 0
VAL_SEEDS = tuple(range(7000, 7020))
N_ONLY_JITTER = (0.0, 0.02, 0.0)                                 # (s, n, alpha) half-widths
SETS = {"seed0": (SEED0,), "val": VAL_SEEDS}
RULE = B.PRIMARY_RULE                                            # track_012


def make_env(seed: int):
    """Seed 0: the un-jittered start; any other seed: n ~ U[-0.02, 0.02], s and alpha nominal."""
    if seed == SEED0:
        return P.make_start_env(SEED0)
    return make_perturbed_env(P.NOMINAL, N_ONLY_JITTER, seed=seed)


def drive(controller, fallback, q_c: float, seed: int) -> dict:
    return C.drive(controller, fallback, q_c, seed)


def jobs(which: str) -> list[dict]:
    return [dict(mu=mu, q_c=q, seed=s) for mu in MUS for q in QCS for s in SETS[which]]


def shard_jobs(which: str, shard: str) -> list[dict]:
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    js = jobs(which)
    return js[i * len(js) // n:(i + 1) * len(js) // n]          # contiguous: few mu per shard


def stage_run(which: str, shard: str) -> None:
    i, n = (int(x) for x in shard.split("/"))
    out = run_dir(EXPERIMENT, f"{which}_shard{i:02d}of{n:02d}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    mine = shard_jobs(which, shard)
    fallback = C.make_fallback()
    current: dict[float, object] = {}

    def controller(mu):
        if mu not in current:
            current.clear()                                      # one compiled mu alive at a time
            current[mu] = C.make_controller(mu)
        return current[mu]

    cfg = dict(set=which, shard=shard, n_jobs_total=len(jobs(which)), n_jobs_shard=len(mine),
               mus=list(MUS), qcs=list(QCS), seeds=list(SETS[which]), n_only_jitter=N_ONLY_JITTER,
               platform=Q.PLATFORM, n_slack_l1=Q.N_SLACK_L1, n_bound=Q.N_BOUND,
               solver_profile=Q.SOLVER_PROFILE, sqp_max_iter=Q.SQP_MAX_ITER, q_l=1.0, q_e_l=2.0,
               terminal_ratio=Q.TERMINAL_RATIO, rule=RULE, slack_l1_all=C.SLACK_L1,
               slack_l2_all=0.001,
               fallback=f"this platform at mu {C.MU_FALLBACK}, q_c {C.QC_FALLBACK}")
    record = manifest.start(out, EXPERIMENT, cfg)
    status, done, t0 = "failed", 0, time.monotonic()
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for job in mine:
                t = time.monotonic()
                rec = dict(job=job, **drive(controller(job["mu"]), fallback, job["q_c"], job["seed"]))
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


def stage_reconcile() -> None:
    """ctrl.py with the old slack weights (slack_l1=None) must repeat section 9's seed-0 laps."""
    out = run_dir(EXPERIMENT, "reconcile")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    record = manifest.start(out, EXPERIMENT, dict(stage="reconcile", pairs=[list(k) for k in EARLIER_SEED0]))
    status, done, t0, results = "failed", 0, time.monotonic(), {}
    try:
        fallback = C.make_fallback(None)
        for (mu, q), earlier in EARLIER_SEED0.items():
            rec = C.drive(C.make_controller(mu, slack_l1=None), fallback, q, SEED0)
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

def load(root: Path, which: str) -> list[dict]:
    recs = []
    dirs = sorted(p for p in root.glob(f"{which}_shard*of*") if p.is_dir())
    if not dirs:
        raise SystemExit(f"no {which} shards under {root}")
    for d in dirs:
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") != "finished":
            raise SystemExit(f"{d} has status {m.get('status')!r}")
        recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    key = lambda j: (j["mu"], j["q_c"], j["seed"])  # noqa: E731
    if sorted(key(r["job"]) for r in recs) != sorted(key(j) for j in jobs(which)):
        raise SystemExit(f"{which}: job list incomplete or duplicated")
    return recs


# section 9 seed-0 laps of the old platform (slack weights 0.1 except |n|), bitwise lap times
EARLIER_SEED0 = {(0.22, 1.9953): 5.5421196195260505,
                 (0.32, 3.9811): 5.162989504040636,
                 (0.10, 10.0): 7.311657446279805}


def pair_table(seed0: list[dict], val: list[dict]) -> list[dict]:
    s0 = {(r["job"]["mu"], r["job"]["q_c"]): r for r in seed0}
    vals: dict[tuple, list] = {}
    for r in val:
        vals.setdefault((r["job"]["mu"], r["job"]["q_c"]), []).append(r)
    rows = []
    for mu in MUS:
        for q in QCS:
            a, vs = s0[(mu, q)], vals[(mu, q)]
            ok = [r for r in vs if r[RULE]]
            laps = [r["lap_time_interp_s"] for r in ok]
            rows.append(dict(
                mu=mu, q_c=q, ln_q_c=math.log(q),
                seed0_track=a[RULE], seed0_lap=a["lap_time_interp_s"], seed0_max_abs_n=a["max_abs_n"],
                val_track=len(ok), val_pass012=sum(r["pass_012"] for r in vs),
                val_lap_mean=float(np.mean(laps)) if laps else None,
                val_lap_min=min(laps) if laps else None, val_lap_max=max(laps) if laps else None,
                val_lap_std=float(np.std(laps)) if laps else None,
                val_max_abs_n=max(r["max_abs_n"] for r in vs),
                val_mean_abs_n=float(np.mean([r["mean_abs_n_lap"] for r in vs])),
                val_exit_laps=sum(r["exit_012"] for r in vs),
                val_timeouts=sum(r["timeout"] for r in vs),
                val_failed_solves=sum(r["solver_failures"] for r in vs),
                val_alat_over_steps=sum(r["a_lat_steps_over"] for r in vs),
                val_exit_s=sorted(round(r["exit_s"], 2) for r in vs if r["exit_s"] is not None),
                val_max_a_lat_node=max(r["max_abs_a_lat_node"] for r in vs),
                val_max_a_lat_substep=max(r["max_abs_a_lat_lap"] for r in vs),
                val_a_lat_node_over=sum(r["a_lat_node_over"] for r in vs),
                val_fallbacks=sum(r["fallback_count"] for r in vs)))
    return rows


def analysis(rows: list[dict]) -> dict:
    """Safe region, fastest pair, smoothness and the one-or-two-direction question (PROTOCOL.md)."""
    safe = [r for r in rows if r["val_track"] == len(VAL_SEEDS)]
    ranked = sorted(rows, key=lambda r: (-r["val_track"],
                                         r["val_lap_mean"] if r["val_lap_mean"] is not None else 1e9,
                                         r["mu"], r["q_c"]))
    best = ranked[0]
    out = dict(n_pairs=len(rows), n_safe=len(safe),
               fastest=dict((k, best[k]) for k in ("mu", "q_c", "val_track", "val_lap_mean",
                                                    "val_lap_min", "val_lap_max", "val_max_abs_n",
                                                    "seed0_lap", "seed0_track")),
               top10=[dict((k, r[k]) for k in ("mu", "q_c", "val_track", "val_lap_mean", "val_max_abs_n"))
                      for r in ranked[:10]])
    # contiguous safe ceiling in mu per q_c column (every mu from 0.10 up to it 20/20)
    ceiling = {}
    for q in QCS:
        col = [r for r in rows if r["q_c"] == q]
        top = None
        for r in col:
            if r["val_track"] == len(VAL_SEEDS):
                top = r["mu"]
            else:
                break
        ceiling[f"{q:g}"] = dict(contiguous_ceiling=top,
                                 safe_mus=[r["mu"] for r in col if r["val_track"] == len(VAL_SEEDS)])
    out["ceiling_per_q_c"] = ceiling
    if len(safe) < 10:
        return out
    # normalised coordinates: u = (ln mu - ln 0.10) / (ln 2.0 - ln 0.10), w = ln q_c / ln 30
    u = np.array([(math.log(r["mu"]) - LN_MU0) / LN_MU_W for r in safe])
    w = np.array([r["ln_q_c"] / math.log(30.0) for r in safe])
    y = np.array([r["val_lap_mean"] for r in safe])
    X = np.column_stack([np.ones_like(u), u, w, u * u, u * w, w * w])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - pred) ** 2).sum()) / ss
    resid = y - pred
    # gradient of the fitted quadratic at every safe pair; active subspace
    gu = coef[1] + 2 * coef[3] * u + coef[4] * w
    gw = coef[2] + coef[4] * u + 2 * coef[5] * w
    G = np.column_stack([gu, gw])
    C = G.T @ G / len(G)
    lam, vec = np.linalg.eigh(C)
    v1 = vec[:, 1] * np.sign(vec[0, 1] if vec[0, 1] != 0 else 1.0)
    # one combination: lap as a cubic of z = v1 . (u, w)
    z = v1[0] * u + v1[1] * w
    c1 = np.polyfit(z, y, 3)
    r2_1d = 1.0 - float(((y - np.polyval(c1, z)) ** 2).sum()) / ss
    # direction of the contiguous safe boundary, in the same coordinates (columns with a ceiling < 0.35)
    bq = [(math.log(float(k)) / math.log(30.0), (math.log(v["contiguous_ceiling"]) - LN_MU0) / LN_MU_W)
          for k, v in ceiling.items() if v["contiguous_ceiling"] is not None and v["contiguous_ceiling"] < MUS[-1]]
    boundary = None
    if len(bq) >= 3:
        bw, bu = np.array(bq).T
        slope = np.polyfit(bw, bu, 1)[0]                     # du / dw along the boundary
        d = np.array([slope, 1.0]) / math.hypot(slope, 1.0)  # (du, dw)
        iso = np.array([-v1[1], v1[0]])                      # iso-lap direction of the fit
        angle = math.degrees(math.acos(min(1.0, abs(float(d @ iso)))))
        boundary = dict(columns=len(bq), slope_du_dw=float(slope),
                        dlnmu_per_dlnqc=float(slope * LN_MU_W / math.log(30.0)),
                        angle_to_iso_lap_deg_normalised=angle)
    out.update(
        quadratic_fit=dict(coef=[float(c) for c in coef], r2=r2,
                           resid_rms_ms=1000 * float(np.sqrt((resid ** 2).mean())),
                           resid_max_ms=1000 * float(np.abs(resid).max()),
                           pairs_off_fit_by_50ms=int((np.abs(resid) > 0.05).sum())),
        active_subspace=dict(eigenvalues=[float(lam[1]), float(lam[0])],
                             ratio_second_to_first=float(lam[0] / lam[1]),
                             v1_normalised=[float(v1[0]), float(v1[1])],
                             # the lap depends mainly on z = ln mu + c ln q_c; iso-lap lines have
                             # d ln mu / d ln q_c = -c (independent of the scaling)
                             combination_c=float((v1[1] / math.log(30.0)) / (v1[0] / LN_MU_W))
                             if abs(v1[0]) > 1e-12 else None,
                             iso_lap_dlnmu_per_dlnqc=float(-(v1[1] / math.log(30.0)) / (v1[0] / LN_MU_W))
                             if abs(v1[0]) > 1e-12 else None,
                             r2_one_combination_cubic=r2_1d),
        safe_boundary=boundary)
    return out


COLUMNS = ["mu", "q_c", "seed0_track", "seed0_lap", "seed0_max_abs_n", "val_track", "val_pass012",
           "val_lap_mean", "val_lap_min", "val_lap_max", "val_lap_std", "val_max_abs_n",
           "val_mean_abs_n", "val_exit_laps", "val_timeouts", "val_failed_solves", "val_alat_over_steps",
           "val_max_a_lat_node", "val_max_a_lat_substep", "val_a_lat_node_over", "val_fallbacks"]


def stage_aggregate(root: Path, out: Path) -> None:
    seed0 = load(root, "seed0")
    have_val = any(root.glob("val_shard*of*"))
    val = load(root, "val") if have_val else []
    out.mkdir(parents=True, exist_ok=True)
    rf = root / "reconcile" / "reconcile.json"
    reconcile = json.loads(rf.read_text()) if rf.exists() else None
    print("reconcile (old weights vs section 9):", reconcile)
    if val:
        n_draws = sorted({round(r["n0"], 6) for r in val})
        assert all(r["alpha0"] == 0.0 for r in val), "validation starts must have alpha = 0"
        rows = pair_table(seed0, val)
        ana = analysis(rows)
    else:
        n_draws, rows, ana = [], [], {}
    if rows:
        with (out / "pairs.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in COLUMNS})
    seed0_summary = dict(
        inside=sum(r[RULE] for r in seed0), n=len(seed0),
        fastest_inside=min(((r["lap_time_interp_s"], r["job"]["mu"], r["job"]["q_c"])
                            for r in seed0 if r[RULE]), default=None))
    (out / "summary.json").write_text(json.dumps(dict(
        reconcile=reconcile, seed0=seed0_summary, val_start_n=n_draws, analysis=ana), indent=2) + "\n")
    print("seed0:", seed0_summary)
    if ana:
        print(json.dumps({k: ana[k] for k in ana if k not in ("ceiling_per_q_c", "top10")}, indent=1))
    from formal.mpcc_mu_qc_map_z100.plot import plot_map
    plot_map(seed0, rows, ana, out / "fig_mu_qc_map.png")
    print(f"written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["reconcile", "run", "aggregate"])
    ap.add_argument("--set", choices=list(SETS))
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
        stage_run(a.set, a.shard)


if __name__ == "__main__":
    main()
