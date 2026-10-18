"""The constant (mu, q_c) map of PROTOCOL.md.

    python -m formal.mpcc_mu_qc_map.map --stage run --set seed0 --shard 3/16   # step 1
    python -m formal.mpcc_mu_qc_map.map --stage run --set val --shard 3/16     # step 2
    python -m formal.mpcc_mu_qc_map.map --stage aggregate --root DIR          # tables, analysis, figure

Each shard is one formal run with its own manifest under <OUTPUT>/mpcc_mu_qc_map/.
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

import common as exp12                                            # scripts/exp12
from prefill_boundary import make_perturbed_env                   # scripts/exp12

EXPERIMENT = "mpcc_mu_qc_map"
MUS = tuple(round(0.10 + 0.01 * k, 4) for k in range(26))        # 0.10 ... 0.35
QCS = tuple(round(10.0 ** (k / 10.0), 4) for k in range(15)) + (30.0,)
assert MUS[-1] == 0.35 and len(QCS) == 16 and QCS[0] == 1.0 and QCS[10] == 10.0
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
    """One lap at the controller's mu and a constant q_c (qc.drive with this protocol's starts)."""
    env = make_env(seed)
    result, rows = exp12.rollout(controller, mu=q_c, fallback=fallback, env=env, seed=seed,
                                 diagnostics=True)
    rec = B.lap_record(result, rows, seed)
    for k in [k for k in rec if k.startswith("mu")]:       # B.lap_record's "mu" is q_c here
        rec.pop(k)
    rec.update(q_c=float(q_c), n0=float(rows[0]["x1"]), alpha0=float(rows[0]["x2"]),
               **Q.lap_extras(rows), **Q.plan_extras(rows))
    return rec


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
    fallback = Q.make_fallback()
    current: dict[float, object] = {}

    def controller(mu):
        if mu not in current:
            current.clear()                                      # one compiled mu alive at a time
            current[mu] = Q.make_controller(mu)
        return current[mu]

    cfg = dict(set=which, shard=shard, n_jobs_total=len(jobs(which)), n_jobs_shard=len(mine),
               mus=list(MUS), qcs=list(QCS), seeds=list(SETS[which]), n_only_jitter=N_ONLY_JITTER,
               platform=Q.PLATFORM, n_slack_l1=Q.N_SLACK_L1, n_bound=Q.N_BOUND,
               solver_profile=Q.SOLVER_PROFILE, sqp_max_iter=Q.SQP_MAX_ITER, q_l=1.0, q_e_l=2.0,
               terminal_ratio=Q.TERMINAL_RATIO, rule=RULE,
               fallback=f"{Q.PLATFORM} mu-only controller at mu 0.10")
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


# earlier laps of the same controller problem from the same start (bitwise lap times)
EARLIER_SEED0 = {(0.10, 10.0): 7.311657446279805,   # mpcc_contour_weight, mu 0.1, q_c 10
                 (0.20, 10.0): 6.577101431621092,   # mpcc_lag_weight, mu 0.2, q_l 1
                 (0.35, 10.0): 5.216893496702793,   # mpcc_lag_weight, mu 0.35, q_l 1
                 (0.10, 1.0): 6.302101067205542}    # mpcc_contour_weight, mu 0.1, q_c 1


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
                val_exit_s=sorted(round(r["exit_s"], 2) for r in vs if r["exit_s"] is not None)))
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
    # normalised coordinates: u = (mu - 0.10) / 0.25, w = ln q_c / ln 30
    u = np.array([(r["mu"] - 0.10) / 0.25 for r in safe])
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
    bq = [(math.log(float(k)) / math.log(30.0), (v["contiguous_ceiling"] - 0.10) / 0.25)
          for k, v in ceiling.items() if v["contiguous_ceiling"] is not None and v["contiguous_ceiling"] < 0.35]
    boundary = None
    if len(bq) >= 3:
        bw, bu = np.array(bq).T
        slope = np.polyfit(bw, bu, 1)[0]                     # du / dw along the boundary
        d = np.array([slope, 1.0]) / math.hypot(slope, 1.0)  # (du, dw)
        iso = np.array([-v1[1], v1[0]])                      # iso-lap direction of the fit
        angle = math.degrees(math.acos(min(1.0, abs(float(d @ iso)))))
        boundary = dict(columns=len(bq), slope_du_dw=float(slope),
                        dmu_per_dlnqc=float(slope * 0.25 / math.log(30.0)),
                        angle_to_iso_lap_deg_normalised=angle)
    out.update(
        quadratic_fit=dict(coef=[float(c) for c in coef], r2=r2,
                           resid_rms_ms=1000 * float(np.sqrt((resid ** 2).mean())),
                           resid_max_ms=1000 * float(np.abs(resid).max()),
                           pairs_off_fit_by_50ms=int((np.abs(resid) > 0.05).sum())),
        active_subspace=dict(eigenvalues=[float(lam[1]), float(lam[0])],
                             ratio_second_to_first=float(lam[0] / lam[1]),
                             v1_normalised=[float(v1[0]), float(v1[1])],
                             # the lap depends mainly on z = mu + c ln q_c; iso-lap lines have
                             # d mu / d ln q_c = -c (physical units, independent of the scaling)
                             combination_c=float((v1[1] / math.log(30.0)) / (v1[0] / 0.25))
                             if abs(v1[0]) > 1e-12 else None,
                             iso_lap_dmu_per_dlnqc=float(-(v1[1] / math.log(30.0)) / (v1[0] / 0.25))
                             if abs(v1[0]) > 1e-12 else None,
                             r2_one_combination_cubic=r2_1d),
        safe_boundary=boundary)
    return out


COLUMNS = ["mu", "q_c", "seed0_track", "seed0_lap", "seed0_max_abs_n", "val_track", "val_pass012",
           "val_lap_mean", "val_lap_min", "val_lap_max", "val_lap_std", "val_max_abs_n",
           "val_mean_abs_n", "val_exit_laps", "val_timeouts", "val_failed_solves", "val_alat_over_steps"]


def stage_aggregate(root: Path, out: Path) -> None:
    seed0 = load(root, "seed0")
    have_val = any(root.glob("val_shard*of*"))
    val = load(root, "val") if have_val else []
    out.mkdir(parents=True, exist_ok=True)
    s0 = {(r["job"]["mu"], r["job"]["q_c"]): r["lap_time_interp_s"] for r in seed0}
    reconcile = {f"{k}": dict(earlier=v, now=s0[k], equal=s0[k] == v) for k, v in EARLIER_SEED0.items()}
    print("reconcile with earlier seed-0 laps:", reconcile)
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
    from formal.mpcc_mu_qc_map.plot import plot_map
    plot_map(seed0, rows, ana, out / "fig_mu_qc_map.png")
    print(f"written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "aggregate"])
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--root", type=Path, default=OUTPUT_ROOT / EXPERIMENT)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.stage == "aggregate":
        stage_aggregate(a.root, a.out or a.root / "summary")
        return
    B.configure_evaluation()
    stage_run(a.set, a.shard)


if __name__ == "__main__":
    main()
