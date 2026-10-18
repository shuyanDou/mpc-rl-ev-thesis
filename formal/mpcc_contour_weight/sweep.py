"""The contouring-weight sweep of PROTOCOL.md: one lap per (mu, q_c) from the un-jittered start.

    python -m formal.mpcc_contour_weight.sweep --stage reconcile               # q_c = 10 vs the platform
    python -m formal.mpcc_contour_weight.sweep --stage run --mu 0.1 --shard 1/7
    python -m formal.mpcc_contour_weight.sweep --stage aggregate --root DIR    # table, summary, figure

Each stage writes one run directory with its own manifest under <OUTPUT>/mpcc_contour_weight/;
``aggregate`` reads them back (``--root`` to read a pulled copy).
"""

from __future__ import annotations

import argparse
import csv
import json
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

EXPERIMENT = "mpcc_contour_weight"
# Shuyan: [1, 30], step 0.2 (146 values, the platform's 10 included)
QC_GRID = tuple(round(1.0 + 0.2 * k, 4) for k in range(146))
assert QC_GRID[0] == 1.0 and QC_GRID[-1] == 30.0 and 10.0 in QC_GRID
# Shuyan 2026-10-18: mu = 0 (no progress term) and mu = 0.10 (the platform default)
MUS = (0.0, 0.10)
SEED = P.LINK_START                                              # 0: s = -2 m, n = alpha = 0, at rest
RULE = B.PRIMARY_RULE                                            # track_012


def shard_name(mu: float, shard: str) -> str:
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    return f"sweep_mu{Q.tag(mu)}_shard{i:02d}of{n:02d}"


def config(**extra) -> dict:
    return dict(platform=Q.PLATFORM, n_slack_l1=Q.N_SLACK_L1, n_bound=Q.N_BOUND,
                solver_profile=Q.SOLVER_PROFILE, sqp_max_iter=Q.SQP_MAX_ITER,
                q_l=1.0, q_e_l=2.0, qc_default=Q.QC_DEFAULT, terminal_ratio=Q.TERMINAL_RATIO,
                seed=SEED, rule=RULE, fallback=f"{Q.PLATFORM} mu-only controller at mu 0.10",
                **extra)


def run_jobs(out: Path, jobs: list[dict], work, cfg: dict) -> None:
    """Drive ``jobs`` in order, one JSON line each; refuse an existing output directory."""
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    record = manifest.start(out, EXPERIMENT, dict(n_jobs=len(jobs), **cfg))
    status, done, t0 = "failed", 0, time.monotonic()
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for job in jobs:
                t = time.monotonic()
                rec = dict(job=job, **work(job))
                rec["wall_s"] = time.monotonic() - t
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
                print(f"[{out.name}] {done}/{len(jobs)} {job} track={rec.get('track_012')} "
                      f"lap={rec.get('lap_time_interp_s')} max|n|={rec.get('max_abs_n'):.4f}",
                      flush=True)
        status = "finished"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done,
                        seconds_per_job=(time.monotonic() - t0) / max(done, 1))


# ----------------------------------------------------------------------------- stages

def stage_reconcile() -> None:
    """For every mu: the q_c controller at q_c = 10 against the platform's mu-only controller at
    that mu (same start). Stores both state trajectories, so ``aggregate`` checks bitwise."""
    fallback = Q.make_fallback()
    platform = Q.platform_controller()
    current: dict[float, object] = {}

    def qc_controller(mu):
        if mu not in current:
            current.clear()                                      # one q_c solver alive at a time
            current[mu] = Q.make_controller(mu)
        return current[mu]

    def work(job):
        if job["kind"] == "qc":
            rec, rows = Q.drive(qc_controller(job["mu"]), fallback, Q.QC_DEFAULT, save_rows=True)
        else:
            result, rows = exp12.rollout(platform, mu=job["mu"], fallback=fallback,
                                         env=P.make_start_env(SEED), seed=SEED, diagnostics=False)
            rec = B.lap_record(result, rows, SEED)
        rec["states"] = [[r[f"next_x{i}"] for i in range(6)] for r in rows]
        return rec

    jobs = [dict(kind=k, mu=mu) for mu in MUS for k in ("platform", "qc")]
    run_jobs(run_dir(EXPERIMENT, "reconcile"), jobs, work, config(stage="reconcile", mus=list(MUS)))


def stage_run(mu: float, shard: str) -> None:
    i, n = (int(x) for x in shard.split("/"))
    controller = Q.make_controller(mu)
    fallback = Q.make_fallback()
    jobs = [dict(mu=mu, q_c=q, seed=SEED) for k, q in enumerate(QC_GRID) if k % n == i]
    run_jobs(run_dir(EXPERIMENT, shard_name(mu, shard)), jobs,
             lambda job: Q.drive(controller, fallback, job["q_c"]),
             config(stage="run", mu=mu, mu_compiled=Q.mu_compiled(mu), shard=shard,
                    qc_grid=list(QC_GRID), controller_model=controller.planner.model_name))


# --------------------------------------------------------------------------- aggregate

COLUMNS = ["mu", "q_c", "track_012", "pass_012", "completion", "timeout", "exit_012", "exit_s",
           "lap_time_interp_s", "max_abs_n", "max_abs_n_step_end_lap", "mean_abs_n_lap",
           "p90_abs_n_lap", "mean_v_lap", "max_v", "max_abs_a_lat_lap", "a_lat_steps_over",
           "mean_plan_max_lag", "max_plan_max_lag", "mean_plan_progress_2s",
           "mean_plan_theta_progress_2s", "v_theta_saturation_mean", "solver_failures",
           "fallback_count", "steps", "s_end", "wall_s"]


def load(root: Path) -> list[dict]:
    recs = []
    for mu in MUS:
        dirs = sorted(p for p in root.glob(f"sweep_mu{Q.tag(mu)}_shard*of*") if p.is_dir())
        if not dirs:
            raise SystemExit(f"no shards for mu {mu} under {root}")
        for d in dirs:
            m = json.loads((d / "manifest.json").read_text())
            if m.get("status") != "finished":
                raise SystemExit(f"{d} has status {m.get('status')!r}")
            recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    got = sorted((r["job"]["mu"], r["job"]["q_c"]) for r in recs)
    want = sorted((mu, q) for mu in MUS for q in QC_GRID)
    if got != want:
        raise SystemExit(f"{len(set(want) - set(got))} jobs missing, {len(got) - len(set(got))} duplicated")
    for r in recs:
        r["mu"] = r["job"]["mu"]
    return recs


def reconcile_report(root: Path) -> dict | None:
    d = root / "reconcile"
    if not (d / "laps.jsonl").exists():
        return None
    recs = [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    out = {}
    for mu in MUS:
        a = next(r for r in recs if r["job"] == dict(kind="platform", mu=mu))
        b = next(r for r in recs if r["job"] == dict(kind="qc", mu=mu))
        same = a["states"] == b["states"]
        out[f"{mu:g}"] = dict(bitwise=same, lap_platform=a["lap_time_interp_s"],
                              lap_qc=b["lap_time_interp_s"])
    return out


def summarise_mu(laps: list[dict]) -> dict:
    laps = sorted(laps, key=lambda r: r["q_c"])
    ok = [r for r in laps if r[RULE]]
    best = min(ok, key=lambda r: (r["lap_time_interp_s"], r["q_c"])) if ok else None
    ref = next(r for r in laps if abs(r["q_c"] - Q.QC_DEFAULT) < 1e-9)
    lo = hi = None                                   # admissible run of q_c around q_c = 10
    if ref[RULE]:
        qs = [r["q_c"] for r in laps]
        j = k = qs.index(ref["q_c"])
        while j > 0 and laps[j - 1][RULE]:
            j -= 1
        while k < len(laps) - 1 and laps[k + 1][RULE]:
            k += 1
        lo, hi = laps[j]["q_c"], laps[k]["q_c"]
    fails = [r for r in laps if not r[RULE]]

    def kind(r):
        return ("timeout" if r["timeout"] else "exit" if r["exit_012"]
                else "reverse" if r.get("reverse") else "other")
    return dict(
        n=len(laps), admissible=len(ok),
        failing={f"{r['q_c']:g}": kind(r) for r in fails},
        best_q_c=None if best is None else best["q_c"],
        best_lap=None if best is None else best["lap_time_interp_s"],
        lap_at_qc10=ref["lap_time_interp_s"], track_at_qc10=ref[RULE],
        gain_best_vs_qc10_ms=(None if best is None or not ref[RULE]
                             else 1000.0 * (ref["lap_time_interp_s"] - best["lap_time_interp_s"])),
        admissible_run_around_qc10=None if lo is None else [lo, hi],
        lap_range_admissible=([min(r["lap_time_interp_s"] for r in ok),
                               max(r["lap_time_interp_s"] for r in ok)] if ok else None),
        max_abs_n_range=[min(r["max_abs_n"] for r in laps), max(r["max_abs_n"] for r in laps)],
        solver_fail_laps=int(sum(r["solver_fail"] for r in laps)),
        failed_solves=int(sum(r["solver_failures"] for r in laps)),
        wall_s_mean=float(np.mean([r["wall_s"] for r in laps])),
    )


def stage_aggregate(root: Path, out: Path) -> None:
    recs = load(root)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "table.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(recs, key=lambda r: (r["mu"], r["q_c"])):
            w.writerow({k: r.get(k) for k in COLUMNS})
    summary = dict(reconcile=reconcile_report(root),
                   per_mu={f"{mu:g}": summarise_mu([r for r in recs if r["mu"] == mu]) for mu in MUS})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("reconcile:", summary["reconcile"])
    for mu, s in summary["per_mu"].items():
        print(f"mu {mu}: {s['admissible']}/{s['n']} inside, q_c=10 {s['lap_at_qc10']}, best q_c "
              f"{s['best_q_c']} {s['best_lap']}, run around 10 {s['admissible_run_around_qc10']}, "
              f"failing {s['failing']}")
    from formal.mpcc_contour_weight.plot import plot_sweep
    plot_sweep(recs, out / "fig_qc_sweep.png")
    print(f"written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["reconcile", "run", "aggregate"])
    ap.add_argument("--mu", type=float)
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
        if a.mu not in MUS:
            raise SystemExit(f"--mu must be one of {MUS}")
        stage_run(a.mu, a.shard)


if __name__ == "__main__":
    main()
