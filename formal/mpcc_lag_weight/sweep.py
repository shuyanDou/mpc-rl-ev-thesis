"""The lag-weight sweep of PROTOCOL.md: one lap per (mu, q_l) from the un-jittered start.

    python -m formal.mpcc_lag_weight.sweep --stage reconcile               # q_l = 1 vs the platform
    python -m formal.mpcc_lag_weight.sweep --stage run --mu 0.241 --shard 1/3
    python -m formal.mpcc_lag_weight.sweep --stage aggregate --root DIR    # table, summary, figure

Each stage writes one run directory with its own manifest under <OUTPUT>/mpcc_lag_weight/;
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
from formal.mpcc_lag_weight import lag as L

import common as exp12                                            # scripts/exp12

EXPERIMENT = "mpcc_lag_weight"
# 0.1, 0.3, ..., 9.9 (Shuyan: [0.1, 10], step 0.2) plus the platform value 1 and the end 10,
# which the 0.2 steps from 0.1 do not hit
QL_GRID = tuple(sorted({round(0.1 + 0.2 * k, 4) for k in range(50)} | {1.0, 10.0}))
assert QL_GRID[0] == 0.1 and QL_GRID[-1] == 10.0 and len(QL_GRID) == 52
# mu is not part of Shuyan's cost; 0 is that cost as written, the others are the platform's
# reference constants (0.10 default/fallback, 0.20 regular region, 0.241 fastest constant inside
# 0.12 m on all 80 val+test starts, 0.35 the validation-selected constant)
MUS = (0.0, 0.10, 0.20, 0.241, 0.35)
SEED = P.LINK_START                                              # 0: s = -2 m, n = alpha = 0, at rest
RULE = B.PRIMARY_RULE                                            # track_012


def shard_name(mu: float, shard: str) -> str:
    i, n = (int(x) for x in shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit("--shard must be i/n with 0 <= i < n")
    return f"sweep_mu{L.tag(mu)}_shard{i:02d}of{n:02d}"


def config(**extra) -> dict:
    return dict(platform=L.PLATFORM, n_slack_l1=L.N_SLACK_L1, n_bound=L.N_BOUND,
                solver_profile=L.SOLVER_PROFILE, sqp_max_iter=L.SQP_MAX_ITER,
                q_c=10.0, q_e_c=20.0, ql_default=L.QL_DEFAULT, terminal_ratio=L.TERMINAL_RATIO,
                seed=SEED, rule=RULE, fallback=f"{L.PLATFORM} mu-only controller at mu 0.10",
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
    """For every mu: the q_l controller at q_l = 1 against the platform's mu-only controller at
    that mu (same start). Stores both state trajectories, so ``aggregate`` checks bitwise."""
    fallback = L.make_fallback()
    platform = L.platform_controller()
    current: dict[float, object] = {}

    def lag_controller(mu):
        if mu not in current:
            current.clear()                                      # one q_l solver alive at a time
            current[mu] = L.make_controller(mu)
        return current[mu]

    def work(job):
        if job["kind"] == "lag":
            rec, rows = L.drive(lag_controller(job["mu"]), fallback, L.QL_DEFAULT, save_rows=True)
        else:
            result, rows = exp12.rollout(platform, mu=job["mu"], fallback=fallback,
                                         env=P.make_start_env(SEED), seed=SEED, diagnostics=False)
            rec = B.lap_record(result, rows, SEED)
        rec["states"] = [[r[f"next_x{i}"] for i in range(6)] for r in rows]
        return rec

    jobs = [dict(kind=k, mu=mu) for mu in MUS for k in ("platform", "lag")]
    run_jobs(run_dir(EXPERIMENT, "reconcile"), jobs, work, config(stage="reconcile", mus=list(MUS)))


def stage_run(mu: float, shard: str) -> None:
    i, n = (int(x) for x in shard.split("/"))
    controller = L.make_controller(mu)
    fallback = L.make_fallback()
    jobs = [dict(mu=mu, q_l=q, seed=SEED) for k, q in enumerate(QL_GRID) if k % n == i]
    run_jobs(run_dir(EXPERIMENT, shard_name(mu, shard)), jobs,
             lambda job: L.drive(controller, fallback, job["q_l"]),
             config(stage="run", mu=mu, mu_compiled=L.mu_compiled(mu), shard=shard,
                    ql_grid=list(QL_GRID), controller_model=controller.planner.model_name))


# --------------------------------------------------------------------------- aggregate

COLUMNS = ["mu", "q_l", "track_012", "pass_012", "completion", "timeout", "exit_012", "exit_s",
           "lap_time_interp_s", "max_abs_n", "max_abs_n_step_end_lap", "mean_abs_n_lap",
           "p90_abs_n_lap", "mean_v_lap", "max_v", "max_abs_a_lat_lap", "a_lat_steps_over",
           "mean_plan_max_lag", "max_plan_max_lag", "mean_plan_progress_2s",
           "mean_plan_theta_progress_2s", "v_theta_saturation_mean", "solver_failures",
           "fallback_count", "steps", "s_end", "wall_s"]


def load(root: Path) -> list[dict]:
    recs = []
    for mu in MUS:
        dirs = sorted(p for p in root.glob(f"sweep_mu{L.tag(mu)}_shard*of*") if p.is_dir())
        if not dirs:
            raise SystemExit(f"no shards for mu {mu} under {root}")
        for d in dirs:
            m = json.loads((d / "manifest.json").read_text())
            if m.get("status") != "finished":
                raise SystemExit(f"{d} has status {m.get('status')!r}")
            recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    got = sorted((r["job"]["mu"], r["job"]["q_l"]) for r in recs)
    want = sorted((mu, q) for mu in MUS for q in QL_GRID)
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
        b = next(r for r in recs if r["job"] == dict(kind="lag", mu=mu))
        same = a["states"] == b["states"]
        out[f"{mu:g}"] = dict(bitwise=same, lap_platform=a["lap_time_interp_s"],
                              lap_lag=b["lap_time_interp_s"])
    return out


def summarise_mu(laps: list[dict]) -> dict:
    laps = sorted(laps, key=lambda r: r["q_l"])
    ok = [r for r in laps if r[RULE]]
    best = min(ok, key=lambda r: (r["lap_time_interp_s"], r["q_l"])) if ok else None
    ref = next(r for r in laps if abs(r["q_l"] - L.QL_DEFAULT) < 1e-9)
    lo = hi = None                                   # admissible run of q_l around q_l = 1
    if ref[RULE]:
        qs = [r["q_l"] for r in laps]
        j = k = qs.index(ref["q_l"])
        while j > 0 and laps[j - 1][RULE]:
            j -= 1
        while k < len(laps) - 1 and laps[k + 1][RULE]:
            k += 1
        lo, hi = laps[j]["q_l"], laps[k]["q_l"]
    fails = [r for r in laps if not r[RULE]]

    def kind(r):
        return ("timeout" if r["timeout"] else "exit" if r["exit_012"]
                else "reverse" if r.get("reverse") else "other")
    return dict(
        n=len(laps), admissible=len(ok),
        failing={f"{r['q_l']:g}": kind(r) for r in fails},
        best_q_l=None if best is None else best["q_l"],
        best_lap=None if best is None else best["lap_time_interp_s"],
        lap_at_ql1=ref["lap_time_interp_s"], track_at_ql1=ref[RULE],
        gain_best_vs_ql1_ms=(None if best is None or not ref[RULE]
                             else 1000.0 * (ref["lap_time_interp_s"] - best["lap_time_interp_s"])),
        admissible_run_around_ql1=None if lo is None else [lo, hi],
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
        for r in sorted(recs, key=lambda r: (r["mu"], r["q_l"])):
            w.writerow({k: r.get(k) for k in COLUMNS})
    summary = dict(reconcile=reconcile_report(root),
                   per_mu={f"{mu:g}": summarise_mu([r for r in recs if r["mu"] == mu]) for mu in MUS})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("reconcile:", summary["reconcile"])
    for mu, s in summary["per_mu"].items():
        print(f"mu {mu}: {s['admissible']}/{s['n']} inside, q_l=1 {s['lap_at_ql1']}, best q_l "
              f"{s['best_q_l']} {s['best_lap']}, run around 1 {s['admissible_run_around_ql1']}, "
              f"failing {s['failing']}")
    from formal.mpcc_lag_weight.plot import plot_sweep
    plot_sweep(recs, out / "fig_ql_sweep.png")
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
