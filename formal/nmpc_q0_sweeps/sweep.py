"""Q[0] sweeps on the tracking NMPC: what a constant, a straight/corner schedule and a
per-vehicle constant can gain, without any learning.

Three sweeps, one run each (PROTOCOL.md has the full definitions):

  fixed        every Q[0] on the grid as a constant, nominal vehicle, on the 5 validation
               starts, the 5 test starts and the un-jittered leap-c start.
  schedule     Q[0] = q_straight on straights and q_corner in corners. Selected on the
               validation starts in two rounds (a coarse grid at lead 0.2 m, then a fine
               neighbourhood of the winner at three leads), the winner reported on the test
               starts.
  per_vehicle  every Q[0] on the grid on each of 3 sampled vehicles, 5 starts each.

Every lap is deterministic (one thread per solve), so the order and the number of workers do
not change any number. Laps are appended to laps.csv as they finish.

    ALLOW_DIRTY=1 python -m formal.nmpc_q0_sweeps.sweep --sweep fixed --q0-grid 0.10,0.16 \
        --max-starts 2 --workers 2 --out /tmp/nmpc_smoke
    bash formal/nmpc_q0_sweeps/launch_sweeps.sh 16
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from formal.common import manifest, nmpc
from formal.common.paths import run_dir

EXPERIMENT = "nmpc_q0_sweeps"

FIXED_GRID = tuple(round(0.01 + 0.005 * k, 4) for k in range(33))  # 0.01 ... 0.17

# schedule, round 1: 9 x 9 coarse grid on the box, both orders, constants excluded
SCHED_COARSE = tuple(round(0.01 + 0.02 * k, 4) for k in range(9))  # 0.01 ... 0.17
SCHED_LEAD0 = 0.2
# schedule, round 2: +-0.02 around the round-1 winner in steps of 0.01, at these leads
SCHED_FINE_STEP, SCHED_FINE_HALF = 0.01, 2
SCHED_LEADS = (0.0, 0.2, 0.4)

FIELDS = [
    "sweep", "stage", "split", "vehicle_id", "cm1", "cr0", "cr2", "start",
    "policy", "q0", "q_straight", "q_corner", "lead",
    "s0", "n0", "alpha0", "steps", "elapsed_s", "completed", "violation", "timeout",
    "lap_time", "flying_time", "score", "max_abs_n", "min_v", "reverse_fraction",
    "n_status_nonzero", "n_status_maxiter", "n_status_qp", "n_status_other", "first_fail_step",
    "q0_mean", "q0_min", "q0_max", "q0_std", "frac_straight",
    *nmpc.RULES, "wall_s",
]


# ------------------------------------------------------------------- worker side

_CTRL = None
_ENVS: dict = {}


def _init_worker() -> None:
    # acados prints every QP failure to stdout from C; keep the run log readable
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    import torch

    torch.set_num_threads(1)
    global _CTRL
    _CTRL = nmpc.make_controller()


def _run(task: dict) -> dict:
    veh = nmpc.Vehicle(task["vehicle_id"], task["cm1"], task["cr0"], task["cr2"])
    if veh not in _ENVS:
        _ENVS[veh] = nmpc.make_env(veh, jitter=True)
    if task["policy"] == "const":
        policy = nmpc.ConstantQ0(task["q0"])
    else:
        policy = nmpc.StraightCornerQ0(task["q_straight"], task["q_corner"], task["lead"])
    rec = nmpc.rollout(_CTRL, _ENVS[veh], policy, task["start"])
    return {**task, **rec}


# ------------------------------------------------------------------- task lists

def _task(sweep, stage, split, start, vehicle=nmpc.NOMINAL, **policy) -> dict:
    t = dict(sweep=sweep, stage=stage, split=split, start=start, **asdict(vehicle),
             q0="", q_straight="", q_corner="", lead="")
    t.update(policy)
    return t


def const(q0):
    return dict(policy="const", q0=float(q0))


def sched(qs, qc, lead):
    return dict(policy="sched", q_straight=float(qs), q_corner=float(qc), lead=float(lead))


def _starts(split: str, max_starts: int | None) -> tuple:
    seeds = nmpc.START_SEEDS[split]
    return seeds[:max_starts] if max_starts else seeds


def policy_name(t: dict) -> str:
    if t["policy"] == "const":
        return f"const_{t['q0']:.4f}"
    return f"sched_{t['q_straight']:.4f}_{t['q_corner']:.4f}_lead{t['lead']:.2f}"


# ------------------------------------------------------------------- driver

class Runner:
    def __init__(self, out: Path, workers: int):
        self.out = out
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker)
        self.csv_path = out / "laps.csv"
        self.fh = self.csv_path.open("w", newline="")
        self.writer = csv.DictWriter(self.fh, FIELDS, extrasaction="ignore")
        self.writer.writeheader()
        self.done = 0

    def run(self, tasks: list[dict], label: str) -> list[dict]:
        t0 = time.time()
        rows = []
        print(f"[{label}] {len(tasks)} laps", flush=True)
        for rec in self.pool.imap_unordered(_run, tasks, chunksize=1):
            self.writer.writerow(rec)
            self.fh.flush()
            rows.append(rec)
            self.done += 1
            k = len(rows)
            if k % 50 == 0 or k == len(tasks):
                rate = (time.time() - t0) / k
                print(f"[{label}] {k}/{len(tasks)} laps, {rate:.1f} s per lap overall, "
                      f"ETA {rate * (len(tasks) - k) / 60:.0f} min", flush=True)
        return rows

    def close(self):
        self.pool.close()
        self.pool.join()
        self.fh.close()


def group(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(policy_name(r), []).append(r)
    return out


def best(rows: list[dict]) -> tuple[str, list[dict]]:
    """Winner under the protocol's lexicographic rule; ties go to the smaller mean Q[0]."""
    groups = group(rows)
    name = min(groups, key=lambda k: (*nmpc.rank_key(groups[k]), groups[k][0]["q0_mean"]))
    return name, groups[name]


def sweep_fixed(runner: Runner, grid, max_starts) -> dict:
    tasks = [_task("fixed", "grid", split, start, **const(q))
             for split in ("val", "test") for start in _starts(split, max_starts)
             for q in grid]
    tasks += [_task("fixed", "grid", nmpc.NOMINAL_START, nmpc.NOMINAL_START, **const(q))
              for q in grid]
    rows = runner.run(tasks, "fixed")
    name, _ = best([r for r in rows if r["split"] == "val"])
    return dict(selected_on_val=name)


def sweep_schedule(runner: Runner, max_starts, coarse_grid=SCHED_COARSE, leads=SCHED_LEADS) -> dict:
    val = _starts("val", max_starts)
    coarse = [(qs, qc) for qs, qc in itertools.product(coarse_grid, coarse_grid) if qs != qc]
    r1 = runner.run([_task("schedule", "round1", "val", s, **sched(qs, qc, SCHED_LEAD0))
                     for qs, qc in coarse for s in val], "schedule round 1")
    name1, laps1 = best(r1)
    qs1, qc1 = laps1[0]["q_straight"], laps1[0]["q_corner"]

    lo, hi = nmpc.Q0_BOX
    near = lambda q: [round(q + SCHED_FINE_STEP * k, 4)  # noqa: E731
                      for k in range(-SCHED_FINE_HALF, SCHED_FINE_HALF + 1)
                      if lo - 1e-9 <= q + SCHED_FINE_STEP * k <= hi + 1e-9]
    seen = {(qs, qc, SCHED_LEAD0) for qs, qc in coarse}
    fine = [(qs, qc, lead) for lead in leads for qs in near(qs1) for qc in near(qc1)
            if qs != qc and (qs, qc, lead) not in seen]
    r2 = runner.run([_task("schedule", "round2", "val", s, **sched(qs, qc, lead))
                     for qs, qc, lead in fine for s in val], "schedule round 2")
    name2, laps2 = best(r1 + r2)
    w = laps2[0]

    test = _starts("test", max_starts)
    final = [_task("schedule", "report", "test", s, **sched(w["q_straight"], w["q_corner"], w["lead"]))
             for s in test]
    if name2 != name1:  # the round-1 winner too, so the effect of round 2 is visible on test
        final += [_task("schedule", "report", "test", s, **sched(qs1, qc1, SCHED_LEAD0))
                  for s in test]
    runner.run(final, "schedule report")
    return dict(round1_winner=name1, selected_on_val=name2)


def sweep_per_vehicle(runner: Runner, grid, max_starts) -> dict:
    fleet = nmpc.sampled_vehicles()
    with (runner.out / "vehicles.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, ["vehicle_id", "cm1", "cr0", "cr2"])
        w.writeheader()
        w.writerows(asdict(v) for v in fleet)
    tasks = [_task("per_vehicle", "grid", "vehicle", s, v, **const(q))
             for v in fleet for s in _starts("vehicle", max_starts) for q in grid]
    rows = runner.run(tasks, "per_vehicle")
    sel = {}
    for v in fleet:
        sel[v.vehicle_id], _ = best([r for r in rows if r["vehicle_id"] == v.vehicle_id])
    return dict(selected_per_vehicle=sel)


def parse_grid(text: str | None) -> tuple[float, ...]:
    """'0.01,0.02' or 'start:stop:step' (stop included)."""
    if text is None:
        return FIXED_GRID
    if ":" in text:
        a, b, c = (float(x) for x in text.split(":"))
        return tuple(round(a + c * k, 4) for k in range(int(round((b - a) / c)) + 1))
    return tuple(float(x) for x in text.split(","))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sweep", choices=("fixed", "schedule", "per_vehicle"), required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--q0-grid", default=None, help="default: 0.01 to 0.17 in steps of 0.005")
    p.add_argument("--max-starts", type=int, default=None, help="smoke tests only")
    p.add_argument("--sched-coarse", default=None, help="smoke tests only; default 0.01:0.17:0.02")
    p.add_argument("--sched-leads", default=None, help="smoke tests only; default 0,0.2,0.4")
    p.add_argument("--run-name", default=None, help="default: the sweep name")
    p.add_argument("--out", type=Path, default=None, help="override the output directory")
    a = p.parse_args()

    out = a.out or run_dir(EXPERIMENT, a.run_name or a.sweep)
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    grid = parse_grid(a.q0_grid)
    coarse = parse_grid(a.sched_coarse) if a.sched_coarse else SCHED_COARSE
    leads = parse_grid(a.sched_leads) if a.sched_leads else SCHED_LEADS
    config = dict(
        sweep=a.sweep, workers=a.workers, q0_grid=list(grid), max_starts=a.max_starts,
        controller=nmpc.CONTROLLER, n_horizon=nmpc.N_HORIZON, t_horizon=nmpc.T_HORIZON,
        nlp_solver_max_iter=nmpc.NLP_MAX_ITER,
        dt=nmpc.DT, max_steps=nmpc.MAX_STEPS, reward=asdict(nmpc.REWARD),
        init_jitter=list(nmpc.INIT_JITTER), start_seeds={k: list(v) for k, v in nmpc.START_SEEDS.items()},
        vehicles=[asdict(v) for v in nmpc.sampled_vehicles()], rule_select=nmpc.RULE_SELECT,
        schedule=dict(coarse=list(coarse), lead0=SCHED_LEAD0, fine_step=SCHED_FINE_STEP,
                      fine_half=SCHED_FINE_HALF, leads=list(leads),
                      straight_kappa=nmpc.STRAIGHT_KAPPA),
    )
    record = manifest.start(out, EXPERIMENT, config)
    status, results = "failed", {}
    runner = Runner(out, a.workers)
    try:
        if a.sweep == "fixed":
            results = sweep_fixed(runner, grid, a.max_starts)
        elif a.sweep == "schedule":
            results = sweep_schedule(runner, a.max_starts, coarse, leads)
        else:
            results = sweep_per_vehicle(runner, grid, a.max_starts)
        status = "finished"
    finally:
        runner.close()
        results["laps"] = runner.done
        manifest.finish(out, record, status, **results)
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
