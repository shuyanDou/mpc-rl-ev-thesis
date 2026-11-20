"""PROTOCOL.md: constant (mu, q_c) maps on cars whose plant differs from the MPC's model, without
any training: is there anything for a weight learner to adapt to?

    python -m formal.mpcc_mismatch_map.map3 --stage reconcile            # nominal car = the z = 100 map
    python -m formal.mpcc_mismatch_map.map3 --stage coarse --shard 3/16  # coarse map, validation starts
    python -m formal.mpcc_mismatch_map.map3 --stage refine_plan
    python -m formal.mpcc_mismatch_map.map3 --stage refine --shard 3/16  # fine cells around each car's best
    python -m formal.mpcc_mismatch_map.map3 --stage select               # per-car best, robust constants
    python -m formal.mpcc_mismatch_map.map3 --stage test --shard 3/16    # 60 test starts
    python -m formal.mpcc_mismatch_map.map3 --stage aggregate

Only the plant changes; the MPC keeps the nominal model. One parameter at a time:
    C2  (yaw rate v C2 delta, and a_lat)  x 0.85, 0.90, 0.95, 1.05, 1.10, 1.15
    Cm1 (motor gain in dv/dt)             x 0.80, 0.90, 1.10, 1.20
    Cr2 (quadratic drag in dv/dt)         x 0.50, 0.75, 1.50, 2.00
The controller, fallback, starts, lap record and rule are those of the z = 100 map
(formal/mpcc_mu_qc_map_z100/ctrl.py and formal/mpcc_mu_qc_map_two_z): the lap driver is that
module's ``drive`` with the start builder swapped for one that also scales the plant parameters.
At scale 1 the builder is formal/mpcc_mu_qc_map's ``make_env`` (the reconcile checks laps bitwise).

Coarse grid: mu 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50, 1.60, 1.70, 1.80, 1.85,
1.90, 2.00; q_c every second value of the map's 16 (1 ... 25.12) and 30. Both are subsets of the
nominal map's grid, which contains the nominal best constant (1.85, 25.12). Refinement: around
each car's fastest admissible coarse cell, the fine-grid cells within +-0.10 in mu (step 0.05) and
+-2 positions in the 16 q_c values. Admissible = all 20 validation laps inside (track_012).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np

from formal.common import manifest
from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import OUTPUT_ROOT, REPO_ROOT, run_dir
from formal.mpcc_margin_schedule.evaluate import paired
from formal.mpcc_mu_qc_map_z100 import ctrl as ZC
from formal.mpcc_mu_qc_map_z100 import map as MAPZ
from formal.mpcc_track_bound import bound as B

import common as exp12                                            # scripts/exp12
import prefill_boundary as PB                                     # scripts/exp12
from leap_c.examples.race_car.dynamics import RaceCarDynamicsParameters

EXPERIMENT = "mpcc_mismatch_map"
RULE = B.PRIMARY_RULE                                             # track_012
VAL = MAPZ.VAL_SEEDS                                              # 7000-7019
TEST = tuple(range(8400, 8460))                                   # 60, never used before
N_ONLY_JITTER = MAPZ.N_ONLY_JITTER                                # (0, 0.02, 0)
LEVELS = {"C2": (0.85, 0.90, 0.95, 1.05, 1.10, 1.15),
          "Cm1": (0.80, 0.90, 1.10, 1.20),
          "Cr2": (0.50, 0.75, 1.50, 2.00)}
NOMINAL = "nominal"
CARS = {NOMINAL: dict(C2=1.0, Cm1=1.0, Cr2=1.0)}
for _p, _ls in LEVELS.items():
    for _x in _ls:
        CARS[f"{_p}x{_x:.2f}"] = dict(C2=1.0, Cm1=1.0, Cr2=1.0) | {_p: _x}
MISMATCHED = tuple(c for c in CARS if c != NOMINAL)
QCS_ALL = MAPZ.QCS                                                # 16 values, 1 ... 25.12, 30
MUS_FINE = tuple(round(0.10 + 0.05 * k, 2) for k in range(39))    # the nominal map's mu grid
MUS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50, 1.60, 1.70, 1.80, 1.85, 1.90, 2.00)
QCS = QCS_ALL[0:15:2] + (30.0,)                                   # 1, 1.58, ..., 25.12, 30
BEST_NOMINAL = (1.85, 25.1189)
assert set(MUS) <= set(MUS_FINE) and set(QCS) <= set(QCS_ALL) and len(QCS) == 9
assert BEST_NOMINAL[0] in MUS and BEST_NOMINAL[1] in QCS
GAIN_MS, INSIDE_MIN, MCNEMAR_P = 20.0, 3, 0.05                    # decision thresholds (PROTOCOL.md)
NEW_FILES = ("formal/mpcc_mismatch_map/map3.py", "formal/mpcc_mismatch_map/PROTOCOL.md",
             "formal/mpcc_mismatch_map/chain.sh")
CLAIMS = "claims"


def code_supplement() -> dict:
    return {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in NEW_FILES
            if (REPO_ROOT / p).exists()}


def kind_of(car: str) -> str | None:
    return None if car == NOMINAL else car.split("x")[0]


# --------------------------------------------------------------------------- one lap

def make_car_env(car: str, seed: int):
    """formal/mpcc_mu_qc_map's start builder (n-only jitter; prefill_boundary.make_perturbed_env with
    the nominal base plant) with C2, Cm1 and Cr2 of the PLANT scaled; the MPC is not touched."""
    if exp12.PLANT_MODE != "nominal":
        raise SystemExit(f"plant mode {exp12.PLANT_MODE!r}; the evaluation switches must set 'nominal'")
    sc = CARS[car]
    p = RaceCarDynamicsParameters()
    params = RaceCarDynamicsParameters(m=p.m, C1=p.C1, C2=p.C2 * (1.0 * sc["C2"]), Cm1=p.Cm1 * (1.0 * sc["Cm1"]),
                                       Cm2=p.Cm2, Cr0=p.Cr0 * (1.0 * 1.0), Cr2=p.Cr2 * (1.0 * sc["Cr2"]))
    cfg = PB.RaceCarEnvConfig(dt=PB.DT, max_steps=PB.MAX_STEPS, reward=PB.REWARD,
                              curvature_preview=PB.CURVATURE_PREVIEW, dynamics_params=params,
                              randomize_init_state=True, init_state_jitter=tuple(N_ONLY_JITTER), random_seed=seed)
    env = PB.RaceCarEnv(cfg=cfg)
    plant = PB.SubstepPlant(env, PB.PLANT_SUBSTEPS, PB.SATURATION)
    env.integrator = plant
    return PB.ExpTaskWrapper(env, plant, PB.TIMEOUT_PENALTY, w_alat=exp12.W_ALAT, w_alat_event=exp12.W_ALAT_EVENT)


def drive(controller, fallback, q_c: float, seed: int, car: str) -> dict:
    """formal/mpcc_mu_qc_map_z100/ctrl.py ``drive`` on ``car`` (its start builder swapped, then restored)."""
    if seed == 0:
        raise ValueError("the un-jittered start 0 is not used here")
    m = ZC.M
    old = m.make_env
    m.make_env = lambda s: make_car_env(car, s)
    try:
        rec = ZC.drive(controller, fallback, q_c, seed)
    finally:
        m.make_env = old
    rec["plant"] = CARS[car]
    return rec


class Worker:
    """One compiled mu at a time (the controller does not depend on the car)."""

    def __init__(self) -> None:
        self.mu, self.ctrl, self.fb = None, None, None

    def __call__(self, job: dict) -> dict:
        if self.fb is None:
            self.fb = ZC.make_fallback(ZC.SLACK_L1)
        if job["mu"] != self.mu:
            self.ctrl, self.mu = None, None
            self.ctrl, self.mu = ZC.make_controller(job["mu"], slack_l1=ZC.SLACK_L1), job["mu"]
        return drive(self.ctrl, self.fb, job["q_c"], job["seed"], job["car"])


# --------------------------------------------------------------------------- job lists and shards

def coarse_blocks() -> list[tuple[str, float]]:
    return [(car, mu) for mu in sorted(MUS, reverse=True) for car in MISMATCHED]


def coarse_jobs() -> list[dict]:
    return [dict(stage="coarse", car=c, mu=mu, q_c=q, seed=s) for c, mu in coarse_blocks() for q in QCS for s in VAL]


def write_json(path: Path, obj) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists; formal runs are never resumed or overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def drive_list(stage: str, shard: str, mine_or_blocks, total: int, use_claims: bool) -> None:
    i, n = (int(x) for x in shard.split("/"))
    out = run_dir(EXPERIMENT, f"{stage}_shard{i:02d}of{n:02d}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    switches = B.configure_evaluation()
    record = manifest.start(out, EXPERIMENT, dict(stage=stage, shard=shard, n_jobs_total=total, switches=switches,
                                                  plant_mode=exp12.PLANT_MODE, cars=CARS, mus=list(MUS),
                                                  qcs=list(QCS), val=list(VAL), test=list(TEST),
                                                  code_supplement=code_supplement()))
    status, done, t0, work, blocks = "failed", 0, time.monotonic(), Worker(), []
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for block, jobs in mine_or_blocks:
                if use_claims and not claim(stage, block):
                    continue
                blocks.append(block)
                for job in jobs:
                    t = time.monotonic()
                    rec = dict(job=job, **work(job))
                    rec["wall_s"] = time.monotonic() - t
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    done += 1
                print(f"[{stage} {shard}] {block} done ({done} laps, {time.monotonic() - t0:.0f} s)", flush=True)
        status = "finished"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done, blocks=blocks,
                        seconds_per_job=(time.monotonic() - t0) / max(done, 1))


def claim(stage: str, block: str) -> bool:
    root = OUTPUT_ROOT / EXPERIMENT / f"{stage}_{CLAIMS}"
    if not root.is_dir():
        raise SystemExit(f"{root} missing; chain.sh creates it once before the shards start")
    try:
        fd = os.open(root / f"{block}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
    os.close(fd)
    return True


def stage_coarse(shard: str) -> None:
    blocks = []
    for car, mu in coarse_blocks():
        jobs = [dict(stage="coarse", car=car, mu=mu, q_c=q, seed=s) for q in QCS for s in VAL]
        blocks.append((f"{car}_mu{mu:.2f}".replace(".", "p"), jobs))
    drive_list("coarse", shard, blocks, len(coarse_jobs()), use_claims=True)


def chunked(jobs: list[dict], shard: str) -> list[tuple[str, list[dict]]]:
    """Contiguous chunk of the jobs sorted by mu (few compiles per shard), split into blocks of one mu."""
    i, n = (int(x) for x in shard.split("/"))
    jobs = sorted(jobs, key=lambda j: (j["mu"], j["car"], j["q_c"], j["seed"]))
    edges = np.linspace(0, len(jobs), n + 1).round().astype(int)
    mine = jobs[edges[i]:edges[i + 1]]
    out: dict[float, list] = {}
    for j in mine:
        out.setdefault(j["mu"], []).append(j)
    return [(f"mu{mu:.2f}", js) for mu, js in out.items()]


# --------------------------------------------------------------------------- loading and cells

def load(stage: str, expected: list[dict] | None = None) -> list[dict]:
    recs = []
    for d in sorted(x for x in (OUTPUT_ROOT / EXPERIMENT).glob(f"{stage}_shard*of*") if x.is_dir()):
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") != "finished":
            raise SystemExit(f"{d} has status {m.get('status')!r}")
        recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    if expected is not None:
        k = lambda j: json.dumps(j, sort_keys=True)  # noqa: E731
        if sorted(k(r["job"]) for r in recs) != sorted(k(j) for j in expected):
            raise SystemExit(f"stage {stage}: job list incomplete or duplicated ({len(recs)} of {len(expected)})")
    return recs


def nominal_map_val() -> list[dict]:
    """The nominal car's validation laps of the z = 100 map (formal/mpcc_mu_qc_map_two_z)."""
    out = []
    for f in sorted((OUTPUT_ROOT / "mpcc_mu_qc_map_two_z").glob("run_shard*of*/laps.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                j = r["job"]
                if j["z"] == 100.0 and j["seed"] in VAL:
                    out.append(dict(r, job=dict(stage="map", car=NOMINAL, mu=j["mu"], q_c=j["q_c"], seed=j["seed"])))
    if len(out) != 39 * 16 * 20:
        raise SystemExit(f"nominal map: {len(out)} validation laps, expected {39 * 16 * 20}")
    return out


def cells(recs: list[dict]) -> dict:
    """(car, mu, q_c) -> validation summary of that constant on that car."""
    by: dict[tuple, list] = {}
    for r in recs:
        j = r["job"]
        by.setdefault((j["car"], round(j["mu"], 4), round(j["q_c"], 4)), []).append(r)
    out = {}
    for k, laps in by.items():
        if len(laps) != len(VAL):
            raise SystemExit(f"cell {k}: {len(laps)} laps")
        ok = [r for r in laps if r[RULE]]
        out[k] = dict(inside=len(ok), mean_lap=float(np.mean([r["lap_time_interp_s"] for r in ok])) if ok else None)
    return out


def best_cell(cs: dict, car: str):
    adm = [(k, v) for k, v in cs.items() if k[0] == car and v["inside"] == len(VAL)]
    if not adm:
        return None
    k, v = min(adm, key=lambda kv: (kv[1]["mean_lap"], kv[0][1], kv[0][2]))
    return dict(mu=k[1], q_c=k[2], **v)


# --------------------------------------------------------------------------- stages

def stage_reconcile() -> None:
    out = run_dir(EXPERIMENT, "reconcile")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    checks = [(1.85, 25.1189, 7000), (0.10, 10.0, 7000), (2.0, 12.5893, 7008)]
    switches = B.configure_evaluation()
    record = manifest.start(out, EXPERIMENT, dict(stage="reconcile", checks=checks, switches=switches,
                                                  plant_mode=exp12.PLANT_MODE, code_supplement=code_supplement()))
    status, results, work = "failed", [], Worker()
    keys = ("lap_time_interp_s", "max_abs_n", RULE, "steps")
    try:
        ref = {(round(r["job"]["mu"], 4), round(r["job"]["q_c"], 4), r["job"]["seed"]): r for r in nominal_map_val()}
        for mu, q, s in checks:
            now = work(dict(stage="reconcile", car=NOMINAL, mu=mu, q_c=q, seed=s))
            old = ref[(mu, q, s)]
            eq = all(now.get(k) == old.get(k) for k in keys)
            results.append(dict(mu=mu, q_c=q, seed=s, equal=eq, now={k: now.get(k) for k in keys},
                                earlier={k: old.get(k) for k in keys}))
            print(f"[reconcile] ({mu}, {q}) start {s}: {'bitwise' if eq else 'DIFFERENT'}", flush=True)
        (out / "reconcile.json").write_text(json.dumps(results, indent=1) + "\n")
        status = "finished" if all(r["equal"] for r in results) else "mismatch"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, results=results)


def refine_jobs() -> list[dict]:
    return [dict(j) for j in json.loads((run_dir(EXPERIMENT, "refine_plan") / "plan.json").read_text())["jobs"]]


def stage_refine_plan() -> None:
    cs = cells(load("coarse", coarse_jobs()))
    jobs, per_car = [], {}
    for car in MISMATCHED:
        b = best_cell(cs, car)
        per_car[car] = b
        if b is None:
            continue
        im, iq = MUS_FINE.index(round(b["mu"], 2)), QCS_ALL.index(b["q_c"])
        for mu in MUS_FINE[max(0, im - 2): im + 3]:
            for q in QCS_ALL[max(0, iq - 2): iq + 3]:
                if (car, round(mu, 4), round(q, 4)) in cs:
                    continue
                jobs += [dict(stage="refine", car=car, mu=mu, q_c=q, seed=s) for s in VAL]
    write_json(run_dir(EXPERIMENT, "refine_plan") / "plan.json",
               dict(coarse_best=per_car, jobs=jobs, code_supplement=code_supplement()))
    print(f"refine: {len(jobs)} laps; coarse best {per_car}")


def all_val_cells() -> dict:
    return cells(load("coarse", coarse_jobs()) + load("refine", refine_jobs()) + nominal_map_val())


def robust_constant(cs: dict, kind: str) -> dict:
    """Coarse cell with the most validation laps inside summed over the kind's cars and the nominal car,
    then the lowest mean of the per-car mean laps."""
    cars = [NOMINAL] + [c for c in MISMATCHED if kind_of(c) == kind]
    scored = []
    for mu in MUS:
        for q in QCS:
            vs = [cs[(c, round(mu, 4), round(q, 4))] for c in cars]
            if any(v["mean_lap"] is None for v in vs):
                continue
            scored.append((-sum(v["inside"] for v in vs), float(np.mean([v["mean_lap"] for v in vs])), mu, q,
                           [v["inside"] for v in vs]))
    s = min(scored)
    return dict(mu=s[2], q_c=s[3], total_inside=-s[0], of=len(VAL) * len(cars), mean_lap=s[1], inside_per_car=s[4])


def test_plan_path() -> Path:
    return run_dir(EXPERIMENT, "select") / "select.json"


def stage_select() -> None:
    cs = all_val_cells()
    best = {car: best_cell(cs, car) for car in CARS}
    robust = {k: robust_constant(cs, k) for k in LEVELS}
    plan = {}
    for car in CARS:
        consts = {"nominal_best": BEST_NOMINAL}
        if best[car] is not None:
            consts["car_best"] = (best[car]["mu"], best[car]["q_c"])
        kinds = list(LEVELS) if car == NOMINAL else [kind_of(car)]
        for k in kinds:
            consts[f"robust_{k}"] = (robust[k]["mu"], robust[k]["q_c"])
        plan[car] = consts
    nb = {car: cs[(car, BEST_NOMINAL[0], BEST_NOMINAL[1])] for car in CARS}
    write_json(test_plan_path(), dict(car_best_val=best, nominal_best_val=nb, robust_val=robust, test=plan,
                                      code_supplement=code_supplement()))
    for car in CARS:
        print(f"{car:10s} nominal best val {nb[car]} | car best {best[car]}")
    print("robust", robust)


def test_jobs() -> list[dict]:
    plan = json.loads(test_plan_path().read_text())["test"]
    pairs = {(car, tuple(c)) for car, consts in plan.items() for c in consts.values()}
    return [dict(stage="test", car=car, mu=c[0], q_c=c[1], seed=s) for car, c in sorted(pairs) for s in TEST]


def stage_aggregate() -> None:
    sel = json.loads(test_plan_path().read_text())
    recs = load("test", test_jobs())
    by: dict[tuple, dict] = {}
    for r in recs:
        j = r["job"]
        by.setdefault((j["car"], round(j["mu"], 4), round(j["q_c"], 4)), {})[j["seed"]] = r

    def laps(car, c):
        return by[(car, round(c[0], 4), round(c[1], 4))]

    def summ(ls: dict) -> dict:
        ok = [r for r in ls.values() if r[RULE]]
        return dict(inside=len(ok), n=len(ls), mean_lap=float(np.mean([r["lap_time_interp_s"] for r in ok])) if ok else None,
                    exit_s=sorted(round(float(r["exit_s"]), 2) for r in ls.values() if r.get("exit_012")))

    def room(g: dict) -> dict:
        inside = (g["pass_policy"] - g["pass_ref"] >= INSIDE_MIN) and g["mcnemar_p"] < MCNEMAR_P
        time_ = (g["both"] > 0 and g["lap_diff_ms"] >= GAIN_MS and g["lap_diff_ci_ms"][0] > 0)
        return dict(inside=bool(inside), time=bool(time_), any=bool(inside or time_))

    nominal_on_nominal = summ(laps(NOMINAL, BEST_NOMINAL))
    rows = {}
    for car, consts in sel["test"].items():
        ref = laps(car, BEST_NOMINAL)
        row = dict(nominal_best=summ(ref), shift_ms=None)
        if row["nominal_best"]["mean_lap"] is not None and nominal_on_nominal["mean_lap"] is not None:
            row["shift_ms"] = 1e3 * (row["nominal_best"]["mean_lap"] - nominal_on_nominal["mean_lap"])
        for name, c in consts.items():
            if name == "nominal_best":
                continue
            g = paired(laps(car, c), ref, RULE)                      # lap_diff_ms = nominal best - this (>0: this faster)
            row[name] = dict(const=c, test=summ(laps(car, c)), gain_vs_nominal_best=g, room=room(g))
        if "car_best" in consts and car != NOMINAL:
            k = kind_of(car)
            g = paired(laps(car, consts["car_best"]), laps(car, consts[f"robust_{k}"]), RULE)
            row["car_best_vs_robust"] = dict(gain=g, room=room(g))
        rows[car] = row
    verdict = {}
    for k in LEVELS:
        cars = [c for c in MISMATCHED if kind_of(c) == k]
        room_nominal = [c for c in cars if rows[c].get("car_best", {}).get("room", {}).get("any")]
        room_robust = [c for c in cars if rows[c].get("car_best_vs_robust", {}).get("room", {}).get("any")]
        if not room_nominal:
            v = "nothing to learn: no car of this kind beats the nominal best constant"
        elif not room_robust:
            v = "one retuned constant suffices: the robust constant closes the room on every car"
        else:
            v = "per-car adaptation could pay: the car's own best beats the robust constant on " + ", ".join(room_robust)
        none_ok = [c for c in cars if "car_best" not in sel["test"][c]]
        if none_ok:
            v += "; no admissible constant on validation for " + ", ".join(none_ok)
        verdict[k] = dict(room_vs_nominal_best=room_nominal, room_vs_robust=room_robust,
                          no_admissible_constant=none_ok, verdict=v)
    out = run_dir(EXPERIMENT, "summary")
    write_json(out / "summary.json", dict(select=sel, rows=rows, verdict=verdict,
                                          thresholds=dict(gain_ms=GAIN_MS, inside_min=INSIDE_MIN, mcnemar_p=MCNEMAR_P)))
    lines = ["gain = nominal-best lap minus the other constant's lap, on test starts where both are inside (positive: other faster)", "",
             "| car | nominal best: test in / lap (shift ms) | car best (mu, q_c) | car best: test in / lap | gain [ms] (CI) | room | robust gain [ms] | car best vs robust [ms] |",
             "|---|---|---|---|---|---|---|---|"]
    for car, r in rows.items():
        nb = r["nominal_best"]
        cb = r.get("car_best")
        rk = next((v for n, v in r.items() if n.startswith("robust_")), None)
        cvr = r.get("car_best_vs_robust")
        fmt = lambda g: f"{g['lap_diff_ms']:+.1f} [{g['lap_diff_ci_ms'][0]:+.1f}, {g['lap_diff_ci_ms'][1]:+.1f}]"  # noqa: E731
        lines.append(f"| {car} | {nb['inside']} / {(nb['mean_lap'] or math.nan):.3f} ({(r['shift_ms'] or math.nan):+.0f}) | "
                     + (f"{tuple(cb['const'])} | {cb['test']['inside']} / {(cb['test']['mean_lap'] or math.nan):.3f} | "
                        f"{fmt(cb['gain_vs_nominal_best'])} ({cb['gain_vs_nominal_best']['pass_policy']} vs "
                        f"{cb['gain_vs_nominal_best']['pass_ref']}) | {cb['room']} | " if cb else "none admissible | | | | ")
                     + (f"{fmt(rk['gain_vs_nominal_best'])} | " if rk else " | ")
                     + (f"{fmt(cvr['gain'])} |" if cvr else " |"))
    lines += ["", *[f"- {k}: {v['verdict']}" for k, v in verdict.items()]]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=("reconcile", "coarse", "refine_plan", "refine", "select", "test", "aggregate"))
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.stage == "reconcile":
        stage_reconcile()
    elif a.stage == "coarse":
        stage_coarse(a.shard)
    elif a.stage == "refine_plan":
        stage_refine_plan()
    elif a.stage == "refine":
        drive_list("refine", a.shard, chunked(refine_jobs(), a.shard), len(refine_jobs()), use_claims=False)
    elif a.stage == "select":
        stage_select()
    elif a.stage == "test":
        drive_list("test", a.shard, chunked(test_jobs(), a.shard), len(test_jobs()), use_claims=False)
    else:
        stage_aggregate()


if __name__ == "__main__":
    main()
