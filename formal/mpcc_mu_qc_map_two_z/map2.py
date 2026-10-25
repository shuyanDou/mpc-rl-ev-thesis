"""The constant (mu, q_c) map with the same linear slack weight z on all five soft constraints, at
z = 0.1 (the leap-c default) and z = 100, on a uniform mu grid (PROTOCOL.md).

The controller, fallback, starts, lap record and rule are those of formal/mpcc_mu_qc_map_z100
(LEDGER section 11) unchanged; only z and the mu grid differ:

    mu   0.10, 0.15, ..., 2.00 (39 values, step 0.05)
    q_c  the 16 values of section 11 (10^(k/10), k = 0...14, and 30)
    z    0.1 and 100 on a_long, a_lat, |n|, D, delta (quadratic slack weight 0.001)

    python -m formal.mpcc_mu_qc_map_two_z.map2 --stage reconcile        # z = 100 repeats section 11
    python -m formal.mpcc_mu_qc_map_two_z.map2 --stage run --shard 3/16
    python -m formal.mpcc_mu_qc_map_two_z.map2 --stage aggregate --root DIR

Work is split into 78 blocks (z, mu), each 16 q_c x 21 starts = 336 laps on one compiled controller.
Shards take the next unclaimed block from a shared claims directory (an exclusive file creation),
heaviest blocks first, so the slow z = 0.1 laps do not leave shards idle. A lap's result does not
depend on which shard drives it (a fresh episode starts from the initializer every lap).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from formal.common import manifest
from formal.common.paths import OUTPUT_ROOT, run_dir
from formal.mpcc_track_bound import bound as B
from formal.mpcc_mu_qc_map_z100 import ctrl as C
from formal.mpcc_mu_qc_map_z100 import map as MAPZ

EXPERIMENT = "mpcc_mu_qc_map_two_z"
MUS = tuple(round(0.10 + 0.05 * k, 2) for k in range(39))
QCS = MAPZ.QCS
ZS = (0.1, 100.0)
SEED0 = MAPZ.SEED0
VAL_SEEDS = MAPZ.VAL_SEEDS
SEEDS = (SEED0,) + VAL_SEEDS
RULE = B.PRIMARY_RULE                                            # track_012
assert MUS[0] == 0.10 and MUS[-1] == 2.0 and len(MUS) == 39 and len(QCS) == 16

# heaviest first: z = 0.1 laps take ~22 s against ~4 s at z = 100 (weight screen, LEDGER 13)
BLOCKS = [(z, mu) for z in ZS for mu in sorted(MUS, reverse=True)]
CLAIMS = "claims"


def block_name(z: float, mu: float) -> str:
    return f"z{z:g}_mu{mu:.2f}".replace(".", "p")


def jobs() -> list[dict]:
    return [dict(z=z, mu=mu, q_c=q, seed=s) for z in ZS for mu in MUS for q in QCS for s in SEEDS]


def claim(root: Path, name: str) -> bool:
    try:
        fd = os.open(root / CLAIMS / f"{name}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
    os.close(fd)
    return True


def stage_run(shard: str) -> None:
    i, n = (int(x) for x in shard.split("/"))
    root = OUTPUT_ROOT / EXPERIMENT
    if not (root / CLAIMS).is_dir():
        raise SystemExit(f"{root / CLAIMS} missing; chain.sh creates it once before the shards start")
    out = run_dir(EXPERIMENT, f"run_shard{i:02d}of{n:02d}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    cfg = dict(shard=shard, mus=list(MUS), qcs=list(QCS), zs=list(ZS), seeds=list(SEEDS),
               n_only_jitter=MAPZ.N_ONLY_JITTER, blocks_total=len(BLOCKS), rule=RULE,
               controller="formal/mpcc_mu_qc_map_z100/ctrl.py Z100Planner(mu, slack_l1=z)",
               fallback="ctrl.py fallback on the same z (mu 0.10, q_c 10)", slack_l2_all=0.001,
               n_bound=0.10, solver_profile="smooth", sqp_max_iter=200, q_l=1.0, terminal_ratio=2.0)
    record = manifest.start(out, EXPERIMENT, cfg)
    status, done, t0, mine = "failed", 0, time.monotonic(), []
    fallbacks: dict[float, object] = {}
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for z, mu in BLOCKS:
                if not claim(root, block_name(z, mu)):
                    continue
                mine.append(block_name(z, mu))
                controller = C.make_controller(mu, slack_l1=z)
                if z not in fallbacks:
                    fallbacks[z] = C.make_fallback(z)
                for q in QCS:
                    for s in SEEDS:
                        t = time.monotonic()
                        rec = dict(job=dict(z=z, mu=mu, q_c=q, seed=s),
                                   **C.drive(controller, fallbacks[z], q, s))
                        rec["wall_s"] = time.monotonic() - t
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        done += 1
                print(f"[{out.name}] block {block_name(z, mu)} done ({done} laps, "
                      f"{time.monotonic() - t0:.0f} s)", flush=True)
                del controller
        status = "finished"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done, blocks=mine,
                        seconds_per_job=(time.monotonic() - t0) / max(done, 1))


# section 11 seed-0 laps (same controller at z = 100), bitwise lap times
EARLIER_SEED0 = {(0.10, 10.0): 7.4590595048660076,
                 (2.0, 12.5893): 5.296303227066515,
                 (0.35, 1.0): 5.679319465195074}


def stage_reconcile() -> None:
    out = run_dir(EXPERIMENT, "reconcile")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    record = manifest.start(out, EXPERIMENT, dict(stage="reconcile", pairs=[list(k) for k in EARLIER_SEED0]))
    status, done, t0, results = "failed", 0, time.monotonic(), {}
    try:
        fallback = C.make_fallback(100.0)
        for (mu, q), earlier in EARLIER_SEED0.items():
            rec = C.drive(C.make_controller(mu, slack_l1=100.0), fallback, q, SEED0)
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

def load(root: Path) -> list[dict]:
    recs = []
    dirs = sorted(p for p in root.glob("run_shard*of*") if p.is_dir())
    if not dirs:
        raise SystemExit(f"no shards under {root}")
    for d in dirs:
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") != "finished":
            raise SystemExit(f"{d} has status {m.get('status')!r}")
        recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    key = lambda j: (j["z"], j["mu"], j["q_c"], j["seed"])  # noqa: E731
    if sorted(key(r["job"]) for r in recs) != sorted(key(j) for j in jobs()):
        raise SystemExit("job list incomplete or duplicated")
    return recs


def pair_table(recs: list[dict]) -> list[dict]:
    cells: dict[tuple, list] = {}
    for r in recs:
        j = r["job"]
        cells.setdefault((j["z"], j["mu"], j["q_c"]), []).append(r)
    rows = []
    for z in ZS:
        for mu in MUS:
            for q in QCS:
                laps = cells[(z, mu, q)]
                s0 = [r for r in laps if r["seed"] == SEED0][0]
                vs = [r for r in laps if r["seed"] != SEED0]
                ok = [r for r in vs if r[RULE]]
                lt = [r["lap_time_interp_s"] for r in ok]
                rows.append(dict(
                    z=z, mu=mu, q_c=q, seed0_track=s0[RULE], seed0_lap=s0["lap_time_interp_s"],
                    val_track=len(ok), val_lap_mean=float(np.mean(lt)) if lt else None,
                    val_lap_std=float(np.std(lt)) if lt else None,
                    val_exit_laps=sum(r["exit_012"] for r in vs), val_timeouts=sum(r["timeout"] for r in vs),
                    val_max_abs_n=max(r["max_abs_n"] for r in vs),
                    val_max_a_lat_node_inside=max((r["max_abs_a_lat_node"] for r in ok), default=None),
                    val_inside_laps_a_lat_node_over=sum(r["a_lat_node_over"] > 0 for r in ok),
                    val_failed_solves=sum(r["solver_failures"] for r in vs),
                    val_exit_s=sorted(round(r["exit_s"], 2) for r in vs if r["exit_s"] is not None)))
    return rows


def summary_for(rows: list[dict], z: float) -> dict:
    zr = [r for r in rows if r["z"] == z]
    n_val = len(VAL_SEEDS)
    safe = [r for r in zr if r["val_track"] == n_val]
    ceiling, contiguous = {}, set()
    for q in QCS:
        top = None
        for mu in MUS:
            r = next(x for x in zr if x["mu"] == mu and x["q_c"] == q)
            if r["val_track"] == n_val:
                top = mu
                contiguous.add((mu, q))
            else:
                break
        ceiling[f"{q:g}"] = top
    best = min(safe, key=lambda r: r["val_lap_mean"]) if safe else None
    return dict(
        z=z, pairs=len(zr), admissible=len(safe), contiguous=len(contiguous),
        isolated=len(safe) - len(contiguous), contiguous_ceiling_per_q_c=ceiling,
        not_admissible_zero_of_20=sum(r["val_track"] == 0 for r in zr),
        not_admissible_partial=sum(0 < r["val_track"] < n_val for r in zr),
        inside_val_laps=sum(r["val_track"] for r in zr), exit_laps=sum(r["val_exit_laps"] for r in zr),
        failed_solves_per_lap=sum(r["val_failed_solves"] for r in zr) / (len(zr) * n_val),
        inside_laps_a_lat_node_over=sum(r["val_inside_laps_a_lat_node_over"] for r in zr),
        fastest=None if best is None else dict((k, best[k]) for k in ("mu", "q_c", "val_lap_mean", "val_lap_std")),
        lap_range_admissible=None if not safe else [min(r["val_lap_mean"] for r in safe),
                                                    max(r["val_lap_mean"] for r in safe)])


SECTION11 = Path(__file__).resolve().parents[2] / "gce_results/thesis-vm/formal/mpcc_mu_qc_map_z100"


def reconcile_section11(recs: list[dict]) -> dict | None:
    """z = 100 laps on the mu values that section 11 also drove, against section 11's laps."""
    if not SECTION11.exists():
        return None
    old = {}
    for f in SECTION11.glob("*_shard*of*/laps.jsonl"):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                old[(round(r["job"]["mu"], 4), r["job"]["q_c"], r["job"]["seed"])] = (
                    r["lap_time_interp_s"], r["max_abs_n"], r["track_012"])
    shared = [r for r in recs if r["job"]["z"] == 100.0
              and (round(r["job"]["mu"], 4), r["job"]["q_c"], r["job"]["seed"]) in old]
    same = [old[(round(r["job"]["mu"], 4), r["job"]["q_c"], r["job"]["seed"])]
            == (r["lap_time_interp_s"], r["max_abs_n"], r["track_012"]) for r in shared]
    return dict(laps=len(shared), bitwise_equal=int(sum(same)))


COLUMNS = ["z", "mu", "q_c", "seed0_track", "seed0_lap", "val_track", "val_lap_mean", "val_lap_std",
           "val_exit_laps", "val_timeouts", "val_max_abs_n", "val_max_a_lat_node_inside",
           "val_inside_laps_a_lat_node_over", "val_failed_solves"]


def stage_aggregate(root: Path, out: Path) -> None:
    recs = load(root)
    assert all(r["alpha0"] == 0.0 for r in recs if r["seed"] != SEED0), "validation starts must have alpha = 0"
    rows = pair_table(recs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pairs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    rf = root / "reconcile" / "reconcile.json"
    summary = dict(reconcile=json.loads(rf.read_text()) if rf.exists() else None,
                   section11_overlap=reconcile_section11(recs),
                   per_z={f"{z:g}": summary_for(rows, z) for z in ZS})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("reconcile", "section11_overlap")}, indent=1))
    for z, s in summary["per_z"].items():
        print(z, {k: s[k] for k in ("admissible", "contiguous", "isolated", "not_admissible_zero_of_20",
                                    "not_admissible_partial", "fastest", "failed_solves_per_lap")})
    print(f"written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["reconcile", "run", "aggregate"])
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
        stage_run(a.shard)


if __name__ == "__main__":
    main()
