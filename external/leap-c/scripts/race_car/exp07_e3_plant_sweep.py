"""exp07 E3 -- what is the CEILING on cross-lap (per-vehicle) adaptation?

Before building an adaptive scheme, measure the prize. If every vehicle in a realistic
parameter spread wants roughly the same Q[0], then adapting Q[0] to the vehicle buys
nothing and E4 can be cancelled outright. If the optimal Q[0] moves a lot with the plant,
the gap between "each car uses its own best weight" and "all cars share one weight" is the
maximum an adaptive scheme could ever win -- a hard ceiling that any learned method must be
judged against.

Method:
  * 20 vehicles sampled once from a fixed seed and written to plants.csv, so every later
    experiment can reuse the SAME fleet and stay comparable. The box brackets the stage-2
    nominal plant (1, 1, 1) and the stage-4 mismatch plant (0.85, 1.30, 1.30) that the rest
    of exp07 already uses.
  * Each vehicle drives a constant-Q[0] sweep over 11 values.
  * Two aggregates, both in score (the reward the RL actually optimises):
        A = mean over cars of that car's OWN best score      (oracle per-car adaptation)
        B = max over Q0 of the mean score across cars        (best single shared constant)
    ceiling = A - B. Converted to seconds through the measured score-per-second slope, so
    it can be read against the 0.03 s / 0.10 s decision thresholds.

B deliberately includes crashed laps at their real (negative) score: a shared constant that
puts some of the fleet off the track has to pay for that, otherwise "one weight for
everyone" would be scored only on the cars it happens to suit.

CAVEAT carried from E1b: near the feasibility edge, lap outcome is not a smooth function of
Q[0] -- it is a sieve, and neighbouring values 1e-4 apart can differ by crash vs clean lap.
An 11-point grid therefore estimates each car's Q0* only up to that aliasing. The spread of
Q0* across the fleet is still meaningful; the exact per-car argmax is not.

Usage:
    python scripts/race_car/exp07_e3_plant_sweep.py
    python scripts/race_car/exp07_e3_plant_sweep.py --resume
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_LIB = f"{_ACADOS}/lib"
if _LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _LIB + (f":{_prev}" if _prev else "")
    os.execv(sys.executable, [sys.executable, *sys.argv])

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp07_e1_schedule_sweep as E  # noqa: E402
from exp07_e1_common import flag_reverse_laps  # noqa: E402
from sac_race_car_mixin import make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402
from leap_c.torch.rl.buffer import ReplayBuffer  # noqa: E402

N_PLANTS = 20
PLANT_SEED = 20260802
# Independent uniforms bracketing both plants exp07 already uses:
#   stage 2 nominal  (1.00, 1.00, 1.00)
#   stage 4 mismatch (0.85, 1.30, 1.30)
CM1_RANGE = (0.80, 1.20)
CR0_RANGE = (0.75, 1.35)
CR2_RANGE = (0.75, 1.35)
Q0_GRID = (0.08, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20)

OUT = Path("output/exp07_curvature_actor")
PLANTS_CSV = OUT / "plants.csv"
FIELDS = ["policy", "plant_id", "cm1", "cr0", "cr2", "Q0", "steps", "lap_time", "score",
          "clean", "violation", "max_abs_n", "n_margin", "qp_fail_rate", "frac_reverse",
          "v_min"]


def make_fleet() -> list[dict]:
    """Sample the fleet once, from a fixed seed, and persist it for later experiments."""
    if PLANTS_CSV.exists():
        with open(PLANTS_CSV, newline="") as fh:
            fleet = [{k: (int(v) if k == "plant_id" else float(v)) for k, v in row.items()}
                     for row in csv.DictReader(fh)]
        print(f"reusing fleet from {PLANTS_CSV} ({len(fleet)} vehicles)")
        return fleet
    rng = np.random.default_rng(PLANT_SEED)
    fleet = [{"plant_id": i,
              "cm1": float(rng.uniform(*CM1_RANGE)),
              "cr0": float(rng.uniform(*CR0_RANGE)),
              "cr2": float(rng.uniform(*CR2_RANGE))} for i in range(N_PLANTS)]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PLANTS_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["plant_id", "cm1", "cr0", "cr2"])
        w.writeheader()
        w.writerows(fleet)
    print(f"sampled {len(fleet)} vehicles (seed {PLANT_SEED}) -> {PLANTS_CSV}")
    return fleet


def load_prior(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as fh:
        for raw in csv.DictReader(fh):
            row = dict(raw)
            for k, v in raw.items():
                if v in ("", None):
                    continue
                if k in ("clean", "violation"):
                    row[k] = str(v).strip().lower() in ("true", "1")
                elif k not in ("policy",):
                    row[k] = float(v)
            out[row["policy"]] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    fleet = make_fleet()
    controller = create_controller("race_car_q0", default_controller_code_path())
    collate = ReplayBuffer(1, device="cpu", tensor_dtype=torch.float32).collate

    csv_path = OUT / "exp07_e3_plant_sweep.csv"
    prior = load_prior(csv_path) if args.resume else {}
    if prior:
        print(f"resuming: {len(prior)} laps already measured")
    fh = open(csv_path, "a" if prior else "w", newline="")
    writer = csv.DictWriter(fh, FIELDS)
    if not prior:
        writer.writeheader()
        fh.flush()

    print(f"fleet of {len(fleet)} x {len(Q0_GRID)} constant-Q0 laps = "
          f"{len(fleet) * len(Q0_GRID)} laps\n")
    rows: list[dict] = []
    t0 = time.time()
    for p in fleet:
        env = make_mismatched_env(cm1_scale=p["cm1"], cr0_scale=p["cr0"],
                                  cr2_scale=p["cr2"], max_steps=E.MAX_STEPS,
                                  reward=E.REWARD, random_seed=0,
                                  randomize_params=False, with_episode_stats=False)
        line = []
        for q in Q0_GRID:
            tag = f"plant{p['plant_id']:02d} Q0={q:.3f}"
            if tag in prior:
                rows.append(prior[tag])
                line.append("  .  ")
                continue
            r = E.rollout(controller, collate, env, lambda o, q=q: q)
            row = {
                "policy": tag, "plant_id": p["plant_id"], "cm1": p["cm1"],
                "cr0": p["cr0"], "cr2": p["cr2"], "Q0": q, "steps": r["steps"],
                "lap_time": r["lap_time"], "score": r["score"], "clean": r["clean"],
                "violation": r["violation"], "max_abs_n": r["max_abs_n"],
                "n_margin": r["n_margin"], "qp_fail_rate": r["qp_fail_rate"],
                "frac_reverse": r["frac_reverse"], "v_min": r["v_min"],
            }
            rows.append(row)
            writer.writerow(row)
            fh.flush()
            line.append(f"{r['lap_time']:5.2f}" if r["clean"] else "  X  ")
        print(f"plant {p['plant_id']:02d}  cm1={p['cm1']:.3f} cr0={p['cr0']:.3f} "
              f"cr2={p['cr2']:.3f} | " + " ".join(line))
    fh.close()

    # ------------------------------------------------------------------ aggregates
    flag_reverse_laps(rows)
    valid = lambda r: r["clean"] and not r["is_reverse"]  # noqa: E731
    fit_slope = 183.6  # score points per second, measured in E1 (score = -183.6*T + const)

    line = "=" * 92
    print("\n" + line)
    print("exp07 E3 verdict -- ceiling on per-vehicle (cross-lap) adaptation")
    print(line)

    per_car_best: dict[int, dict] = {}
    for p in fleet:
        cand = [r for r in rows if r["plant_id"] == p["plant_id"] and valid(r)]
        if cand:
            per_car_best[p["plant_id"]] = max(cand, key=lambda r: r["score"])
    n_dead = len(fleet) - len(per_car_best)
    print(f"  vehicles with at least one valid lap: {len(per_car_best)}/{len(fleet)}"
          + (f"  ({n_dead} never completed at any Q0)" if n_dead else ""))

    shared = {}
    for q in Q0_GRID:
        sc = [r["score"] for r in rows if r["Q0"] == q]
        shared[q] = float(np.mean(sc)) if sc else float("-inf")
    q_shared = max(shared, key=lambda q: shared[q])
    B = shared[q_shared]
    A = float(np.mean([r["score"] for r in per_car_best.values()]))

    print(f"\n  A = mean over cars of that car's OWN best score : {A:+8.1f}")
    print(f"  B = best SINGLE shared constant (Q0={q_shared:.3f})   : {B:+8.1f}")
    print(f"  adaptation ceiling  A - B = {A - B:+.1f} score = "
          f"{(A - B) / fit_slope:.3f} s per lap")

    q_stars = np.array([r["Q0"] for r in per_car_best.values()])
    if len(q_stars):
        vals, cnts = np.unique(q_stars, return_counts=True)
        print(f"\n  per-car optimal Q0*: min {q_stars.min():.3f}  max {q_stars.max():.3f}  "
              f"median {np.median(q_stars):.3f}  distinct {len(vals)}")
        print("  histogram: " + "  ".join(f"{v:.3f}x{c}" for v, c in zip(vals, cnts)))

    print("\n  --- decision ---")
    gain_s = (A - B) / fit_slope
    tight = len(q_stars) > 0 and (q_stars.max() - q_stars.min()) <= 0.02
    if gain_s < 0.03 and tight:
        print(f"  Q0* is essentially the same for every vehicle and the ceiling is "
              f"{gain_s:.3f} s < 0.03 s.")
        print("  => cross-lap adaptation is worthless on this fleet. CANCEL E4.")
    elif gain_s > 0.10:
        print(f"  Q0* spreads {q_stars.min():.3f}..{q_stars.max():.3f} and the ceiling is "
              f"{gain_s:.3f} s > 0.10 s.")
        print("  => cross-lap adaptation is worth building, and E4 now has a hard yardstick.")
    else:
        print(f"  Ceiling {gain_s:.3f} s falls between the 0.03 s and 0.10 s thresholds "
              f"(Q0* spread "
              f"{q_stars.min():.3f}..{q_stars.max():.3f}).")
        print("  => no clean verdict; the prize is real but small. Weigh it against E4's cost.")

    print(f"\n  ({len(rows)} laps, {time.time() - t0:.0f} s)  wrote {csv_path}")


if __name__ == "__main__":
    main()
