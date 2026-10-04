"""exp07 E2 -- how much BANDWIDTH does the cost weight actually need?

The MPC re-solves at 50 Hz and, in the SAC-FOP setup, the actor emits a fresh Q[0] at every
one of those steps. That is an expensive assumption: it forces the learned policy to live
inside the real-time control loop. If the weight only needs updating a few times per lap,
it can move to a slow outer loop -- cheaper to run, and far easier to certify.

E2 measures it directly: take a curvature schedule and apply a zero-order hold of K steps,
so the weight is recomputed only every K-th step and frozen in between. dt = 0.02 s, so
K = 20 is a 0.4 s hold. Sweeping K from 1 (the current design) to a whole lap traces out how
much the result depends on weight bandwidth.

The 0.4 s prediction: measured on LMS_Track, the 13 segments are 0.393 / 0.500 / 0.785 /
1.000 m long (mean 0.670 m), and the car covers its 10.71 m from grid to line in 6.38 s =
1.68 m/s. So a segment goes by in 0.23 s (shortest) to 0.60 s (longest), MEAN 0.40 s. A
weight updating slower than that cannot resolve the segment it is meant to react to. If the
knee sits there, the bandwidth requirement has a physical explanation rather than being a
free parameter.

Counter-hypothesis worth stating up front, because the result confirms it: the MPC's OWN
horizon is N=50 x T=1.0 s = 1 s = 1.68 m ~ 2.5 segments. The solver already sees the next
corner and plans the entry for it. If lookahead is the horizon's job, the weight only has to
carry a slow "how aggressive overall" signal and no knee should appear at all.

Two schedules are swept, because the answer must not be an artefact of one operating point:

  * E1's best schedule (q_straight 0.25, q_corner 0.16). Fastest thing E1 found, but it runs
    1.4 mm from the track limit, so it is the FRAGILE probe.
  * The in-box schedule (q_straight 0.17, q_corner 0.13, lead 0.20 m) from
    exp07_schedule_baseline. Slower, but with real margin -- the ROBUST probe. This is the
    one the conclusion should rest on, since E1 found no reliable gain for the aggressive
    region in the first place.

Reading the result:
    knee near 0.4 s      -> weight bandwidth is set by segment length / speed; physical story.
    flat out to one lap  -> the weight can live in a slow loop, decoupled from the 50 Hz MPC.
    fragile probe breaks, robust probe flat -> bandwidth only matters at the edge, which is
                            itself the engineering answer: stay off the edge and go slow.

Usage:
    python scripts/race_car/exp07_e2_khold.py
    python scripts/race_car/exp07_e2_khold.py --stage 4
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

DT = E.DT
K_GRID = (1, 5, 10, 20, 25, 50, 100, E.MAX_STEPS)  # last = "hold for the whole lap"
PROBES = {
    # name: (q_straight, q_corner, lead)
    "E1 best (0.25/0.16)": (0.25, 0.16, 0.00),
    "in-box (0.17/0.13)": (0.17, 0.13, 0.20),
}
SEGMENT_S = 0.4  # the predicted knee [s]: shortest segment / lap speed
OUT = Path("output/exp07_curvature_actor")
FIELDS = ["probe", "q_straight", "q_corner", "lead", "K", "hold_s", "steps", "lap_time",
          "score", "clean", "violation", "max_abs_n", "n_margin", "q0_mean", "q0_updates",
          "qp_fail_rate", "frac_reverse", "v_min"]


def zoh(schedule, K: int):
    """Wrap a state->Q[0] map in a K-step zero-order hold.

    The held value is recomputed on steps 0, K, 2K, ... and frozen in between, which is
    exactly what a weight-setting outer loop running at 1/(K*dt) Hz would deliver.
    """
    state = {"i": 0, "q": None}

    def held(obs):
        if state["i"] % K == 0:
            state["q"] = schedule(obs)
        state["i"] += 1
        return state["q"]

    return held, state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, default=2, choices=[2, 4])
    args = ap.parse_args()

    cm1, cr0, cr2 = E.PLANTS[args.stage]
    env = make_mismatched_env(cm1_scale=cm1, cr0_scale=cr0, cr2_scale=cr2,
                              max_steps=E.MAX_STEPS, reward=E.REWARD, random_seed=0,
                              with_episode_stats=False)
    controller = create_controller("race_car_q0", default_controller_code_path())
    collate = ReplayBuffer(1, device="cpu", tensor_dtype=torch.float32).collate

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"exp07_e2_khold_stage{args.stage}.csv"
    fh = open(csv_path, "w", newline="")
    writer = csv.DictWriter(fh, FIELDS)
    writer.writeheader()

    print(f"stage {args.stage} plant, reward 120/186/30/150, dt={DT} s")
    print(f"predicted knee: {SEGMENT_S} s = K {int(round(SEGMENT_S / DT))}\n")

    rows: list[dict] = []
    t0 = time.time()
    for name, (q_str, q_cor, lead) in PROBES.items():
        print(f"--- {name}:  q_straight={q_str}  q_corner={q_cor}  lead={lead} m ---")
        hdr = (f"{'K':>6}{'hold[s]':>9}{'lap[s]':>8}{'score':>9}{'clean':>7}"
               f"{'|n|marg':>9}{'updates':>9}{'QPfail':>8}{'rev%':>6}")
        print(hdr)
        print("-" * len(hdr))
        for K in K_GRID:
            sched = lambda o, a=q_str, b=q_cor, c=lead: E.q0_schedule(float(o[0]), a, b, c)
            held, state = zoh(sched, K)
            r = E.rollout(controller, collate, env, held)
            n_upd = int(np.ceil(r["steps"] / K))
            label = "lap" if K >= E.MAX_STEPS else str(K)
            rows.append({
                "probe": name, "q_straight": q_str, "q_corner": q_cor, "lead": lead,
                "K": K, "hold_s": K * DT, "steps": r["steps"], "lap_time": r["lap_time"],
                "score": r["score"], "clean": r["clean"], "violation": r["violation"],
                "max_abs_n": r["max_abs_n"], "n_margin": r["n_margin"],
                "q0_mean": r["q0_mean"], "q0_updates": n_upd,
                "qp_fail_rate": r["qp_fail_rate"], "frac_reverse": r["frac_reverse"],
                "v_min": r["v_min"],
            })
            writer.writerow(rows[-1])
            fh.flush()
            print(f"{label:>6}{K * DT:>9.2f}{r['lap_time']:>8.2f}{r['score']:>9.1f}"
                  f"{str(r['clean']):>7}{r['n_margin']:>9.4f}{n_upd:>9}"
                  f"{100 * r['qp_fail_rate']:>7.1f}%{100 * r['frac_reverse']:>5.0f}%")
        print()

    flag_reverse_laps(rows)
    valid = lambda r: r["clean"] and not r["is_reverse"]  # noqa: E731

    line = "=" * 88
    print(line)
    print(f"exp07 E2 verdict -- weight bandwidth, stage {args.stage}")
    print(line)
    for name in PROBES:
        blk = [r for r in rows if r["probe"] == name]
        good = [r for r in blk if valid(r)]
        base = next((r for r in blk if r["K"] == 1), None)
        print(f"\n  {name}: {len(good)}/{len(blk)} hold lengths still produce a valid lap")
        if base is None or not valid(base):
            print("    K=1 itself is not a valid lap -- nothing to degrade from.")
            continue
        print(f"    K=1 reference: {base['lap_time']:.2f} s, score {base['score']:+.1f}")
        # the knee = the shortest hold at which the lap stops matching K=1 by >1 step
        step_pts = 183.6 * DT
        knee = None
        for r in sorted(good, key=lambda r: r["K"]):
            if r["K"] == 1:
                continue
            if abs(r["score"] - base["score"]) > step_pts:
                knee = r
                break
        broke = [r for r in sorted(blk, key=lambda r: r["K"]) if not valid(r)]
        for r in sorted(blk, key=lambda r: r["K"]):
            lbl = "lap" if r["K"] >= E.MAX_STEPS else f"K={r['K']}"
            state = "ok" if valid(r) else ("REVERSE" if r["is_reverse"] else "DNF")
            d = r["score"] - base["score"] if valid(r) else float("nan")
            print(f"    {lbl:<8} hold {r['hold_s']:>5.2f} s  {r['lap_time']:>5.2f} s  "
                  f"{r['score']:>8.1f}  ({d:+6.1f} vs K=1)  {state}")
        if knee is not None:
            print(f"    -> first hold that costs more than one step: {knee['hold_s']:.2f} s "
                  f"(K={knee['K']}); predicted {SEGMENT_S} s")
        elif broke:
            print(f"    -> score flat until the lap breaks outright at hold "
                  f"{broke[0]['hold_s']:.2f} s (K={broke[0]['K']})")
        else:
            print("    -> FLAT all the way to a whole-lap hold: this weight needs no "
                  "bandwidth at all.")

    fh.close()
    print(f"\nwrote {csv_path}  ({len(rows)} laps, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
