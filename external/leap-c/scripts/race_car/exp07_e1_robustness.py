"""exp07 E1b -- is the feasibility edge a threshold, or is it chaotic?

E1's matched-constant controls accidentally sampled CONSTANT Q[0] far more finely than its
own FIXED grid did, and the result was not a clean ceiling:

    Q0 = 0.1796 -> leaves the track at 2.42 s
    Q0 = 0.1797 -> completes in 6.32 s, score +140.5

A 1e-4 change in a cost weight flips crash into a lap that beats the pre-registered
baseline. If that is the rule rather than an isolated pair, then EVERY single-rollout
comparison in this region -- the "winning" schedules included -- is a lottery ticket, and
the right conclusion from E1 is "no reliable gain", not "scheduling works".

Three measurements, all deterministic, all on the stage-2 nominal plant with the exp06
reward, so they drop straight into the E1 table:

  A. FINE CONSTANT SWEEP. Q[0] on a uniform fine grid through the interesting band. Maps
     the survivable pockets and shows whether "feasible" is an interval or a sieve.

  B. BEST-SCHEDULE PERTURBATION. The E1 winner (q_straight 0.25, q_corner 0.16, lead 0)
     with each knob nudged by +-1% and +-2%, one at a time. If its 6.28 s lap survives only
     at the exact grid point, it was not a property of the schedule.

  C. BEST-CONSTANT PERTURBATION. The same treatment for the best constant (Q0 = 0.1858,
     6.28 s), so the schedule and the constant are judged by the same standard. Without
     this, "the schedule is fragile" would be an unfair charge -- the constant may be just
     as fragile, which is itself the finding.

Usage:
    python scripts/race_car/exp07_e1_robustness.py
    python scripts/race_car/exp07_e1_robustness.py --stage 4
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

# The band where constants stop behaving. Below 0.16 everything completes; above ~0.21
# nothing does. 0.0025 resolves the 0.1796/0.1797 flip an order of magnitude too coarsely on
# purpose -- if pockets survive even at this spacing, the sieve is wide, not a knife edge.
FINE_LO, FINE_HI, FINE_STEP = 0.1550, 0.2150, 0.0025
BEST_SCHED = (0.25, 0.16, 0.0)   # q_straight, q_corner, lead -- the E1 winner
BEST_CONST = 0.1858              # the best constant E1 measured anywhere
REL_DELTAS = (-0.02, -0.01, 0.0, 0.01, 0.02)

OUT = Path("output/exp07_curvature_actor")
FIELDS = ["block", "policy", "q_straight", "q_corner", "lead", "steps", "lap_time", "score",
          "clean", "violation", "max_abs_n", "n_margin", "q0_mean", "qp_fail_rate",
          "frac_reverse", "v_min"]


def row_of(block: str, policy: str, r: dict, q_str, q_cor, lead) -> dict:
    return {
        "block": block, "policy": policy, "q_straight": q_str, "q_corner": q_cor,
        "lead": lead, "steps": r["steps"], "lap_time": r["lap_time"], "score": r["score"],
        "clean": r["clean"], "violation": r["violation"], "max_abs_n": r["max_abs_n"],
        "n_margin": r["n_margin"], "q0_mean": r["q0_mean"],
        "qp_fail_rate": r["qp_fail_rate"], "frac_reverse": r["frac_reverse"],
        "v_min": r["v_min"],
    }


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
    run = lambda fn: E.rollout(controller, collate, env, fn)  # noqa: E731

    rows: list[dict] = []
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"exp07_e1_robustness_stage{args.stage}.csv"
    fh = open(csv_path, "w", newline="")
    writer = csv.DictWriter(fh, FIELDS)
    writer.writeheader()

    def emit(row):
        rows.append(row)
        writer.writerow(row)
        fh.flush()

    hdr = (f"{'policy':<34}{'lap[s]':>8}{'score':>9}{'clean':>7}{'|n|marg':>9}"
           f"{'QPfail':>8}{'rev%':>7}")

    # ------------------------------------------------- A. fine constant sweep
    grid = np.round(np.arange(FINE_LO, FINE_HI + 1e-9, FINE_STEP), 4)
    print(f"--- A. fine CONSTANT sweep: {len(grid)} values, "
          f"Q0 {FINE_LO}..{FINE_HI} step {FINE_STEP} ---")
    print(hdr)
    print("-" * len(hdr))
    for q in grid:
        q = float(q)
        r = run(lambda o, q=q: q)
        emit(row_of("fine_const", f"CONST {q:.4f}", r, q, q, 0.0))
        print(f"{f'CONST {q:.4f}':<34}{r['lap_time']:>8.2f}{r['score']:>9.1f}"
              f"{str(r['clean']):>7}{r['n_margin']:>9.4f}{100 * r['qp_fail_rate']:>7.1f}%"
              f"{100 * r['frac_reverse']:>6.0f}%")

    # ------------------------------------------- B. best schedule, perturbed
    qs0, qc0, lead0 = BEST_SCHED
    print(f"\n--- B. best SCHEDULE perturbed (q_straight={qs0}, q_corner={qc0}, "
          f"lead={lead0}) ---")
    print(hdr)
    print("-" * len(hdr))
    for knob in ("q_straight", "q_corner"):
        for d in REL_DELTAS:
            if d == 0.0 and knob == "q_corner":
                continue  # the nominal point is already run under q_straight
            qs = qs0 * (1 + d) if knob == "q_straight" else qs0
            qc = qc0 * (1 + d) if knob == "q_corner" else qc0
            tag = f"SCHED {knob[2:]:<8} {d:+.0%}"
            r = run(lambda o, a=qs, b=qc, c=lead0: E.q0_schedule(float(o[0]), a, b, c))
            emit(row_of("sched_perturb", tag, r, qs, qc, lead0))
            print(f"{tag:<34}{r['lap_time']:>8.2f}{r['score']:>9.1f}{str(r['clean']):>7}"
                  f"{r['n_margin']:>9.4f}{100 * r['qp_fail_rate']:>7.1f}%"
                  f"{100 * r['frac_reverse']:>6.0f}%")

    # ------------------------------------------- C. best constant, perturbed
    print(f"\n--- C. best CONSTANT perturbed (Q0={BEST_CONST}) ---")
    print(hdr)
    print("-" * len(hdr))
    for d in REL_DELTAS:
        q = BEST_CONST * (1 + d)
        tag = f"CONST best {d:+.0%}"
        r = run(lambda o, q=q: q)
        emit(row_of("const_perturb", tag, r, q, q, 0.0))
        print(f"{tag:<34}{r['lap_time']:>8.2f}{r['score']:>9.1f}{str(r['clean']):>7}"
              f"{r['n_margin']:>9.4f}{100 * r['qp_fail_rate']:>7.1f}%"
              f"{100 * r['frac_reverse']:>6.0f}%")

    # -------------------------------------------------------------- verdict
    flag_reverse_laps(rows)
    valid = lambda r: r["clean"] and not r["is_reverse"]  # noqa: E731
    line = "=" * 92
    print("\n" + line)
    print(f"exp07 E1b -- how sharp is the edge?  stage {args.stage}")
    print(line)

    fine = [r for r in rows if r["block"] == "fine_const"]
    ok = [r for r in fine if valid(r)]
    print(f"  fine constant sweep: {len(ok)}/{len(fine)} values produce a valid lap.")
    if ok and len(ok) < len(fine):
        # count sign flips along Q0 -- an interval flips once, a sieve flips many times
        seq = [valid(r) for r in fine]
        flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        print(f"  feasible/infeasible transitions along Q0: {flips}")
        print("  (an interval gives 1; anything more means the survivable set is a sieve, "
              "not a ceiling)")
        best = max(ok, key=lambda r: r["score"])
        print(f"  best constant on the fine grid: Q0={best['q_straight']:.4f} -> "
              f"{best['lap_time']:.2f} s, score {best['score']:+.1f}")

    for block, label, nominal in (("sched_perturb", "best SCHEDULE", None),
                                  ("const_perturb", "best CONSTANT", None)):
        blk = [r for r in rows if r["block"] == block]
        good = [r for r in blk if valid(r)]
        print(f"\n  {label} under +-1% / +-2% knob perturbation: "
              f"{len(good)}/{len(blk)} still produce a valid lap")
        if good:
            sc = [r["score"] for r in good]
            lp = [r["lap_time"] for r in good]
            print(f"    surviving score {min(sc):+.1f} .. {max(sc):+.1f}   "
                  f"lap {min(lp):.2f} .. {max(lp):.2f} s")
        for r in blk:
            state = ("ok" if valid(r) else ("REVERSE" if r["is_reverse"] else "DNF"))
            print(f"    {r['policy']:<28} {r['lap_time']:>6.2f} s  {r['score']:>8.1f}  {state}")

    fh.close()
    print(f"\nwrote {csv_path}  ({len(rows)} laps, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
