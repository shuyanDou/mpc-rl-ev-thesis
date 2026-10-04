"""exp06_results.py -- the MPC+RL vs pure-MPC verdict table for exp06.

Answers one question per stage: **did the learned state-dependent Q[0] produce a
validation lap faster than the fixed-parameter MPC, cleanly?**

"Cleanly" is not optional. A lap only counts if it finished (``terminated=1``), stayed on
track (``violation=0``) and drove forwards (``reversing=0``) -- exp05 found that its
highest-*scoring* validation was its slowest lap, driven 17.7% in reverse, so score is not
a safe ranking key and neither is lap time on its own.

Per-stage baselines come from ``output/exp02_mpc_baseline/`` (fixed-parameter MPC through
the same curriculum plants). Pure-MPC lap time is REWARD-INDEPENDENT -- the MPC does not
optimize the env reward -- so exp02's numbers remain the correct reference even though
exp06 changed the reward weights. Only lap time transfers; ``score`` does NOT (different
reward => different scale by construction).

Note ``exp05_analyze.py --root <run_dir>`` still works for the deep per-stage plots
(critic q, alpha, |n| margins). It is not used here because it hardcodes a single 6.54 s
reference line, which is wrong for stage 4 (mismatch plant, 6.74 s).

Examples
--------
    # both runs, all stages
    python scripts/race_car/exp06_results.py

    # one run
    python scripts/race_car/exp06_results.py --run run40k_g0.98_tau0.02
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

DT = 0.02  # env step [s]
DEFAULT_ROOT = Path("output/exp06_sac_fop_less_learnable_param")
EXP02_ROOT = Path("output/exp02_mpc_baseline")

# exp04's best FIXED Q[0]=0.134. A state-dependent Q[0] can in principle beat this, which
# is why it is a floor on what is achievable rather than a ceiling.
MPC_BEST_FIXED_S = 6.44

# Stage 1's `progress` reward has a speed-INVARIANT undiscounted return (fixed 10.71 m
# track => ~430 for any completed lap), so it cannot demonstrate a lap-time gain and
# `ckpt_modus="best"` selects on noise. Stage 3 is the deliberate sparse-reward control.
STAGE_CAVEAT = {
    1: "wiring check only -- reward is speed-invariant, cannot show a lap gain",
    3: "expected to fail -- sparse lap_time reward is the deliberate control",
}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def mpc_baseline(stage: int) -> float | None:
    """Pure-MPC lap time [s] for a stage, read from exp02's own logs (not hardcoded)."""
    rows = read_csv(EXP02_ROOT / f"stage{stage}" / "val_log.csv")
    clean = [r for r in rows if float(r["terminated"]) == 1.0 and float(r["violation"]) == 0.0]
    if not clean:
        return None
    # The MPC does not learn, so every validation is the same lap; take the last.
    return float(clean[-1]["length"]) * DT


def clean_laps(rows: list[dict]) -> list[tuple[int, float]]:
    """(step, lap_time) for validations that finished, stayed on track and drove forwards."""
    out = []
    for r in rows:
        if float(r["terminated"]) != 1.0 or float(r["violation"]) != 0.0:
            continue
        # `reversing` is absent in pre-exp05 logs; treat missing as 0.
        if float(r.get("reversing") or 0.0) > 0.0:
            continue
        out.append((int(float(r["timestamp"])), float(r["length"]) * DT))
    return out


def final_alpha(stage_dir: Path) -> float | None:
    rows = read_csv(stage_dir / "loss_log.csv")
    return float(rows[-1]["alpha"]) if rows else None


def report_stage(run_dir: Path, stage: int) -> dict | None:
    stage_dir = run_dir / f"stage{stage}"
    rows = read_csv(stage_dir / "val_log.csv")
    if not rows:
        return None

    base = mpc_baseline(stage)
    laps = clean_laps(rows)
    dirty = len(rows) - len(laps)

    best_step, best_lap = min(laps, key=lambda t: t[1]) if laps else (None, None)
    # Exclude step 0: the untrained actor's random Q[0] draw is NOT an RL result.
    trained = [(s, t) for s, t in laps if s > 0]
    tr_step, tr_lap = min(trained, key=lambda t: t[1]) if trained else (None, None)
    step0 = next((t for s, t in laps if s == 0), None)

    # The MEAN over trained validations is the honest statistic, not the min. Lap time is
    # quantized to whole env steps (DT), the RL validations scatter by several steps, and the
    # pure-MPC baseline is deterministic (it does not learn -- every exp02 validation is
    # identical). Taking min-of-N noisy draws against a noise-free constant beats it by chance
    # roughly half the time with ZERO learning, so a "best lap" win is a selection artifact
    # unless it exceeds the run's own scatter.
    mean_lap = sum(t for _, t in trained) / len(trained) if trained else None
    spread = (max(t for _, t in trained) - min(t for _, t in trained)) if trained else 0.0
    # A difference is only meaningful if it clears both the metric's resolution and the
    # run's own validation scatter.
    noise_floor = max(DT, spread / 2.0)

    return {
        "stage": stage,
        "n_val": len(rows),
        "dirty": dirty,
        "baseline": base,
        "step0": step0,
        "best_step": best_step,
        "best_lap": best_lap,
        "trained_step": tr_step,
        "trained_lap": tr_lap,
        "mean_lap": mean_lap,
        "spread": spread,
        "noise_floor": noise_floor,
        "alpha": final_alpha(stage_dir),
        "beats_mpc": (
            base is not None
            and mean_lap is not None
            and (mean_lap - base) < -noise_floor
        ),
    }


def print_run(run_dir: Path, stages: list[int]) -> None:
    print(f"\n{'=' * 92}\n{run_dir}\n{'=' * 92}")
    header = (
        f"{'stg':>3} {'MPC':>7} {'step0':>7} {'RL mean':>8} {'RL best':>8} "
        f"{'d(mean)':>8} {'noise':>6} {'verdict':>10} {'alpha':>7} {'bad':>4}"
    )
    print(header)
    print("-" * len(header))

    verdicts = []
    for st in stages:
        r = report_stage(run_dir, st)
        if r is None:
            print(f"{st:>3}   (no val_log.csv yet)")
            continue

        base = r["baseline"]
        mean = r["mean_lap"]
        dmean = (mean - base) if (base is not None and mean is not None) else None

        if dmean is None:
            verdict = "-"
        elif r["beats_mpc"]:
            verdict = "RL WINS"
        elif abs(dmean) <= r["noise_floor"]:
            verdict = "tie/noise"
        else:
            verdict = "mpc"
        verdicts.append((st, verdict, dmean))

        def f(x, w=7, p=3):
            return f"{x:>{w}.{p}f}" if x is not None else f"{'-':>{w}}"

        print(
            f"{r['stage']:>3} {f(base)} {f(r['step0'])} {f(mean, 8)} {f(r['trained_lap'], 8)} "
            f"{f(dmean, 8)} {f(r['noise_floor'], 6, 2)} {verdict:>10} "
            f"{f(r['alpha'], 7, 4)} {r['dirty']:>4}"
        )
        # A "best lap" that beats MPC while the MEAN does not is the selection artifact the
        # mean statistic exists to catch. Say so explicitly rather than leaving it implied.
        if (
            base is not None
            and r["trained_lap"] is not None
            and r["trained_lap"] < base
            and not r["beats_mpc"]
        ):
            print(
                f"      ^ best lap ({r['trained_lap']:.3f}) beats MPC but the MEAN does not: "
                f"scatter {r['spread']:.3f} s vs quantum {DT:.2f} s -> selection artifact, NOT a win"
            )
        if st in STAGE_CAVEAT:
            print(f"      ^ {STAGE_CAVEAT[st]}")
        if r["alpha"] is not None and r["alpha"] > 0.3:
            print(f"      ^ WARNING alpha={r['alpha']:.3f} > 0.3 -- entropy cost may be eating")
            print("        the reward (exp05's failure mode). Fix: lr_alpha=None, init_alpha=0.05.")

    wins = [s for s, v, _ in verdicts if v == "RL WINS"]
    print()
    if wins:
        print(f"  => MPC+RL beat pure MPC on stage(s): {wins}")
        if set(wins) <= {1}:
            print("     BUT stage 1 alone proves nothing (speed-invariant reward). Need 2 or 4.")
        print(f"     (exp04 best FIXED Q[0] = {MPC_BEST_FIXED_S} s -- a floor, not a ceiling,")
        print("      since the actor emits a STATE-DEPENDENT Q[0] no fixed weight can match.)")
    else:
        print("  => No stage shows a clean RL lap faster than pure MPC.")
    print("  Columns: delta < 0 means faster than MPC. 'bad' = validations dropped as")
    print("  DNF / off-track / reversing. step0 is the UNTRAINED actor -- never an RL result.")


def main() -> None:
    p = argparse.ArgumentParser(
        description="MPC+RL vs pure-MPC verdict table for exp06.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--run", type=str, default=None, help="Single run subdir; default = all.")
    p.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4])
    args = p.parse_args()

    if args.run:
        runs = [args.root / args.run]
    else:
        runs = sorted(d for d in args.root.iterdir() if d.is_dir() and d.name.startswith("run"))

    if not runs:
        print(f"No run directories found under {args.root}")
        return

    for run_dir in runs:
        print_run(run_dir, args.stages)


if __name__ == "__main__":
    main()
