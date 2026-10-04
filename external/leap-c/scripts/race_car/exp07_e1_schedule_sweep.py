"""exp07 E1 -- can WITHIN-LAP variation of Q[0] beat the best CONSTANT Q[0]?

exp07_schedule_baseline.py answered "no", but it asked the question with one hand tied:
every schedule was clipped to the RL parameter box [0.01, 0.17], and the best constant
already sits at the top of that box (Q0=0.16 -> 6.38 s, score 131.5; Q0=0.17 leaves the
track). A schedule that can only move DOWN from the constant optimum cannot possibly win,
so "no gain from scheduling" was a statement about the box, not about scheduling.

E1 removes that confound. ``BOX_HI`` is opened to 0.60 **in this open-loop script only** --
the RL parameter box in acados_ocp.py is deliberately NOT touched. The question becomes:

    is there a q_straight far ABOVE the constant feasibility ceiling that a lap can only
    survive because the weight drops back to q_corner before the corner arrives?

If yes, within-lap variation buys something a constant provably cannot, and a
state-dependent learned Q[0] has a reason to exist. If no -- across a grid that explicitly
includes the infeasible-for-a-constant region -- then "no within-lap gain on this track"
is finally supported by evidence that looked in the only place a gain could hide.

Design
------
  * 2D grid q_straight x q_corner x lead = 6 x 5 x 3 = 90 schedule laps.
  * FIXED reference laps, including Q0 > 0.17, to locate the constant feasibility ceiling
    in this same harness rather than quoting exp04.
  * MATCHED-CONSTANT control: every schedule's own TIME-AVERAGE Q[0] is re-run as a
    constant. Without this a faster schedule proves nothing -- it could simply be running a
    higher mean weight. The schedule only earns the word "variation" if it beats its own
    mean. (De-duplicated across schedules, so this costs far fewer than 90 extra laps.)
  * Per-step acados status is recorded. Above Q0~0.17 the QP starts failing
    (exp07_box_ceiling.py), and a lap time produced by a non-converged iterate is not a lap
    time. Schedules whose solve health is poor are reported but excluded from the clean
    verdict.

Pre-registered decision rule (written before the numbers, per Shuyan's spec):
    ANY schedule completes clean with score > 131.5  -> within-lap variation has value; go
                                                        to E2; paper says the weight must
                                                        be state-dependent.
    ALL 90 lose to the best constant                 -> "no within-lap gain on this track",
                                                        and this time the evidence includes
                                                        schedules that break the constant's
                                                        feasibility ceiling.

Stage-2 nominal plant, exp06 reward (120ds - 186dt + 30B - 150V), deterministic rollouts,
so lap times and scores are directly comparable to the existing exp06/exp07 CSVs.

Usage:
    python scripts/race_car/exp07_e1_schedule_sweep.py
    python scripts/race_car/exp07_e1_schedule_sweep.py --stage 4
    python scripts/race_car/exp07_e1_schedule_sweep.py --no-matched-const   # sweep only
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
from sac_race_car_mixin import make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.examples.race_car.bicycle_model import DEFAULT_TRACK_FILE, get_track  # noqa: E402
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402
from leap_c.torch.rl.buffer import ReplayBuffer  # noqa: E402

from exp07_e1_common import REVERSE_RESIDUAL_TOL, flag_reverse_laps  # noqa: E402

DT = 0.02
UNSCALE = 50.0  # Q0 = q_diag_sqrt_0^2 / unscale
MAX_STEPS = 2000
N_LIMIT = 0.17  # |n| beyond this is a track-limit violation

# THE change that makes E1 a different experiment. The RL box ceiling stays 0.17 in
# acados_ocp.py; here the schedule is allowed above the constant feasibility ceiling.
BOX_LO, BOX_HI = 0.01, 0.60

STRAIGHT_KAPPA = 0.5  # |kappa| below this counts as straight (track is bang-bang 0 / +-4)

Q_STRAIGHT_GRID = (0.16, 0.20, 0.25, 0.30, 0.40, 0.50)
Q_CORNER_GRID = (0.08, 0.10, 0.12, 0.14, 0.16)
LEAD_GRID = (0.0, 0.2, 0.4)
FIXED_GRID = (0.10, 0.14, 0.15, 0.16, 0.17, 0.20, 0.25, 0.30, 0.40, 0.50)

# Reference from output/exp07_curvature_actor/exp07_box_ceiling_stage2.csv (same harness,
# same reward, same controller). Re-measured by this script's FIXED block; the pre-registered
# threshold is frozen at the value it had when the rule was written.
PREREG_CONST_SCORE = 131.5

# A lap assembled from non-converged QP iterates is not evidence. Schedules above this
# failure rate are reported but kept out of the clean verdict.
QP_FAIL_TOL = 0.05

REWARD = RaceCarRewardConfig(
    w_progress=120.0, w_time=186.0, w_bonus=30.0, w_violation=150.0,
    progress_forward_only=True,
)
PLANTS = {2: (1.0, 1.0, 1.0), 4: (0.85, 1.30, 1.30)}
OUT = Path("output/exp07_curvature_actor")

FIELDS = [
    "kind", "policy", "q_straight", "q_corner", "lead",
    "steps", "lap_time", "score", "completed", "violation", "clean",
    "max_abs_n", "n_margin", "q0_mean", "q0_min", "q0_max", "q0_std",
    "ok_rate", "qp_fail_rate", "other_fail_rate",
    # WHERE the lap ended. If the high-q_straight laps leave the track while still ON the
    # straight, the constant ceiling Q0~0.17 is a straight-line stability limit, not a
    # corner-entry limit -- and `lead` (which only shifts the corner transition) cannot
    # rescue them. That distinction is the difference between "scheduling was tried and
    # failed" and "scheduling never got the chance to matter".
    "s_end", "kappa_end", "ended_on_straight", "frac_straight",
    # The env terminates on s > pathlength WITHOUT checking heading, so a car that turns
    # around and covers the track backwards still books a "successful" lap and the +30
    # bonus. Measuring the reverse fraction directly is the only way to tell that apart
    # from a real lap -- see exp07_e1_common.py.
    "frac_reverse", "v_min",
    "match_q0", "match_lap_time", "match_score", "match_clean", "gain_vs_match",
]


def kappa_fn():
    """numpy kappa(s), wrapped over the lap so lookahead past the finish line works."""
    s, _, _, _, kap = get_track(DEFAULT_TRACK_FILE)
    pathlength = float(s[-1])
    s_ext = np.concatenate([s - pathlength, s, s + pathlength])
    k_ext = np.concatenate([kap, kap, kap])
    return lambda q: np.interp(np.asarray(q, dtype=float), s_ext, k_ext), pathlength


KAPPA, PATHLENGTH = kappa_fn()


def q0_schedule(s: float, q_straight: float, q_corner: float, lead: float) -> float:
    """Hand schedule: q_straight when the track `lead` metres ahead is straight."""
    return q_straight if abs(float(KAPPA(s + lead))) < STRAIGHT_KAPPA else q_corner


def rollout(controller, collate, env, q0_of_state, seed: int = 0) -> dict:
    """Closed loop where q0_of_state(obs) -> logical Q[0] for that step."""
    obs, _ = env.reset(seed=seed)
    ctx = None
    q0s: list[float] = []
    rews: list[float] = []
    abs_n: list[float] = []
    stats: list[int] = []
    s_seen: list[float] = []
    v_seen: list[float] = []
    terminated = truncated = False
    violated = False
    for _ in range(MAX_STEPS):
        s_seen.append(float(obs[0]))
        v_seen.append(float(obs[3]))
        q0 = float(np.clip(q0_of_state(obs), BOX_LO, BOX_HI))
        q0s.append(q0)
        p = torch.tensor([[np.sqrt(q0 * UNSCALE)]], dtype=torch.float32)
        ctx, action = controller(collate([obs]), p, ctx=ctx)
        stats.append(int(np.asarray(getattr(ctx, "status", 0)).reshape(-1)[0]))
        obs, r, terminated, truncated, info = env.step(action[0].detach().cpu().numpy())
        rews.append(float(r))
        abs_n.append(abs(float(obs[1])))
        violated |= bool(info.get("task", {}).get("violation", False))
        if terminated or truncated:
            break
    q = np.array(q0s)
    st = np.array(stats)
    completed = bool(terminated and not truncated)
    s_end = float(obs[0])
    kappa_end = float(KAPPA(s_end))
    s_arr = np.array(s_seen)
    return dict(
        steps=len(rews), lap_time=len(rews) * DT, score=float(np.sum(rews)),
        completed=completed, violation=violated,
        clean=bool(completed and not violated),
        max_abs_n=float(max(abs_n)), n_margin=float(N_LIMIT - max(abs_n)),
        q0_mean=float(q.mean()), q0_min=float(q.min()),
        q0_max=float(q.max()), q0_std=float(q.std()),
        ok_rate=float((st == 0).mean()),
        qp_fail_rate=float((st == 4).mean()),
        other_fail_rate=float(((st != 0) & (st != 4)).mean()),
        s_end=s_end, kappa_end=kappa_end,
        ended_on_straight=bool(abs(kappa_end) < STRAIGHT_KAPPA),
        frac_straight=float((np.abs(KAPPA(s_arr)) < STRAIGHT_KAPPA).mean()),
        frac_reverse=float((np.array(v_seen) < 0.0).mean()),
        v_min=float(np.min(v_seen)),
    )


def blank_row(kind: str, policy: str, r: dict, **extra) -> dict:
    row = {f: "" for f in FIELDS}
    row.update(kind=kind, policy=policy, **r, **extra)
    return row


def report(rows: list[dict], stage: int, *, has_match: bool) -> None:
    """Print the pre-registered verdict. Split out of main() so it can be recomputed from a
    finished CSV (--from-csv) without paying for 190 laps again."""
    # A "completed" lap may be a lap driven backwards -- the env never checks heading.
    # Classify before anything else, so no reverse lap can reach a verdict or a control.
    fit = flag_reverse_laps(rows)
    sched_rows = [r for r in rows if r["kind"] == "sched"]
    # EVERY constant-Q[0] policy measured anywhere in the run is a candidate baseline, not
    # just the FIXED grid. The matched-constant controls are constants too, and they sample
    # Q[0] far more finely -- the coarse FIXED grid stepped 0.17 -> 0.20 (both crash) and so
    # missed the surviving pocket at 0.1797-0.2055, one of which is the true optimum.
    # Comparing schedules against the coarse grid's winner would be scoring the experiment
    # against a baseline we already knew was not the best constant available.
    fixed_clean = [r for r in rows if r["kind"] in ("fixed", "const_match")
                   and r["clean"] and not r["is_reverse"]]
    best_fixed = max(fixed_clean, key=lambda r: r["score"]) if fixed_clean else None
    const_ceiling = max((r["q_straight"] for r in fixed_clean), default=float("nan"))

    line = "=" * 100
    print("\n" + line)
    print(f"exp07 E1 verdict -- stage {stage}, reward 120/186/30/150, "
          f"schedule box [{BOX_LO}, {BOX_HI}]")
    print(line)

    n_rev = sum(1 for r in rows if r["is_reverse"])
    if n_rev:
        print(f"  lap validity: a forward lap's score is affine in its time. Fitted "
              f"score = {fit['slope']:.1f}*T + {fit['intercept']:.1f}")
        print(f"  over {fit['n_inlier']} laps (residual sd {fit['resid_std']:.2f}); "
              f"{n_rev} lap(s) fall >{abs(REVERSE_RESIDUAL_TOL):.0f} below it.")
        print("  Those are REVERSE laps -- the car covered the track backwards, which the "
              "env still calls")
        print("  a completed lap. They are excluded from every count below.")
        for r in sorted((r for r in rows if r["is_reverse"]), key=lambda r: r["score"]):
            extra = (f", measured {100 * r['frac_reverse']:.0f}% of steps at v<0"
                     if r.get("frac_reverse") not in ("", None) else "")
            print(f"    {r['policy']:<40} {r['lap_time']:.2f} s  score {r['score']:+.1f}  "
                  f"(residual {r['score_residual']:+.0f}{extra})")
        print()

    # A cell where q_straight == q_corner is a CONSTANT wearing a schedule's name (the two
    # grids share the value 0.16). It has zero within-lap variation, so counting it as a
    # "schedule that beat the constant" would be counting the constant against itself.
    degenerate = [r for r in sched_rows if abs(r["q_straight"] - r["q_corner"]) < 1e-12]
    varying = [r for r in sched_rows if abs(r["q_straight"] - r["q_corner"]) >= 1e-12]
    clean = [r for r in varying if r["clean"] and not r["is_reverse"]]
    solver_ok = [r for r in clean if r["qp_fail_rate"] <= QP_FAIL_TOL]
    winners = [r for r in solver_ok if r["score"] > PREREG_CONST_SCORE]
    suspect = [r for r in clean if r["qp_fail_rate"] > QP_FAIL_TOL
               and r["score"] > PREREG_CONST_SCORE]
    # The bar that actually matters: the BEST constant measured, not the pre-registered
    # 131.5 that came off the coarse grid.
    true_bar = best_fixed["score"] if best_fixed is not None else PREREG_CONST_SCORE
    true_winners = [r for r in solver_ok if r["score"] > true_bar]

    print(f"  grid cells run                      : {len(sched_rows)}")
    if degenerate:
        print(f"  ... of which q_straight == q_corner : {len(degenerate)}  "
              f"(zero variation -- a CONSTANT, excluded from the verdict)")
    print(f"  genuine schedules                   : {len(varying)}")
    print(f"  completed clean (no violation)      : {len(clean)}")
    print(f"  PRE-REGISTERED RULE: clean AND score > {PREREG_CONST_SCORE:.1f} : "
          f"{len(winners) + len(suspect)}")
    print(f"  ... of which solver-healthy (QP fail <= {100 * QP_FAIL_TOL:.0f}%)  : {len(winners)}")
    if suspect:
        print(f"  ... of which QP-suspect (lap built from non-converged iterates): "
              f"{len(suspect)}  -- reported, not counted")
    if best_fixed is not None:
        print(f"  best constant ANYWHERE in this run  : Q0={best_fixed['q_straight']:.4f} -> "
              f"{best_fixed['lap_time']:.2f} s, score {best_fixed['score']:+.1f} "
              f"[{best_fixed['kind']}]")
        print(f"  vs that stronger bar, schedules that win: {len(true_winners)}")
        if best_fixed["score"] > PREREG_CONST_SCORE + 1:
            print(f"  NOTE: the pre-registered bar {PREREG_CONST_SCORE:.1f} was the coarse "
                  f"FIXED grid's winner (Q0=0.16). A finer")
            print(f"  sampling of CONSTANT Q[0] reaches {best_fixed['score']:+.1f}, so the "
                  f"pre-registered rule is measured")
            print("  against a baseline this run itself has already beaten with a constant. "
                  "The rule's")
            print("  verdict is reported below for the record, but the honest comparison is "
                  "the one above.")

    # Where the failures happen decides whether `lead` was ever in play. A schedule that
    # leaves the track ON THE STRAIGHT never reached the corner its q_corner was meant for.
    dnf = [r for r in varying if not r["clean"] and r["s_end"] != ""]
    if dnf:
        on_straight = [r for r in dnf if r["ended_on_straight"]]
        print(f"\n  DNF schedules: {len(dnf)}; "
              f"{len(on_straight)} left the track while still on a STRAIGHT "
              f"(median s_end {np.median([r['s_end'] for r in dnf]):.2f} m of "
              f"{PATHLENGTH:.2f} m).")
        if len(on_straight) > 0.8 * len(dnf):
            print("  => the constant ceiling is a STRAIGHT-LINE stability limit, not a "
                  "corner-entry limit.")
            print("     q_corner and lead never get exercised: the lap ends before the "
                  "corner. Raising Q[0]")
            print("     on the straight is not a free lunch that a corner-side drop can "
                  "pay for.")

    # A control that is itself a reverse lap cannot attribute anything: comparing a real lap
    # to a backwards one manufactures a ~1000-point "gain" out of the env's blind spot.
    rev_const = {round(r["q_straight"], 4) for r in rows
                 if r["kind"] == "const_match" and r["is_reverse"]}
    for r in sched_rows:
        r["match_reverse"] = (r.get("match_q0") not in ("", None)
                              and round(float(r["match_q0"]), 4) in rev_const)

    if clean:
        best = max(clean, key=lambda r: r["score"])
        print(f"\n  best genuine schedule : {best['policy']}")
        print(f"                          {best['lap_time']:.2f} s, score {best['score']:+.1f}, "
              f"Q0bar {best['q0_mean']:.3f}, |n|max {best['max_abs_n']:.4f}, "
              f"QP fail {100 * best['qp_fail_rate']:.1f}%")
        if best.get("match_score") not in ("", None):
            note = ""
            if round(float(best["match_q0"]), 4) in rev_const:
                note = "  (REVERSE lap -- not a usable control)"
            elif not best["match_clean"]:
                note = "  (CRASHES -- the constant cannot even survive the mean)"
            print(f"  its matched constant  : Q0={best['match_q0']:.4f} -> "
                  f"{best['match_lap_time']:.2f} s, score {best['match_score']:+.1f}{note}")
            if not note.startswith("  (REVERSE"):
                print(f"  attributable to VARIATION (schedule - its own mean): "
                      f"{best['gain_vs_match']:+.1f} score")

    print("\n  --- pre-registered decision ---")
    if winners:
        w = max(winners, key=lambda r: r["score"])
        attributable = [r for r in winners
                        if r.get("gain_vs_match") not in ("", None) and not r["match_reverse"]]
        beat_own_mean = [r for r in attributable if r["gain_vs_match"] > 0]
        n_void = len(winners) - len(attributable)
        print(f"  WITHIN-LAP VARIATION HAS VALUE: {len(winners)} schedule(s) clear the bar.")
        print(f"  best: {w['policy']}  {w['lap_time']:.2f} s  score {w['score']:+.1f} "
              f"(bar {PREREG_CONST_SCORE:.1f})")
        # HOW the schedule wins matters as much as that it wins. Buying lap time by running
        # closer to the track edge is a different claim from buying it for free, and only
        # the second one survives a plant it was not tuned on.
        best_margin = min(r["n_margin"] for r in winners)
        ref_margin = best_fixed["n_margin"] if best_fixed is not None else float("nan")
        print(f"  track-limit margin: winners get as close as {best_margin:.4f} m to the "
              f"limit; the best constant keeps {ref_margin:.4f} m.")
        if best_margin < 0.5 * ref_margin:
            print("  CAVEAT: the gain is bought by running nearer the edge, so it is a "
                  "NOMINAL-PLANT result.")
            print("  It must be re-run on the stage-4 mismatch plant before it can be "
                  "claimed as robust.")
        if has_match:
            print(f"  attribution: {len(beat_own_mean)} of {len(attributable)} beat their OWN "
                  f"time-average constant -> for those the gain")
            print("  is the VARIATION, not a higher mean. The rest win only because the mean "
                  "moved up.")
            if n_void:
                print(f"  ({n_void} winner(s) have no usable control -- their matched constant "
                      f"is itself a reverse lap.)")
            if not beat_own_mean:
                print("  WARNING: none beat its own mean. The gain is a mean effect; the honest "
                      "reading is 'the box ceiling was too low', not 'scheduling helps'.")
        step_pts = 183.6 * DT  # one simulation step, in score units, from the fitted line
        if true_winners:
            tw = max(true_winners, key=lambda r: r["score"])
            marg = tw["score"] - true_bar
            print(f"\n  AGAINST THE BEST CONSTANT ({true_bar:+.1f}): {len(true_winners)} "
                  f"schedule(s) still win, best by {marg:+.1f}")
            print(f"  = {marg / step_pts:.2f} of one simulation step "
                  f"({tw['lap_time']:.2f} s vs {best_fixed['lap_time']:.2f} s).")
            if marg < 2 * step_pts:
                print("  That is inside the 2-step floor this experiment declared in advance. "
                      "=> NO reliable")
                print("  within-lap gain. Do NOT claim a state-dependent weight is needed on "
                      "this evidence.")
            else:
                print("  => proceed to E2; the paper claims a state-dependent weight is needed.")
        else:
            print(f"\n  AGAINST THE BEST CONSTANT ({true_bar:+.1f}): NO schedule wins. The "
                  f"apparent gain was an")
            print("  artefact of the coarse baseline. => NO within-lap gain on this track.")
    else:
        print(f"  NO within-lap gain on this track. All {len(varying)} genuine schedules lose "
              f"to the best constant,")
        print(f"  and the grid explicitly included q_straight up to {max(Q_STRAIGHT_GRID):.2f} -- "
              f"well past the")
        print(f"  constant feasibility ceiling Q0={const_ceiling:.2f}. The claim 'no within-lap "
              f"gain' is now")
        print("  supported by evidence that looked where a gain could actually hide.")
    print(f"\n  quantum = 1 step = {DT} s; anything under 2 steps is not a result.")


def load_csv(path: Path) -> list[dict]:
    """Re-type a written CSV back into the dicts report() expects."""
    floats = {"q_straight", "q_corner", "lead", "steps", "lap_time", "score", "max_abs_n",
              "n_margin", "q0_mean", "q0_min", "q0_max", "q0_std", "ok_rate",
              "qp_fail_rate", "other_fail_rate", "s_end", "kappa_end", "frac_straight",
              "match_q0", "match_lap_time", "match_score", "gain_vs_match"}
    bools = {"completed", "violation", "clean", "ended_on_straight", "match_clean"}
    out = []
    with open(path, newline="") as fh:
        for raw in csv.DictReader(fh):
            row = dict(raw)
            for k, v in raw.items():
                if v == "" or v is None:
                    continue
                if k in floats:
                    row[k] = float(v)
                elif k in bools:
                    row[k] = str(v).strip().lower() in ("true", "1")
            out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, default=2, choices=[2, 4])
    ap.add_argument("--no-matched-const", action="store_true",
                    help="skip the time-average-Q0 control laps (sweep only)")
    ap.add_argument("--from-csv", type=Path, default=None,
                    help="recompute the verdict from a finished sweep CSV; runs no laps")
    ap.add_argument("--resume", action="store_true",
                    help="skip laps whose policy tag is already in the output CSV")
    args = ap.parse_args()

    if args.from_csv is not None:
        rows = load_csv(args.from_csv)
        report(rows, args.stage,
               has_match=any(r.get("match_score") not in ("", None) for r in rows))
        return

    # Every lap is appended and flushed as it finishes. The first version of this script
    # wrote the CSV only at the end, so a timeout during the 3-hour block C threw away 156
    # completed laps. Rollouts are deterministic, so a resumed run reproduces exactly what
    # an uninterrupted one would have produced.
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"exp07_e1_schedule_sweep_stage{args.stage}.csv"
    prior = load_csv(csv_path) if (args.resume and csv_path.exists()) else []
    done = {r["policy"]: r for r in prior}
    if prior:
        print(f"resuming from {csv_path}: {len(prior)} laps already measured\n")

    fh = open(csv_path, "a" if prior else "w", newline="")
    writer = csv.DictWriter(fh, FIELDS)
    if not prior:
        writer.writeheader()
        fh.flush()

    def emit(kind: str, tag: str, r: dict, **extra) -> dict:
        row = blank_row(kind, tag, r, **extra)
        writer.writerow(row)
        fh.flush()
        return row

    cm1, cr0, cr2 = PLANTS[args.stage]
    env = make_mismatched_env(
        cm1_scale=cm1, cr0_scale=cr0, cr2_scale=cr2, max_steps=MAX_STEPS,
        reward=REWARD, random_seed=0, with_episode_stats=False,
    )
    controller = create_controller("race_car_q0", default_controller_code_path())
    collate = ReplayBuffer(1, device="cpu", tensor_dtype=torch.float32).collate

    _, _, _, _, kap = get_track(DEFAULT_TRACK_FILE)
    print(f"track {DEFAULT_TRACK_FILE.name}: pathlength {PATHLENGTH:.3f} m, "
          f"kappa in [{kap.min():+.1f}, {kap.max():+.1f}], "
          f"{100 * (np.abs(kap) < STRAIGHT_KAPPA).mean():.0f}% straight")
    print(f"stage {args.stage} plant: cm1={cm1} cr0={cr0} cr2={cr2}")
    print(f"schedule clip box OPENED to [{BOX_LO}, {BOX_HI}] "
          f"(RL box in acados_ocp.py untouched at [0.01, 0.17])\n")

    rows: list[dict] = []
    t0 = time.time()

    # ------------------------------------------------------------------ A. FIXED Q[0]
    # Locates the constant feasibility ceiling in THIS harness, and gives the sweep its
    # own copy of the number the verdict is measured against.
    print("--- A. FIXED Q[0] (constant baseline + where a constant stops being feasible) ---")
    hdr = (f"{'policy':<22} {'lap[s]':>7} {'score':>8} {'clean':>6} {'|n|max':>7} "
           f"{'ok':>6} {'QPfail':>7}")
    print(hdr)
    print("-" * len(hdr))
    for q in FIXED_GRID:
        tag = f"FIXED Q0={q:.2f}"
        if tag in done:
            rows.append(done[tag])
            continue
        r = rollout(controller, collate, env, lambda o, q=q: q)
        rows.append(emit("fixed", tag, r, q_straight=q, q_corner=q, lead=0.0))
        print(f"{tag:<22} {r['lap_time']:>7.2f} {r['score']:>8.1f} {str(r['clean']):>6} "
              f"{r['max_abs_n']:>7.4f} {100 * r['ok_rate']:>5.0f}% {100 * r['qp_fail_rate']:>6.1f}%")

    fixed_clean = [row for row in rows if row["kind"] == "fixed" and row["clean"]]
    best_fixed = max(fixed_clean, key=lambda row: row["score"]) if fixed_clean else None
    const_ceiling = max((row["q_straight"] for row in fixed_clean), default=float("nan"))
    if best_fixed is not None:
        print(f"\n  best constant here : Q0={best_fixed['q_straight']:.2f} -> "
              f"{best_fixed['lap_time']:.2f} s, score {best_fixed['score']:+.1f}")
        print(f"  constant feasibility ceiling: Q0={const_ceiling:.2f} "
              f"(every larger constant in the grid crashes or DNFs)")
    print(f"  pre-registered bar to beat : score > {PREREG_CONST_SCORE:.1f}\n")

    # -------------------------------------------------- B. schedule sweep (the experiment)
    n_total = len(Q_STRAIGHT_GRID) * len(Q_CORNER_GRID) * len(LEAD_GRID)
    print(f"--- B. schedule sweep, {n_total} laps "
          f"({len(Q_STRAIGHT_GRID)} q_straight x {len(Q_CORNER_GRID)} q_corner "
          f"x {len(LEAD_GRID)} lead) ---")
    hdr = (f"{'policy':<38} {'lap[s]':>7} {'score':>8} {'clean':>6} {'|n|max':>7} "
           f"{'Q0bar':>6} {'ok':>6} {'QPfail':>7}")
    print(hdr)
    print("-" * len(hdr))
    sched_rows: list[dict] = []
    for lead in LEAD_GRID:
        for q_str in Q_STRAIGHT_GRID:
            for q_cor in Q_CORNER_GRID:
                tag = f"SCHED str={q_str:.2f} cor={q_cor:.2f} lead={lead:.2f}m"
                if tag in done:
                    rows.append(done[tag])
                    sched_rows.append(done[tag])
                    continue
                r = rollout(
                    controller, collate, env,
                    lambda o, a=q_str, b=q_cor, c=lead: q0_schedule(float(o[0]), a, b, c),
                )
                row = emit("sched", tag, r,
                           q_straight=q_str, q_corner=q_cor, lead=lead)
                rows.append(row)
                sched_rows.append(row)
                mark = "  <-- beats bar" if (r["clean"] and r["score"] > PREREG_CONST_SCORE) else ""
                print(f"{tag:<38} {r['lap_time']:>7.2f} {r['score']:>8.1f} "
                      f"{str(r['clean']):>6} {r['max_abs_n']:>7.4f} {r['q0_mean']:>6.3f} "
                      f"{100 * r['ok_rate']:>5.0f}% {100 * r['qp_fail_rate']:>6.1f}%{mark}")

    # ------------------------------------- C. matched-constant control (mean, not variation)
    # Every schedule is re-run as a CONSTANT at its own time-average Q[0]. A schedule that
    # beats the best constant but not its OWN mean is just running a bigger number, and the
    # word "scheduling" does not belong in the conclusion.
    if not args.no_matched_const:
        keys = sorted({round(row["q0_mean"], 4) for row in sched_rows})
        print(f"\n--- C. matched-constant control: {len(keys)} distinct time-average Q[0] "
              f"values across the {len(sched_rows)} schedules ---")
        hdr = f"{'policy':<22} {'lap[s]':>7} {'score':>8} {'clean':>6} {'|n|max':>7} {'QPfail':>7}"
        print(hdr)
        print("-" * len(hdr))
        cache: dict[float, dict] = {}
        for q in keys:
            tag = f"CONST-MATCH {q:.4f}"
            if tag in done:
                cache[q] = done[tag]
                rows.append(done[tag])
                continue
            r = rollout(controller, collate, env, lambda o, q=q: q)
            cache[q] = r
            rows.append(emit("const_match", tag, r,
                             q_straight=q, q_corner=q, lead=0.0))
            print(f"{tag:<22} {r['lap_time']:>7.2f} {r['score']:>8.1f} {str(r['clean']):>6} "
                  f"{r['max_abs_n']:>7.4f} {100 * r['qp_fail_rate']:>6.1f}%")
        for row in sched_rows:
            m = cache[round(row["q0_mean"], 4)]
            row.update(
                match_q0=round(row["q0_mean"], 4), match_lap_time=m["lap_time"],
                match_score=m["score"], match_clean=m["clean"],
                gain_vs_match=row["score"] - m["score"],
            )

    report(rows, args.stage, has_match=not args.no_matched_const)

    # Rewrite in full. The append stream above holds every lap but not the match_* columns,
    # which only exist once block C has run; this pass folds them in. Interrupting before
    # here still leaves every measured lap on disk for --resume.
    fh.close()
    with open(csv_path, "w", newline="") as out_fh:
        w = csv.DictWriter(out_fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {csv_path}  ({len(rows)} laps, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
