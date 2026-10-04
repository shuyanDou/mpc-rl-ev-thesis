"""exp07 step 1 -- what is the target RL actually has to beat?

exp06's runs were judged against the pure-MPC default Q[0]=0.1 (6.54 s nominal). That is
the wrong bar. Two stronger, cheaper baselines exist and neither needs any training:

  1. BEST FIXED Q[0] in the box. exp04's sweep says lap time falls monotonically in Q[0]
     up to the box ceiling 0.17 -> 6.32 s. Re-measured here in the same harness the RL
     runs use, so the number is directly comparable.

  2. HAND-DESIGNED CURVATURE SCHEDULE. Q[0] = q_straight where the track is straight and
     q_corner in the corners, read off the track's own kappa(s). This is the "just set the
     parameter from the known geometry" policy -- exactly the thing a learned
     state-dependent Q[0] must beat to be worth anything. Several lead/blend variants are
     tried because the useful version anticipates the corner instead of reacting to it.

Both run on the stage-2 nominal plant with the exp06 reward (120ds - 186dt + 30B - 150V),
so lap times AND scores are comparable to the RL validation rows.

The track (assets/LMS_Track.txt) has bang-bang curvature kappa in {0, +-4} over 13
segments, 25% of the length straight -- so "straight vs corner" is unambiguous here.

NOTE the schedule is applied to the SAME q0_only controller the RL uses, via the same
param vector, so the only difference from a learned policy is where the number comes from.

Usage:
    python scripts/race_car/exp07_schedule_baseline.py
    python scripts/race_car/exp07_schedule_baseline.py --stage 4   # mismatch plant
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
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

DT = 0.02
UNSCALE = 50.0  # Q0 = q_diag_sqrt_0^2 / unscale
MAX_STEPS = 2000
BOX_LO, BOX_HI = 0.01, 0.17
STRAIGHT_KAPPA = 0.5  # |kappa| below this counts as straight (track is bang-bang 0 / +-4)

REWARD = RaceCarRewardConfig(
    w_progress=120.0, w_time=186.0, w_bonus=30.0, w_violation=150.0,
    progress_forward_only=True,
)
PLANTS = {2: (1.0, 1.0, 1.0), 4: (0.85, 1.30, 1.30)}
OUT = Path("output/exp07_curvature_actor")


def kappa_fn():
    """numpy kappa(s), wrapped over the lap so lookahead past the finish line works."""
    s, _, _, _, kap = get_track(DEFAULT_TRACK_FILE)
    pathlength = float(s[-1])
    # tile one extra lap forward and one back, mirroring build_curvature_spline's intent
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
    terminated = truncated = False
    violated = False
    for _ in range(MAX_STEPS):
        q0 = float(np.clip(q0_of_state(obs), BOX_LO, BOX_HI))
        q0s.append(q0)
        p = torch.tensor([[np.sqrt(q0 * UNSCALE)]], dtype=torch.float32)
        ctx, action = controller(collate([obs]), p, ctx=ctx)
        obs, r, terminated, truncated, info = env.step(action[0].detach().cpu().numpy())
        rews.append(float(r))
        abs_n.append(abs(float(obs[1])))
        violated |= bool(info.get("task", {}).get("violation", False))
        if terminated or truncated:
            break
    q = np.array(q0s)
    return dict(
        steps=len(rews), lap_time=len(rews) * DT, score=float(np.sum(rews)),
        completed=bool(terminated and not truncated), violation=violated,
        max_abs_n=max(abs_n), q0_mean=float(q.mean()), q0_min=float(q.min()),
        q0_max=float(q.max()), q0_std=float(q.std()),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, default=2, choices=[2, 4])
    args = ap.parse_args()

    cm1, cr0, cr2 = PLANTS[args.stage]
    env = make_mismatched_env(
        cm1_scale=cm1, cr0_scale=cr0, cr2_scale=cr2, max_steps=MAX_STEPS,
        reward=REWARD, random_seed=0, with_episode_stats=False,
    )
    controller = create_controller("race_car_q0", default_controller_code_path())
    collate = ReplayBuffer(1, device="cpu", tensor_dtype=torch.float32).collate

    s_tr, _, _, _, kap = get_track(DEFAULT_TRACK_FILE)
    print(f"track {DEFAULT_TRACK_FILE.name}: pathlength {PATHLENGTH:.3f} m, "
          f"kappa in [{kap.min():+.1f}, {kap.max():+.1f}], "
          f"{100*(np.abs(kap) < STRAIGHT_KAPPA).mean():.0f}% straight")
    print(f"stage {args.stage} plant: cm1={cm1} cr0={cr0} cr2={cr2}\n")

    runs: list[tuple[str, dict]] = []

    # --- A. fixed Q[0] reference points ---
    for q in (0.10, 0.13, 0.15, 0.17):
        tag = f"FIXED Q0={q:.2f}"
        runs.append((tag, rollout(controller, collate, env, lambda o, q=q: q)))
        print(f"  {tag:<34} {runs[-1][1]['lap_time']:.2f} s  score {runs[-1][1]['score']:+7.1f}")

    # --- B. hand curvature schedules ---
    for q_str, q_cor, lead in (
        (0.17, 0.10, 0.00),   # the schedule Shuyan specified
        (0.17, 0.10, 0.20),
        (0.17, 0.10, 0.40),
        (0.17, 0.13, 0.20),
        (0.17, 0.06, 0.20),
        (0.15, 0.10, 0.20),
    ):
        tag = f"SCHED str={q_str:.2f} cor={q_cor:.2f} lead={lead:.2f}m"
        runs.append((tag, rollout(
            controller, collate, env,
            lambda o, a=q_str, b=q_cor, c=lead: q0_schedule(float(o[0]), a, b, c),
        )))
        print(f"  {tag:<34} {runs[-1][1]['lap_time']:.2f} s  score {runs[-1][1]['score']:+7.1f}")

    # --- report ---
    print("\n" + "=" * 108)
    print(f"exp07 step 1 -- baselines on the stage-{args.stage} plant, reward 120/186/30/150")
    print("=" * 108)
    hdr = (f"{'policy':<34} {'lap[s]':>7} {'steps':>6} {'score':>8} {'done':>5} "
           f"{'viol':>5} {'|n|max':>7} {'Q0 mean':>8} {'Q0 std':>7}")
    print(hdr)
    print("-" * len(hdr))
    for tag, r in runs:
        print(f"{tag:<34} {r['lap_time']:>7.2f} {r['steps']:>6} {r['score']:>8.1f} "
              f"{str(r['completed']):>5} {str(r['violation']):>5} {r['max_abs_n']:>7.4f} "
              f"{r['q0_mean']:>8.4f} {r['q0_std']:>7.4f}")

    ok = [(t, r) for t, r in runs if r["completed"] and not r["violation"]]
    best_fixed = min((r for t, r in ok if t.startswith("FIXED")), key=lambda r: r["steps"])
    sched = [(t, r) for t, r in ok if t.startswith("SCHED")]
    print("\n--- verdict ---")
    print(f"  best FIXED Q[0]      : {best_fixed['lap_time']:.2f} s  (score {best_fixed['score']:+.1f})")
    if sched:
        bt, br = min(sched, key=lambda tr: tr[1]["steps"])
        print(f"  best HAND SCHEDULE   : {br['lap_time']:.2f} s  (score {br['score']:+.1f})  [{bt}]")
        d = best_fixed["steps"] - br["steps"]
        print(f"  schedule vs best fixed: {d:+d} steps = {d*DT:+.2f} s "
              f"({'schedule wins' if d > 0 else 'no gain from scheduling' if d == 0 else 'schedule LOSES'})")
        print(f"\n  => the bar RL must beat is {min(best_fixed['lap_time'], br['lap_time']):.2f} s, "
              f"NOT the 6.54 s pure-MPC default.")
    print(f"\n  quantum = 1 step = {DT} s; anything under 2 steps is not a result.")

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"exp07_baselines_stage{args.stage}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["policy", *runs[0][1]])
        w.writeheader()
        for tag, r in runs:
            w.writerow({"policy": tag, **r})
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
