"""exp07 step 1b -- where should the Q[0] box ceiling actually be?

exp06 capped the box at 0.17 because exp04's sweep showed Q[0]=0.17 completing a lap
(6.32 s) while 0.18 went off-track. Two things are wrong with that:

  * exp04 used the 14-param ``race_car`` controller. The RL runs use ``race_car_q0``.
    Verified 2026-07-27: the two are the same OCP -- at Q[0]=0.15 they return identical
    actions (<= 1e-7) at every tested state -- but at Q[0]=0.17 they disagree by up to 11
    in derD, and the disagreement occurs exactly at the states where one of them returns
    acados ``status 4`` (QP FAILURE). Two different code paths returning two different
    NON-CONVERGED iterates is not a meaningful lap time from either.

  * So "does the lap complete" is the wrong ceiling criterion. The right one is "does the
    QP still converge", because past that point the controller being tuned is no longer
    solving its own problem, and the RL actor would be handed a region of its box where
    the parameter-to-action map is numerical noise.

This sweeps Q[0] with the controller the RL actually uses and reports the per-step solver
status rate alongside lap time and track-limit margin, so the ceiling can be set on
convergence rather than on a single lucky lap.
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
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402
from leap_c.torch.rl.buffer import ReplayBuffer  # noqa: E402

DT, UNSCALE, MAX_STEPS = 0.02, 50.0, 2000
N_LIMIT = 0.17
REWARD = RaceCarRewardConfig(
    w_progress=120.0, w_time=186.0, w_bonus=30.0, w_violation=150.0,
    progress_forward_only=True,
)
PLANTS = {2: (1.0, 1.0, 1.0), 4: (0.85, 1.30, 1.30)}
GRID = [0.08, 0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18]
OUT = Path("output/exp07_curvature_actor")


def rollout(controller, collate, env, q0: float, seed: int = 0) -> dict:
    obs, _ = env.reset(seed=seed)
    p = torch.tensor([[np.sqrt(q0 * UNSCALE)]], dtype=torch.float32)
    ctx = None
    stats: list[int] = []
    rews: list[float] = []
    abs_n: list[float] = []
    terminated = truncated = False
    violated = False
    for _ in range(MAX_STEPS):
        ctx, action = controller(collate([obs]), p, ctx=ctx)
        stats.append(int(np.asarray(getattr(ctx, "status", 0)).reshape(-1)[0]))
        obs, r, terminated, truncated, info = env.step(action[0].detach().cpu().numpy())
        rews.append(float(r))
        abs_n.append(abs(float(obs[1])))
        violated |= bool(info.get("task", {}).get("violation", False))
        if terminated or truncated:
            break
    st = np.array(stats)
    return dict(
        Q0=q0, steps=len(rews), lap_time=len(rews) * DT, score=float(np.sum(rews)),
        completed=bool(terminated and not truncated), violation=violated,
        max_abs_n=float(max(abs_n)), n_margin=float(N_LIMIT - max(abs_n)),
        ok_rate=float((st == 0).mean()),
        qp_fail_rate=float((st == 4).mean()),
        other_fail_rate=float(((st != 0) & (st != 4)).mean()),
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

    print(f"stage {args.stage} plant (cm1={cm1} cr0={cr0} cr2={cr2}), controller race_car_q0\n")
    hdr = (f"{'Q0':>6} {'lap[s]':>7} {'steps':>6} {'score':>8} {'done':>6} {'viol':>6} "
           f"{'|n|max':>7} {'margin':>7} {'solve ok':>9} {'QP fail':>8} {'other':>7}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for q0 in GRID:
        r = rollout(controller, collate, env, q0)
        rows.append(r)
        print(f"{q0:>6.2f} {r['lap_time']:>7.2f} {r['steps']:>6} {r['score']:>8.1f} "
              f"{str(r['completed']):>6} {str(r['violation']):>6} {r['max_abs_n']:>7.4f} "
              f"{r['n_margin']:>7.4f} {100*r['ok_rate']:>8.1f}% {100*r['qp_fail_rate']:>7.1f}% "
              f"{100*r['other_fail_rate']:>6.1f}%")

    good = [r for r in rows if r["completed"] and not r["violation"] and r["ok_rate"] >= 0.80]
    print("\n--- ceiling recommendation ---")
    if good:
        top = max(good, key=lambda r: r["Q0"])
        fast = min(good, key=lambda r: r["steps"])
        print(f"  highest Q0 that completes AND keeps solve-ok >= 80%: {top['Q0']:.2f} "
              f"({top['lap_time']:.2f} s, ok {100*top['ok_rate']:.0f}%, margin {top['n_margin']:.4f} m)")
        print(f"  fastest such Q0                                   : {fast['Q0']:.2f} "
              f"({fast['lap_time']:.2f} s)")
    bad = [r for r in rows if r["qp_fail_rate"] > 0.05]
    if bad:
        print(f"  QP failure exceeds 5% from Q0 = {min(r['Q0'] for r in bad):.2f} upward "
              f"-- do NOT put the box ceiling there.")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"exp07_box_ceiling_stage{args.stage}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
