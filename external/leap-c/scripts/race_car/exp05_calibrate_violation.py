"""exp05_calibrate_violation.py -- measure how large ``w_violation`` must be.

Answers ONE question with data instead of a guess: **what does going off-track
actually cost the agent under exp05's hybrid reward, and how big must the explicit
``w_violation`` penalty be to make leaving the track worse than staying on it?**

Why this exists
---------------
exp05 stage 2 collapsed: the last 5/11 validations all drove off-track at ~2.5-3.0 s
(max|n| 0.176-0.186 vs the 0.17 line) while mean speed climbed 1.404 -> 1.492. Cause:
``w_violation`` was set to 0 on the argument that "the dense progress term IS the
guard rail -- leaving the track forfeits ~71 of discounted future progress reward".

**That argument was wrong.** Going off-track is a TRUNCATION, and the replay buffer
stores only ``is_terminated`` (sac_fop.py:171), so ``te=0`` and the critic target
``r + gamma*(1-te)*q_target`` keeps bootstrapping -- the critic never sees the
episode end and never sees any forfeit. The guard rail never existed. (Note
``w_violation`` itself works because it is applied to the REWARD, ``reward -=
rw.w_violation`` in env.py, so it lands in ``r`` and the critic learns it directly.)

Method
------
Run ONE deterministic pure-MPC lap (no RL; the same call path exp02/exp04 use) under
exp05's hybrid reward, capture the per-step reward, then compute for every possible
exit point k:

    V_complete(k) = sum_{t>=k} gamma^(t-k) * r_eff_t          (stay on, finish the lap)
    V_exit(k)     = r_eff_k - W                               (leave the track at k)

and solve for the smallest ``W`` that makes ``V_exit(k) < V_complete(k)`` at every k.
``r_eff = r_env - alpha*log_p`` is what the CRITIC optimizes: SAC bakes a per-step
entropy cost into the target (``q_target -= alpha*log_prob/entropy_norm``), and at
stage 2's measured ``alpha=0.1004``, ``log_p=10.5`` that cost is ~1.05/step -- enough
to flip the effective reward negative (measured: r_eff = -0.054). Both the reward-only
and the critic's-eye view are reported, because they differ in SIGN and that sign is
the whole story.

Usage
-----
    python scripts/race_car/exp05_calibrate_violation.py
    python scripts/race_car/exp05_calibrate_violation.py --alpha 0.1004 --log-p 10.5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_ACADOS_LIB = f"{_ACADOS}/lib"
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + (f":{_prev}" if _prev else "")
    os.execv(sys.executable, [sys.executable, *sys.argv])

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sac_race_car_mixin import make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402
from leap_c.torch.rl.buffer import ReplayBuffer  # noqa: E402

DT = 0.02
GAMMA = 0.98  # exp05's setting
# exp05 stage-2 hybrid preset (the one that collapsed), minus w_violation which is
# what we are solving for.
REWARD = RaceCarRewardConfig(
    w_progress=40.0, w_time=20.0, w_bonus=10.0, w_violation=0.0, progress_forward_only=True
)


def mpc_lap(alpha: float, log_p: float) -> dict:
    """One deterministic pure-MPC lap; returns per-step env reward + state traces."""
    device = torch.device("cpu")
    controller = create_controller("race_car", default_controller_code_path())
    collate = ReplayBuffer(1, device, torch.float32, controller.collate_fn_map).collate
    env = make_mismatched_env(
        cm1_scale=1.0, cr0_scale=1.0, cr2_scale=1.0,  # nominal plant (stage 1/2)
        max_steps=2000, random_seed=0, reward=REWARD, with_episode_stats=False,
    )
    obs, _ = env.reset(seed=0)
    param = torch.from_numpy(
        np.asarray(controller.default_param(collate([obs]))).reshape(-1).astype(np.float32)
    ).unsqueeze(0)

    ctx = None
    rewards, ns, vs = [], [], []
    terminated = truncated = False
    for _ in range(2000):
        ctx, action = controller(collate([obs]), param, ctx=ctx)
        obs, r, terminated, truncated, _ = env.step(action[0].detach().cpu().numpy())
        rewards.append(float(r))
        ns.append(abs(float(obs[1])))
        vs.append(float(obs[3]))
        if terminated or truncated:
            break
    return dict(
        r_env=np.array(rewards),
        max_abs_n=float(np.max(ns)),
        mean_v=float(np.mean(vs)),
        completed=bool(terminated and not truncated),
    )


def solve_w(r_eff: np.ndarray, gamma: float) -> tuple[float, int]:
    """Smallest W making 'exit at k' worse than 'stay and finish' for every k.

    V_complete(k) = sum_{t>=k} gamma^(t-k) r_eff_t   (tail value of staying on track)
    V_exit(k)     = r_eff_k - W
    Require V_exit(k) < V_complete(k) for all k  =>  W > max_k (r_eff_k - V_complete(k)).
    """
    n = len(r_eff)
    tail = np.zeros(n)
    acc = 0.0
    for k in range(n - 1, -1, -1):  # backward discounted accumulate
        acc = r_eff[k] + gamma * acc
        tail[k] = acc
    need = r_eff - tail
    k = int(np.argmax(need))
    return float(np.max(need)), k


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate w_violation from a pure-MPC lap.")
    p.add_argument("--alpha", type=float, default=0.1004, help="SAC alpha (stage2 measured).")
    p.add_argument("--log-p", type=float, default=10.5, help="Normalized log_p (stage2 measured).")
    p.add_argument("--gamma", type=float, default=GAMMA)
    a = p.parse_args()

    lap = mpc_lap(a.alpha, a.log_p)
    r_env = lap["r_env"]
    n = len(r_env)
    ent = a.alpha * a.log_p  # per-step entropy cost baked into the critic target
    r_eff = r_env - ent

    print("=" * 74)
    print("exp05 w_violation calibration -- deterministic pure-MPC lap, nominal plant")
    print("=" * 74)
    print(f"lap: {n} steps = {n * DT:.2f} s   completed={lap['completed']}   "
          f"max|n|={lap['max_abs_n']:.4f} (edge 0.17)   mean_v={lap['mean_v']:.3f}")
    print(f"reward: {REWARD}")
    print(f"gamma={a.gamma}   alpha={a.alpha}   log_p={a.log_p}   "
          f"-> per-step entropy cost alpha*log_p = {ent:.3f}")
    print()

    for label, r in (("REWARD ONLY (what env.py pays)", r_env),
                     ("CRITIC'S VIEW (r - alpha*log_p)", r_eff)):
        disc = float(sum(a.gamma**t * r[t] for t in range(n)))
        print(f"--- {label} ---")
        print(f"  mean per-step reward : {r.mean():+.4f}")
        print(f"  undiscounted return  : {r.sum():+.2f}")
        print(f"  discounted return    : {disc:+.2f}   (gamma={a.gamma})")
        W, k = solve_w(r, a.gamma)
        verdict = ("ANY W>0 deters" if W <= 0 else f"need W > {W:.2f}")
        print(f"  worst exit point k   : step {k} (s-progress {k * DT:.2f} s into the lap)")
        print(f"  => w_violation        : {verdict}")
        print()

    W_eff, k_eff = solve_w(r_eff, a.gamma)
    print("=" * 74)
    print("RECOMMENDATION")
    print("=" * 74)
    if W_eff <= 0:
        print(f"  Staying on track already beats exiting at every k by "
              f"{-W_eff:.2f} even with w_violation=0,")
        print("  so the collapse is NOT a value-ordering problem -- it is that the critic")
        print("  never SEES the exit (te=0 bootstrapping). A small explicit penalty is")
        print("  still needed to put the cost into `r` where the critic can learn it.")
    else:
        print(f"  w_violation must exceed {W_eff:.2f} for 'stay on track' to dominate at")
        print(f"  every exit point (worst case: exiting {k_eff * DT:.2f} s into the lap).")
        print(f"  Suggested: w_violation = {np.ceil(W_eff * 1.5):.0f}  (1.5x margin)")


if __name__ == "__main__":
    main()
