"""compare_exp03_vs_mpc.py -- exp03 (MPC+RL) vs a pure-MPC baseline, per stage.

Mirrors the old ``compare_exp01_vs_exp02.png`` figure, but for exp03: reads the
exp03 SAC-FOP run and a pure-MPC baseline run (default the current-weights /
reshaped-reward baseline ``output/exp02_mpc_reshaped_reward``) and plots, per
stage, end-of-training RL lap time & max|n| against the fixed-param MPC.

Both sides use the SAME current MPC weights (weakened Q[0]=0.03, +/-50% q-box)
and the SAME curriculum plant/seed, so this is an apples-to-apples "did learning
the cost weights beat the fixed-weight MPC?" comparison. (Pure MPC ignores the
reward for its trajectory, so its lap time/offset are reward-independent.)

Usage
-----
    python scripts/race_car/compare_exp03_vs_mpc.py \
        --rl-root output/exp03_sac_fop \
        --mpc-root output/exp02_mpc_reshaped_reward \
        --out output/compare_exp03_vs_exp02_reshaped.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp03_analyze import (  # noqa: E402
    N_EDGE,
    N_MAX,
    _completed,
    _load_traj_metrics,
    _load_val_summary,
)


def _stage_metrics(root: Path, stage: int) -> dict | None:
    sd = root / f"stage{stage}"
    vs = _load_val_summary(sd)
    traj, dt = _load_traj_metrics(sd)
    if not vs:
        return None
    tsteps = sorted(traj)
    first, last = vs[0], vs[-1]
    return dict(
        start_lap=first["length"] * dt,
        end_lap=last["length"] * dt,
        end_done=_completed(last),
        end_max_n=traj[tsteps[-1]]["max_abs_n"] if tsteps else float("nan"),
        end_mean_v=traj[tsteps[-1]]["mean_v"] if tsteps else float("nan"),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Compare exp03 (MPC+RL) vs pure-MPC baseline.")
    p.add_argument("--rl-root", type=Path, default=Path("output/exp03_sac_fop"))
    p.add_argument("--mpc-root", type=Path, default=Path("output/exp02_mpc_reshaped_reward"))
    p.add_argument("--out", type=Path, default=Path("output/compare_exp03_vs_exp02_reshaped.png"))
    args = p.parse_args()

    stages = list(range(1, 7))
    rl = {s: _stage_metrics(args.rl_root, s) for s in stages}
    mpc = {s: _stage_metrics(args.mpc_root, s) for s in stages}
    stages = [s for s in stages if rl[s] and mpc[s]]
    if not stages:
        print(f"[compare] no overlapping stages between {args.rl_root} and {args.mpc_root}")
        return

    x = np.arange(len(stages))
    w = 0.38
    mpc_lap = [mpc[s]["end_lap"] for s in stages]
    rl_lap = [rl[s]["end_lap"] for s in stages]
    mpc_n = [mpc[s]["end_max_n"] for s in stages]
    rl_n = [rl[s]["end_max_n"] for s in stages]

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("exp03 (MPC+RL) vs pure MPC -- same current weights & plant", fontweight="bold")

    # ---- lap time ----
    ax[0].bar(x - w / 2, mpc_lap, w, label="pure MPC", color="#B0B0B0")
    ax[0].bar(x + w / 2, rl_lap, w, label="MPC+RL (exp03, end)", color="#4C72B0")
    for i, s in enumerate(stages):
        d = rl_lap[i] - mpc_lap[i]
        ax[0].annotate(f"{d:+.2f}", (x[i], max(rl_lap[i], mpc_lap[i])),
                       textcoords="offset points", xytext=(0, 3), ha="center",
                       fontsize=8, color="#C44E52" if d > 0 else "#2A9D3A")
    ax[0].set(xticks=x, xlabel="stage", ylabel="lap time (s)",
              title="Lap time (lower better)  --  label = RL-MPC")
    ax[0].set_xticklabels(stages)
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=0.3, axis="y")

    # ---- max|n| ----
    ax[1].bar(x - w / 2, mpc_n, w, label="pure MPC", color="#B0B0B0")
    ax[1].bar(x + w / 2, rl_n, w, label="MPC+RL (exp03, end)", color="#C44E52")
    ax[1].axhline(N_EDGE, ls=":", color="black", lw=1, label=f"off-track {N_EDGE}")
    ax[1].axhline(N_MAX, ls="--", color="gray", lw=1, label=f"n_max {N_MAX}")
    ax[1].set(xticks=x, xlabel="stage", ylabel="end max|n| (m)", title="Peak lateral offset")
    ax[1].set_xticklabels(stages)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    plt.close(fig)

    print(f"[compare] wrote {args.out}")
    print(f"{'stage':>5} {'MPC lap':>8} {'RL lap':>8} {'Δ(RL-MPC)':>10} {'MPC|n|':>8} {'RL|n|':>8}")
    for i, s in enumerate(stages):
        print(f"{s:>5} {mpc_lap[i]:>8.3f} {rl_lap[i]:>8.3f} {rl_lap[i]-mpc_lap[i]:>+10.3f} "
              f"{mpc_n[i]:>8.4f} {rl_n[i]:>8.4f}")


if __name__ == "__main__":
    main()
