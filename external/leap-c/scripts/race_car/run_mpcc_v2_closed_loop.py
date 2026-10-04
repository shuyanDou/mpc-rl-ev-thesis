"""Run the isolated fixed-weight MPCC v2 development controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from leap_c.examples.race_car.env import RaceCarEnv, RaceCarEnvConfig
from leap_c.examples.race_car.mpcc_planner_v2 import (
    FrenetMpccPlannerV2,
    FrenetMpccPlannerV2Config,
)
from leap_c.examples.race_car.mpcc_cartesian_planner_v2 import (
    CartesianMpccPlannerV2,
    CartesianMpccPlannerV2Config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--progress-cost",
        choices=("stage_velocity_ls", "terminal_theta", "integral_vtheta"),
        default="integral_vtheta",
    )
    parser.add_argument("--nlp-solver", choices=("SQP", "SQP_RTI"), default="SQP_RTI")
    parser.add_argument("--no-shift-warm-start", action="store_true")
    parser.add_argument("--frame", choices=("frenet", "cartesian"), default="frenet")
    args = parser.parse_args()

    env = RaceCarEnv(cfg=RaceCarEnvConfig(max_steps=args.max_steps))
    if args.frame == "frenet":
        planner = FrenetMpccPlannerV2(
            cfg=FrenetMpccPlannerV2Config(
                progress_cost=args.progress_cost,
                nlp_solver=args.nlp_solver,
                shift_warm_start=not args.no_shift_warm_start,
            )
        )
    else:
        if args.progress_cost != "integral_vtheta":
            parser.error("Cartesian v2 currently uses the validated integral_vtheta cost")
        planner = CartesianMpccPlannerV2(
            cfg=CartesianMpccPlannerV2Config(
                nlp_solver=args.nlp_solver,
                shift_warm_start=not args.no_shift_warm_start,
            )
        )
    obs, _ = env.reset(seed=0)
    ctx = None
    states = [obs.copy()]
    actions = []
    statuses = []
    solver_failures = []

    for _ in range(args.max_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float64).unsqueeze(0)
        with torch.no_grad():
            ctx, u0, _x_plan, _u_plan, _value = planner(obs_t, ctx=ctx)
        action = u0[0].cpu().numpy().astype(np.float64)
        statuses.append(int(ctx.status.item()))
        if statuses[-1] != 0:
            stats = planner.diff_mpc.get_solver_stats(ctx)[0]
            solver_failures.append(
                {
                    "step": len(statuses) - 1,
                    "status": statuses[-1],
                    "sqp_iter": int(stats.get("sqp_iter", -1)),
                    "residuals": np.asarray(stats.get("residuals", [])).tolist(),
                }
            )
        actions.append(action.copy())
        obs, _reward, terminated, truncated, info = env.step(action)
        states.append(obs.copy())
        if terminated or truncated:
            break

    result = {
        "steps": len(actions),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "s_end": float(obs[0]),
        "nonzero_statuses": int(np.count_nonzero(statuses)),
        "status_values": sorted(set(statuses)),
        "solver_failures": solver_failures,
        "info": info,
    }
    print(result)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.output,
            states=np.asarray(states),
            actions=np.asarray(actions),
            statuses=np.asarray(statuses),
        )


if __name__ == "__main__":
    main()
