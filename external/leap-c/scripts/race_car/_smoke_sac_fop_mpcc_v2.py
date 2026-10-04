"""~20-minute SAC-FOP smoke run on the validated Frenet MPCC v2 baseline.

Purpose: prove the pipeline runs end to end and that the optimisation is
actually optimising, BEFORE committing to the 500k-step production run

    python scripts/race_car/run_sac_fop.py --controller race_car_mpcc_v2 \
        --variant fop --output-path output/race_car_mpcc_v2_sac_fop

Everything below matches that command's config except the run *length* and the
logging resolution:

    train_steps  500_000 -> 4_000     fits the ~20 min budget (1.25 s / update)
    train_start    5_000 ->   500     start learning early enough to see it
    val_freq      25_000 -> 1_000     5 validations instead of 20
    val rollouts       3 ->     2     and no video render
    buffer_size    1e6   -> 20_000    7 GB box; 4k steps never fill it anyway
    log.interval   1_000 ->   100     |  every CSV column is a moving average
    log.window    10_000 ->   200     |  over log.window steps -- 10k would
                                      |  flatten a 4k-step run into nothing
    max_steps      4_000 ->   600     a lap is ~370-450 steps; cap runaway episodes

Unchanged: batch_size 256, update_freq 4, gamma 0.995, lr 3e-4, init_alpha 0.05,
variant fop, seed 0, plant mismatch (cm1 0.85, cr0 1.30, cr2 1.30), reward mode
"progress" (w_progress=1, everything else 0).

Also measures a fixed-weight MPC reference in the *same* mismatched env first,
so the SAC validation score has something to be compared against.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sac_fop import create_cfg, run_sac_fop  # noqa: E402
from sac_race_car_mixin import make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402

CODE = Path("output/controller_code")


def fixed_weight_reference(cfg, controller: str, n_episodes: int = 3) -> dict:
    """Roll out the MPC with the *default* (unlearned) weights in the same env."""
    ctrl = create_controller(controller, CODE)
    lo, hi = ctrl.param_space.low, ctrl.param_space.high
    p = torch.as_tensor(((lo + hi) / 2)[None], dtype=torch.float32)
    env = make_mismatched_env(
        cm1_scale=cfg.cm1_scale, cr0_scale=cfg.cr0_scale, cr2_scale=cfg.cr2_scale,
        max_steps=cfg.max_steps, reward=cfg.reward, random_seed=cfg.random_seed,
    )
    eps = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        ctx, ret, steps, fails = None, 0.0, 0, 0
        term = trunc = False
        while not (term or trunc):
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            ctx, u0 = ctrl(o, p, ctx=ctx)
            fails += int((np.atleast_1d(ctx.status) != 0).sum())
            obs, r, term, trunc, info = env.step(u0.detach().numpy()[0])
            ret += float(r)
            steps += 1
        eps.append(dict(ret=ret, steps=steps, terminated=bool(term), solver_failures=fails))
        print(f"[ref] ep{ep}: return {ret:.3f}  steps {steps}  lap_done {bool(term)}  fails {fails}",
              flush=True)
    return dict(
        episodes=eps,
        mean_return=float(np.mean([e["ret"] for e in eps])),
        mean_steps=float(np.mean([e["steps"] for e in eps])),
        lap_success_rate=float(np.mean([e["terminated"] for e in eps])),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controller", default="race_car_mpcc_v2")
    ap.add_argument("--reward-mode", default="progress", choices=("progress", "lap_time", "hybrid"))
    ap.add_argument("--bonus", type=float, default=100.0, help="lap-completion bonus for lap_time")
    ap.add_argument("--output-path", type=Path, default=None)
    args = ap.parse_args()

    global OUT
    OUT = args.output_path or Path(f"output/{args.controller}_{args.reward_mode}_sac_fop_smoke")

    cfg = create_cfg(controller=args.controller, seed=0, variant="fop", ckpt_modus="best")
    if args.reward_mode == "lap_time":
        cfg.reward = RaceCarRewardConfig.lap_time(bonus=args.bonus)
    elif args.reward_mode == "hybrid":
        cfg.reward = RaceCarRewardConfig.hybrid()
    cfg.trainer.train_steps = 4_000
    cfg.trainer.train_start = 500
    cfg.trainer.val_freq = 1_000
    cfg.trainer.val_num_rollouts = 2
    cfg.trainer.val_num_render_rollouts = 0
    cfg.trainer.buffer_size = 20_000
    cfg.trainer.log.interval = 100
    cfg.trainer.log.window = 200
    cfg.max_steps = 600

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    print(f"=== config: controller={args.controller} reward={cfg.reward} ===", flush=True)
    print("=== fixed-weight MPC reference (same mismatched env) ===", flush=True)
    t0 = time.time()
    ref = fixed_weight_reference(cfg, args.controller)
    ref["wall_time_s"] = time.time() - t0
    (OUT / "fixed_weight_reference.json").write_text(json.dumps(ref, indent=2))
    print(f"[ref] mean return {ref['mean_return']:.3f} over {len(ref['episodes'])} episodes "
          f"({ref['wall_time_s']:.1f}s)\n", flush=True)

    print("=== SAC-FOP smoke training ===", flush=True)
    t0 = time.time()
    score = run_sac_fop(
        cfg=cfg, output_path=OUT, device=torch.device("cpu"), dtype=torch.float32,
        reuse_code_dir=CODE, with_val=True,
    )
    el = time.time() - t0
    print(f"\n[smoke] final score {score}  wall time {el/60:.1f} min "
          f"({el/cfg.trainer.train_steps*1000:.0f} ms/step)")
    (OUT / "smoke_timing.json").write_text(
        json.dumps(dict(wall_time_s=el, train_steps=cfg.trainer.train_steps, final_score=score), indent=2)
    )


if __name__ == "__main__":
    main()
