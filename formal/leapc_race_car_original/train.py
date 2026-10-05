"""leap-c's own race-car example, unchanged: SAC-FOP tunes 14 MPC cost weights on a mismatched car.

This is the example of leap-c PR #295 exactly as published (scripts/race_car/run_sac_fop.py with
`--seed SEED --with-val`, every other flag at its default). It answers one question: does the
original example, with its original settings and its full 500 000-step budget, learn anything?

    controller   race_car: Frenet tracking NMPC, N = 50, T = 1 s, SQP + HPIPM, 200 iterations max
    learnable    14 square-root cost weights, one value for the whole horizon:
                 q_diag_sqrt (6) + r_diag_sqrt (2) + q_e_diag_sqrt (6), box = default +-10 %
    plant        Cm1 x 0.85, Cr0 x 1.30, Cr2 x 1.30 (the MPC keeps the nominal model)
    reward       "progress" preset, episode at most 4000 steps of 0.02 s, fixed start
    SAC-FOP      variant fop, 500 000 steps, train_start 5000, batch 256, update every 4 steps,
                 buffer 1e6, gamma 0.995, tau 0.005, lr 3e-4 (q, pi, alpha), init_alpha 0.05,
                 two critics, 3 x 256 networks, identity extractor, non-residual actor
    validation   every 25 000 steps, 3 deterministic laps, 1 rendered (the formal run uses
                 --val-freq 5000 so that progress can be watched; Shuyan, 2026-10-05)

The configuration is built by the original script's own create_cfg() and CLI defaults, and the
trainer is the original RaceCarSacFopTrainer. Three deliberate differences, none of which changes
what is computed:
- ckpt_modus "all" instead of "best": the policy and critics are saved at every validation, so
  later evaluations are not limited to the checkpoint that scored best on 3 validation laps.
- the replay buffer is not checkpointed (formal runs are never resumed; with up to 500 000
  transitions each save would write several GB).
- the batch solver gets one thread per core (--threads); each MPC in a batch is solved
  independently, so the thread count changes only the speed. On the VM the acados template's
  batch-solve loop may also carry schedule(dynamic) (hard problems are spread over the
  threads instead of fixed chunks); this too changes only the speed, and the manifest records
  which loop was compiled (`acados_batch_solve_pragma`).

    ALLOW_DIRTY=1 python -m formal.leapc_race_car_original.train --seed 0 --steps 600 \
        --run-name smoke
    bash formal/launch.sh leapc_race_car_original seed0 56G -- \
        python -m formal.leapc_race_car_original.train --seed 0 --threads 32 --val-freq 5000
"""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from formal.common import manifest
from formal.common.paths import ACADOS_ROOT, LEAPC_ROOT, run_dir

sys.path.insert(0, str(LEAPC_ROOT / "scripts" / "race_car"))
import run_sac_fop as original  # noqa: E402  (scripts/race_car/run_sac_fop.py, PR #295)
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402

EXPERIMENT = "leapc_race_car_original"


def build_cfg(seed: int) -> original.RunSacFopRaceCarConfig:
    """What `run_sac_fop.py --seed SEED --with-val` builds, apart from ckpt_modus."""
    cfg = original.create_cfg("race_car", seed, "fop", ckpt_modus="all")
    # the script's CLI defaults, applied in the same order as its __main__ block
    cfg.cm1_scale, cfg.cr0_scale, cfg.cr2_scale = 0.85, 1.30, 1.30
    cfg.max_steps = 4000
    cfg.reward = RaceCarRewardConfig.progress()  # --reward-mode progress, no weight overrides
    cfg.random_seed = seed
    return cfg


def batch_solve_pragma() -> str:
    """The OpenMP line of the generated batch-solve loop (static unless the template was edited)."""
    template = (ACADOS_ROOT / "interfaces" / "acados_template" / "acados_template"
                / "c_templates_tera" / "acados_solver.in.c").read_text().splitlines()
    start = next(i for i, line in enumerate(template) if "_acados_batch_solve(" in line)
    return next(line.strip() for line in template[start:] if "#pragma omp" in line)


class FormalRaceCarSacFopTrainer(original.RaceCarSacFopTrainer):
    def singleton_ckpt_modules(self) -> list[str]:
        return []  # no replay buffer on disk: formal runs are never resumed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=None,
                        help="override train_steps (smoke tests only; default 500 000)")
    parser.add_argument("--val-freq", type=int, default=None,
                        help="override val_freq (default 25 000, the original). Validation runs "
                             "the deterministic policy on its own env, so it does not change training")
    parser.add_argument("--threads", type=int, default=os.cpu_count(),
                        help="batch-solver threads (speed only); default: all cores")
    parser.add_argument("--run-name", default=None, help="default: seed<SEED>")
    parser.add_argument("--out", type=Path, default=None, help="override the output directory")
    args = parser.parse_args()

    out = args.out or run_dir(EXPERIMENT, args.run_name or f"seed{args.seed}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")

    cfg = build_cfg(args.seed)
    if args.steps is not None:
        cfg.trainer.train_steps = args.steps
    if args.val_freq is not None:
        cfg.trainer.val_freq = args.val_freq
    record = manifest.start(out, EXPERIMENT, dict(
        run=asdict(cfg), batch_solver_threads=args.threads,
        acados_batch_solve_pragma=batch_solve_pragma()), seed=args.seed)
    status, trainer = "failed", None
    try:
        def make_env(render_mode=None):
            return original.make_mismatched_env(
                render_mode=render_mode, cm1_scale=cfg.cm1_scale, cr0_scale=cfg.cr0_scale,
                cr2_scale=cfg.cr2_scale, max_steps=cfg.max_steps, reward=cfg.reward,
                randomize_params=cfg.randomize_params, param_noise_scale=cfg.param_noise_scale,
                random_seed=cfg.random_seed, randomize_init_state=cfg.randomize_init_state,
                init_state_jitter=cfg.init_state_jitter,
            )

        trainer = FormalRaceCarSacFopTrainer(
            val_env=make_env(render_mode="rgb_array"),
            train_env=make_env(),
            controller=original.create_controller(
                cfg.controller, None, num_threads_batch_solver=args.threads),
            output_path=out,
            device="cpu",
            dtype=torch.float32,
            cfg=cfg.trainer,
            extractor_cls=cfg.extractor,
        )
        original.init_run(trainer, cfg, out)
        trainer.run()
        status = "finished"
    finally:
        scores = getattr(getattr(trainer, "state", None), "scores", [])
        manifest.finish(
            out, record, status,
            val_scores=[float(s) for s in scores],
            final_val_score=float(scores[-1]) if scores else None,
            best_val_score=float(max(scores)) if scores else None,
        )


if __name__ == "__main__":
    main()
