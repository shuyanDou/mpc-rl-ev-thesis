"""Train SAC-FOP on cartpole: the positive control of the thesis.

On cartpole, an MPC whose pole-angle reference (xref1, one global learnable parameter) is set
by a state-dependent policy is leap-c's own benchmark and is known to learn. The thesis uses
it to show that the training pipeline and the evaluation methods do find a real
state-dependent gain when one exists, so the race-car results cannot be put down to the
pipeline.

All settings are those of leap-c's scripts/run_sac_fop.py for
`--env cartpole --variant fop --with-val` (reconcile.py checks this field by field), i.e. the
settings of the 2026-07-23 laptop run output/cartpole_fop_200k_seed0. Two deliberate
differences, neither of which changes the training:
- ckpt_modus "all" instead of "best": the policy and critic are saved at every validation,
  so later evaluations are not limited to the checkpoint that scored best on the
  validation episodes.
- the replay buffer is not checkpointed, because a formal run is never resumed: a run whose
  output directory exists is refused, and a crashed run is started again from scratch.

    ALLOW_DIRTY=1 python -m formal.cartpole_control.train --seed 0 --steps 2000 --run-name smoke
    bash formal/cartpole_control/launch_seeds.sh 0 1 2 3 4
"""

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from formal.common import manifest
from formal.common.paths import run_dir
from leap_c.examples import create_controller, create_env
from leap_c.run import init_run
from leap_c.torch.rl.sac_fop import SacFopTrainer, SacFopTrainerConfig

EXPERIMENT = "cartpole_control"


@dataclass
class CartpoleRunConfig:
    """Same fields as leap-c's RunSacFopConfig, so config.yaml reads the same."""

    env: str = "cartpole"
    controller: str = "cartpole"
    trainer: SacFopTrainerConfig = field(default_factory=SacFopTrainerConfig)
    extractor: str = "identity"


def build_cfg(seed: int, train_steps: int = 200_000) -> CartpoleRunConfig:
    cfg = CartpoleRunConfig()
    t = cfg.trainer
    t.seed = seed
    t.train_steps = train_steps
    t.train_start = 0
    t.val_freq = 10_000
    t.val_num_rollouts = 20
    t.val_deterministic = True
    t.val_num_render_rollouts = 0
    t.val_render_mode = "rgb_array"
    t.val_report_score = "cum"
    t.ckpt_modus = "all"
    t.batch_size = 64
    t.buffer_size = 1_000_000
    t.gamma = 0.99
    t.tau = 0.005
    t.soft_update_freq = 1
    t.lr_q = 0.001
    t.lr_pi = 0.001
    t.lr_alpha = 0.001
    t.init_alpha = 0.02
    t.target_entropy = None
    t.entropy_reward_bonus = True
    t.num_critics = 2
    t.update_freq = 4

    t.log.verbose = True
    t.log.interval = 1_000
    t.log.window = 10_000
    t.log.csv_logger = True
    t.log.tensorboard_logger = True
    t.log.wandb_logger = False
    t.log.wandb_init_kwargs = {}

    t.critic_mlp.hidden_dims = (256, 256, 256)
    t.critic_mlp.activation = "relu"
    t.critic_mlp.weight_init = "orthogonal"

    # variant "fop": parameter noise, no entropy correction
    t.actor.noise = "param"
    t.actor.entropy_correction = False
    t.actor.extractor_name = cfg.extractor
    t.actor.distribution_name = "squashed_gaussian"
    t.actor.residual = False
    t.actor.mlp.hidden_dims = (256, 256, 256)
    t.actor.mlp.activation = "relu"
    t.actor.mlp.weight_init = "orthogonal"
    return cfg


class FormalSacFopTrainer(SacFopTrainer):
    def singleton_ckpt_modules(self) -> list[str]:
        return []  # no replay buffer on disk: formal runs are never resumed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=200_000, help="training steps")
    parser.add_argument("--run-name", default=None, help="default: seed<SEED>")
    parser.add_argument("--out", type=Path, default=None, help="override the output directory")
    args = parser.parse_args()

    out = args.out or run_dir(EXPERIMENT, args.run_name or f"seed{args.seed}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")

    cfg = build_cfg(args.seed, args.steps)
    record = manifest.start(out, EXPERIMENT, asdict(cfg), seed=args.seed)
    status = "failed"
    try:
        trainer = FormalSacFopTrainer(
            val_env=create_env(cfg.env, render_mode="rgb_array"),
            train_env=create_env(cfg.env),
            controller=create_controller(cfg.controller, None),
            output_path=out,
            device="cpu",
            dtype=torch.float32,
            cfg=cfg.trainer,
            extractor_cls=cfg.extractor,
        )
        init_run(trainer, cfg, out)
        trainer.run()
        status = "finished"
    finally:
        scores = getattr(getattr(locals().get("trainer"), "state", None), "scores", [])
        manifest.finish(
            out, record, status,
            val_scores=[float(s) for s in scores],
            final_val_score=float(scores[-1]) if scores else None,
            best_val_score=float(max(scores)) if scores else None,
        )


if __name__ == "__main__":
    main()
