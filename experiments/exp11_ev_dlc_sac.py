"""Train pure SAC or residual SAC+MPC for the full-size EV DLC task.

The formal defaults implement the locked protocol: a 3x256 ReLU actor/critic,
batch size 256, learning rate 3e-4, nominal-plant training, and a three-stage
curriculum (lane keeping, 50 km/h DLC, then the selected main speed).  Each run
keeps both a safety-prioritised ``best`` checkpoint and an unconditional ``last``
checkpoint.  Use ``--smoke`` for an interface check before committing compute.

Examples
--------
python experiments/exp11_ev_dlc_sac.py --method pure_sac --tv on --seed 0
python experiments/exp11_ev_dlc_sac.py --method residual_sac --tv off --seed 2
python experiments/exp11_ev_dlc_sac.py --method pure_sac --tv on --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("ACADOS_SOURCE_DIR", str(_REPO / "external" / "acados"))
_ACADOS_LIB = str(_REPO / "external" / "acados" / "lib")
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + os.pathsep + os.environ.get(
        "LD_LIBRARY_PATH", ""
    )
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ev_tv_matplotlib")

import torch

from leap_c.torch.rl.sac import SacTrainer, SacTrainerConfig

from ev_tv.controllers.dlc_mpc import DLCMPCController
from ev_tv.envs.dlc_env import DLCEnv, ResidualDLCEnv
from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


def make_sac_config(seed: int, train_steps: int, val_rollouts: int) -> SacTrainerConfig:
    """Return the pre-registered SAC configuration used by both learned methods."""
    cfg = SacTrainerConfig()
    cfg.seed = seed
    cfg.train_steps = train_steps
    cfg.train_start = 0
    cfg.val_freq = max(min(10_000, train_steps // 2), 1)
    cfg.val_num_rollouts = val_rollouts
    cfg.val_deterministic = True
    cfg.val_num_render_rollouts = 0
    cfg.val_render_mode = None
    cfg.val_report_score = "best"
    cfg.ckpt_modus = "best"

    cfg.batch_size = 256
    cfg.buffer_size = 1_000_000
    cfg.gamma = 0.99
    cfg.tau = 0.005
    cfg.soft_update_freq = 1
    cfg.lr_q = 3e-4
    cfg.lr_pi = 3e-4
    cfg.lr_alpha = 3e-4
    cfg.init_alpha = 0.02
    cfg.target_entropy = None
    cfg.entropy_reward_bonus = True
    cfg.num_critics = 2
    cfg.update_freq = 4
    cfg.distribution_name = "squashed_gaussian"

    cfg.actor_mlp.hidden_dims = (256, 256, 256)
    cfg.actor_mlp.activation = "relu"
    cfg.actor_mlp.weight_init = "orthogonal"
    cfg.critic_mlp.hidden_dims = (256, 256, 256)
    cfg.critic_mlp.activation = "relu"
    cfg.critic_mlp.weight_init = "orthogonal"

    cfg.log.verbose = True
    cfg.log.interval = max(min(1_000, train_steps // 5), 1)
    cfg.log.window = max(min(10_000, train_steps), 1)
    cfg.log.csv_logger = True
    cfg.log.tensorboard_logger = True
    cfg.log.wandb_logger = False
    return cfg


def curriculum(total_steps: int, main_speed_kmh: float, single_stage: bool):
    if single_stage or total_steps < 3:
        return [("main_dlc", total_steps, 3.5, main_speed_kmh)]
    first = max(int(round(0.15 * total_steps)), 1)
    second = max(int(round(0.25 * total_steps)), 1)
    third = total_steps - first - second
    if third < 1:
        second -= 1 - third
        third = 1
    return [
        ("lane_keeping", first, 0.0, 40.0),
        ("low_speed_dlc", second, 3.5, 50.0),
        ("main_dlc", third, 3.5, main_speed_kmh),
    ]


def make_env(
    *,
    method: str,
    tv_enabled: bool,
    reference: DLCReference,
    randomize_initial: bool,
    export_dir: Path,
):
    base = DLCEnv(
        VehicleParams(),
        reference,
        tv_enabled=tv_enabled,
        randomize_initial=randomize_initial,
    )
    if method == "pure_sac":
        return base
    baseline = DLCMPCController(
        VehicleParams(), reference, tv_enabled=tv_enabled, export_dir=export_dir
    )
    return ResidualDLCEnv(base, baseline, residual_fraction=0.2)


def load_policy_state(trainer: SacTrainer, checkpoint_dir: Path) -> None:
    """Transfer the best network state between curriculum stages."""
    for name in trainer.periodic_ckpt_modules():
        path = checkpoint_dir / f"best_{name}.ckpt"
        state = torch.load(path, map_location=trainer.device, weights_only=False)
        module = getattr(trainer, name)
        if isinstance(module, torch.nn.Module):
            module.load_state_dict(state)
        elif isinstance(module, torch.nn.Parameter):
            with torch.no_grad():
                module.copy_(state)
        else:
            setattr(trainer, name, state)


def save_last(trainer: SacTrainer, checkpoint_dir: Path) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for name in trainer.periodic_ckpt_modules():
        element = getattr(trainer, name)
        state = element.state_dict() if isinstance(element, torch.nn.Module) else element
        torch.save(state, checkpoint_dir / f"last_{name}.ckpt")
    torch.save(trainer.state, checkpoint_dir / "last_trainer_state.ckpt")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["pure_sac", "residual_sac"], required=True)
    parser.add_argument("--tv", choices=["on", "off"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--main-speed-kmh", type=float, default=70.0)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--val-rollouts", type=int, default=3)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="run 600 steps on the main task")
    parser.add_argument("--single-stage", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("output/exp11_ev_dlc_sac"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_steps = 300_000 if args.method == "pure_sac" else 200_000
    total_steps = args.train_steps if args.train_steps is not None else default_steps
    if args.smoke and args.train_steps is None:
        total_steps = 600
    if total_steps < 1:
        raise ValueError("train steps must be positive")
    single_stage = args.single_stage or args.smoke
    tv_enabled = args.tv == "on"
    run_dir = args.output / args.method / f"tv_{args.tv}" / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "method": args.method,
        "tv_enabled": tv_enabled,
        "training_seed": args.seed,
        "main_speed_kmh": args.main_speed_kmh,
        "total_steps": total_steps,
        "nominal_plant_only": True,
        "residual_fraction": 0.2 if args.method == "residual_sac" else None,
        "git_commit": git_commit(),
        "curriculum": curriculum(total_steps, args.main_speed_kmh, single_stage),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

    previous_best: Path | None = None
    wall_start = time.perf_counter()
    for index, (stage_name, stage_steps, lane_offset, speed_kmh) in enumerate(
        manifest["curriculum"], start=1
    ):
        stage_dir = run_dir / f"stage_{index}_{stage_name}"
        reference = DLCReference(lane_offset=lane_offset, target_speed=speed_kmh / 3.6)
        train_env = make_env(
            method=args.method,
            tv_enabled=tv_enabled,
            reference=reference,
            randomize_initial=True,
            export_dir=stage_dir / "acados_train",
        )
        val_env = make_env(
            method=args.method,
            tv_enabled=tv_enabled,
            reference=reference,
            randomize_initial=True,
            export_dir=stage_dir / "acados_val",
        )
        cfg = make_sac_config(args.seed + index - 1, stage_steps, args.val_rollouts)
        trainer = SacTrainer(
            cfg=cfg,
            val_env=val_env,
            output_path=stage_dir,
            device=args.device,
            dtype=torch.float32,
            train_env=train_env,
            extractor_cls="identity",
        )
        if previous_best is not None:
            load_policy_state(trainer, previous_best)

        # Trainer only saves on improvement, so persist the initial policy as a
        # valid fallback before validation.  The terminal policy is always saved
        # separately, independent of checkpoint selection.
        trainer.save()
        print(f"stage {index}: {stage_name}, {stage_steps} steps, {speed_kmh:g} km/h")
        trainer.run()
        save_last(trainer, stage_dir / "ckpts")
        previous_best = stage_dir / "ckpts"
        train_env.close()
        val_env.close()

    assert previous_best is not None
    for prefix in ("best", "last"):
        for name in ("pi", "q", "q_target", "log_alpha", "trainer_state"):
            source = previous_best / f"{prefix}_{name}.ckpt"
            if source.exists():
                shutil.copy2(source, run_dir / source.name)
    elapsed = time.perf_counter() - wall_start
    manifest["wall_time_s"] = elapsed
    manifest["steps_per_second"] = total_steps / elapsed
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"complete: {total_steps} steps in {elapsed:.1f} s ({total_steps / elapsed:.1f} steps/s)")
    print(run_dir)


if __name__ == "__main__":
    main()
