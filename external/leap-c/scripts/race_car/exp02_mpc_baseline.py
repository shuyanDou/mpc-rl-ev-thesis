"""exp02_mpc_baseline.py -- pure-MPC baseline across the 6 curriculum stages.

The no-learning counterpart to ``exp01_sac_fop.py``. It runs the *fixed-parameter*
race_car MPC (``policy_type="controller"`` -> ``controller.default_param``) through
the same channel-logging trainer machinery as ``run_baseline.py``, but builds each
stage's plant/reward from ``curriculum.stage_config(N)`` (via ``make_mismatched_env``)
so the environment matches ``exp01_sac_fop.py`` stage-for-stage.

Because the MPC does not learn, this is a *reference* run: every validation lap is
the same closed-loop behaviour SAC-FOP starts from. Comparing exp02 (MPC) against
exp01 (MPC+RL) stage-for-stage answers "did RL actually help over the MPC?".

Alignment with exp01 (so the outputs are directly comparable):
    - train_steps = 20_000, val_freq = 4_000  -> validations at 0/4k/8k/12k/16k/20k
    - val_num_rollouts = 1, dtype = float32
    - stage plant/reward from curriculum.stage_config(N)
    - random_seed tied to --seed (default 0), IDENTICAL to exp01, so the
      stage5/6 randomized plant is sampled to the *same* values as exp01.

Note on ``batch_size=64`` / ``update_freq=16``: these are SAC-FOP knobs that
control the gradient-update cost. The MPC baseline performs **no** gradient
updates (``BaselineTrainer.train_loop`` only steps the env), so they have no code
path here and are intentionally not set -- setting them would be a silent no-op.
Every knob that actually affects the comparison (schedule, val cadence, plant,
seed, float dtype) is aligned above. With no train env, the 20k "train" steps are
a trivial counter whose only job is to trigger the 6 validations.

Each stage writes to ``output/exp02_mpc_baseline/stage{N}/`` -- same layout as
exp01 (val_log.csv, val_policy_log.csv, val_log_step*.npz/json, config.yaml,
git.txt). No ``ckpts/`` dir: there is nothing to learn (``ckpt_modus="none"``).
Re-running a stage resumes via leap_c ``init_run``; ``--fresh`` wipes the dir.

The acados env vars (``ACADOS_SOURCE_DIR`` / ``LD_LIBRARY_PATH``) are set
automatically at startup, mirroring exp01, so no manual ``export`` is needed.

Examples
--------
    # one stage
    python scripts/race_car/exp02_mpc_baseline.py --stage 1

    # all six stages, in order
    python scripts/race_car/exp02_mpc_baseline.py --all
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# The dynamic linker reads LD_LIBRARY_PATH only at process start, so acados'
# shared libs are undiscoverable if it is unset. Set it (plus ACADOS_SOURCE_DIR)
# and re-exec this process once. The membership guard prevents an infinite loop.
_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_ACADOS_LIB = f"{_ACADOS}/lib"
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + (f":{_prev}" if _prev else "")
    os.execv(sys.executable, [sys.executable, *sys.argv])

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum import STAGES, stage_config  # noqa: E402
from run_baseline import BaselineTrainer, create_cfg  # noqa: E402
from sac_race_car_mixin import make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.run import default_controller_code_path, init_run  # noqa: E402

# ---- schedule aligned with exp01_sac_fop.py ----
TRAIN_STEPS = 20_000
VAL_FREQ = 4_000            # -> validations at 0, 4k, 8k, 12k, 16k, 20k (6 pts)
VAL_NUM_ROLLOUTS = 1        # matches exp01 (leap_c validate() np.means per-rollout
#                             stats and crashes on ragged arrays across rollouts).
LOG_INTERVAL = 500
MAX_STEPS = 4_000           # RaceCarEnvConfig default; per-lap truncation budget
DTYPE = torch.float32       # align with exp01 (run_baseline defaults to float64)

OUTPUT_ROOT = Path("output/exp02_mpc_baseline")


def build_cfg(stage: int, seed: int):
    """run_baseline.create_cfg() + exp01-aligned schedule; returns (cfg, stage_cfg)."""
    cfg = create_cfg(controller="race_car", seed=seed, policy_type="controller")

    # --- schedule aligned with exp01 (only comparison-relevant knobs) ---
    t = cfg.trainer
    t.train_steps = TRAIN_STEPS
    t.val_freq = VAL_FREQ
    t.val_num_rollouts = VAL_NUM_ROLLOUTS
    t.log.interval = LOG_INTERVAL
    t.ckpt_modus = "none"        # nothing to checkpoint for a fixed-param MPC
    t.val_deterministic = True   # MPC is deterministic

    sc = stage_config(stage)
    cfg.stage = sc.stage
    print(f"[exp02] stage {sc.stage} (pure-MPC baseline): {sc.description}")
    return cfg, sc


def run_stage(stage: int, seed: int, device: torch.device, fresh: bool,
              output_root: Path = OUTPUT_ROOT) -> None:
    cfg, sc = build_cfg(stage, seed)
    out = output_root / f"stage{stage}"
    if fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Same plant as exp01's stage: same helper, same scales, same random_seed.
    # with_episode_stats=False -> raw RaceCarEnv (what BaselineTrainer's val
    # channel logging expects; the episode-stats wrapper is only for train laps).
    val_env = make_mismatched_env(
        cm1_scale=sc.cm1_scale,
        cr0_scale=sc.cr0_scale,
        cr2_scale=sc.cr2_scale,
        max_steps=MAX_STEPS,
        reward=sc.build_reward(),
        randomize_params=sc.randomize_params,
        param_noise_scale=sc.param_noise_scale,
        random_seed=seed,               # identical to exp01 -> identical plant
        randomize_init_state=sc.randomize_init_state,
        init_state_jitter=sc.init_state_jitter,
        with_episode_stats=False,
    )

    controller = create_controller("race_car", default_controller_code_path())
    trainer = BaselineTrainer(
        cfg=cfg.trainer,
        val_env=val_env,
        output_path=out,
        device=device,
        dtype=DTYPE,
        policy_type="controller",
        controller=controller,
    )
    init_run(trainer, cfg, out)
    trainer.run()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Pure-MPC baseline over the race_car curriculum (exp01-aligned).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--stage", type=int, choices=list(STAGES), help="Run a single stage.")
    g.add_argument("--all", action="store_true", help="Run all six stages, in order.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--fresh", action="store_true", help="Wipe each stage dir before running.")
    p.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help="Root dir for stage outputs (default output/exp02_mpc_baseline). "
        "Use e.g. output/exp02_mpc_reshaped_reward to avoid overwriting a prior baseline.",
    )
    args = p.parse_args()

    device = torch.device(args.device)
    output_root = args.output_root
    stages = list(STAGES) if (args.all or args.stage is None) else [args.stage]

    failures: list[tuple[int, str]] = []
    for st in stages:
        print(f"\n{'=' * 60}\n[exp02] launching stage {st}  ->  {output_root / f'stage{st}'}\n{'=' * 60}")
        try:
            run_stage(st, args.seed, device, args.fresh, output_root)
        except Exception as exc:  # noqa: BLE001 -- one stage must not abort the rest
            import traceback

            traceback.print_exc()
            failures.append((st, repr(exc)))
            if len(stages) == 1:
                raise
            print(f"[exp02] stage {st} FAILED, continuing to next stage: {exc}")

    if failures:
        print(f"[exp02] finished with {len(failures)} failed stage(s): {failures}")


if __name__ == "__main__":
    main()
