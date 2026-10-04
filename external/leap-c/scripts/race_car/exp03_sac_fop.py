"""exp03_sac_fop.py -- SAC-FOP curriculum with reshaped reward + weaker/looser MPC.

exp03 is a rerun of the exp01 curriculum (same schedule, batch/update sizes,
stages, seeds, output layout) with EXACTLY THREE changes. exp01/exp02 found that
MPC+RL was no better than pure MPC: the per-step learning signal was dominated by
the +100 lap-completion bonus, and the MPC baseline was already well tuned with a
tight learnable box, leaving RL little room to improve. exp03 addresses all three:

  1. Reward reshape (hybrid preset only).
     scripts/race_car/curriculum.py ``RESHAPED_REWARD_HYBRID``:
         RaceCarRewardConfig(w_progress=0.0, w_time=5.0, w_bonus=10.0, w_violation=100.0)
     ``build_reward`` still dispatches on ``reward_mode``, so ``progress`` (stage 1)
     and ``lap_time`` (stage 3) are unchanged; only the hybrid stages (2, 4, 5, 6)
     use the reshaped reward. It drops the dense progress term, makes the explicit
     time cost dominant, shrinks the completion bonus (100 -> 10), and adds a large
     off-track penalty so lap-time and constraints -- not the bonus -- drive learning.

  2. Weaker MPC baseline.
     leap_c/examples/race_car/acados_ocp.py ``_Q_DIAG_DEFAULT[0]``: 1e-1 -> 3e-2
     (0.1 -> 0.03). Lowers the nominal weight on the progress-tracking cost so the
     pure-MPC baseline is less tightly tuned, leaving headroom for RL to improve.

  3. Wider learnable box.
     leap_c/examples/race_car/acados_ocp.py the ``q_diag_sqrt`` learnable-parameter
     Box: ``* 0.9 / * 1.1`` -> ``* 0.5 / * 1.5`` (+/-10% -> +/-50% around the
     default). Gives the actor more room to retune the Q cost weights.
     (The ``r_diag_sqrt`` and ``q_e_diag_sqrt`` boxes are left at +/-10%.)

Everything else is identical to exp01. NOTE: changes 2 and 3 edit the shared
``acados_ocp.py`` and change 1 edits the shared ``curriculum.py``, so re-running
exp01/exp02 now picks these up too. The learnable-param defaults and box bounds
are runtime/Python-side, so reusing the generated acados code needs no C regen.

--- Below mirrors exp01_sac_fop.py ---

A trimmed launcher over ``run_sac_fop`` for running on a laptop: the same
pipeline as ``run_sac_fop.py`` but with a lightened update cost, so each
curriculum stage finishes in ~2 h on CPU instead of ~20 h.

The bottleneck of SAC-FOP is the first-order (KKT sensitivity) backward pass,
which solves ``batch_size`` MPCs every ``update_freq`` steps. This launcher
keeps the full ``train_steps=20_000`` schedule but lightens the update cost
(``batch_size=64``, ``update_freq=16``) -- ~11x faster per step than the
upstream defaults (256 / 4), measured on a 12-core CPU.

Per-stage settings (reward preset + plant/model mismatch) come from
``curriculum.stage_config(N)`` -- identical to ``run_sac_fop.py --stage N``.

Each stage writes to its own directory::

    output/exp03_sac_fop/stage{N}/

so stages never overwrite each other. Re-running a stage whose directory
already exists *resumes* from its last checkpoint (leap_c ``init_run``); pass
``--fresh`` to wipe the stage directory and start over.

The acados env vars (``ACADOS_SOURCE_DIR`` / ``LD_LIBRARY_PATH``) are set
automatically at startup, so no manual ``export`` is needed. ``--with-val``
renders validation laps via matplotlib+LaTeX (dvipng + Times/Helvetica/Courier
fonts); it works out of the box on this machine.

Examples
--------
    # one stage
    python scripts/race_car/exp03_sac_fop.py --stage 1

    # all six stages, in order, with validation laps
    python scripts/race_car/exp03_sac_fop.py --all --with-val
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# The dynamic linker reads LD_LIBRARY_PATH only at process start, so acados'
# shared libs (libqpOASES_e.so, ...) are undiscoverable if it is unset. Set it
# (plus ACADOS_SOURCE_DIR) and re-exec this process once. The membership guard
# on the split path prevents an infinite re-exec loop.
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
from run_sac_fop import create_cfg, run_sac_fop  # noqa: E402

from leap_c.run import default_controller_code_path  # noqa: E402

# ---- shortened schedule + lightened updates (edit to trade speed vs. signal) ----
TRAIN_STEPS = 20_000
VAL_FREQ = 4_000
TRAIN_START = 2_000
VAL_NUM_ROLLOUTS = 1  # 1, not >1: leap_c validate() np.means per-rollout stats
#                       and crashes on ragged (unequal-length) arrays across rollouts.
BUFFER_SIZE = 200_000
LOG_INTERVAL = 500
BATCH_SIZE = 64       # upstream 256; dominates FOP backward cost
UPDATE_FREQ = 16      # upstream 4; steps between gradient updates

OUTPUT_ROOT = Path("output/exp03_sac_fop")


def build_cfg(stage: int, seed: int, variant: str):
    """create_cfg() with a shortened schedule + curriculum stage preset applied."""
    cfg = create_cfg(controller="race_car", seed=seed, variant=variant, ckpt_modus="best")

    # --- shortened schedule + lightened update cost ---
    cfg.trainer.train_steps = TRAIN_STEPS
    cfg.trainer.val_freq = VAL_FREQ
    cfg.trainer.train_start = TRAIN_START
    cfg.trainer.val_num_rollouts = VAL_NUM_ROLLOUTS
    cfg.trainer.buffer_size = BUFFER_SIZE
    cfg.trainer.log.interval = LOG_INTERVAL
    cfg.trainer.batch_size = BATCH_SIZE
    cfg.trainer.update_freq = UPDATE_FREQ

    # --- curriculum stage preset (reward + plant/model mismatch) ---
    sc = stage_config(stage)
    cfg.stage = sc.stage
    cfg.reward = sc.build_reward()
    cfg.cm1_scale = sc.cm1_scale
    cfg.cr0_scale = sc.cr0_scale
    cfg.cr2_scale = sc.cr2_scale
    cfg.randomize_params = sc.randomize_params
    cfg.param_noise_scale = sc.param_noise_scale
    cfg.randomize_init_state = sc.randomize_init_state
    cfg.init_state_jitter = sc.init_state_jitter
    cfg.random_seed = seed
    print(f"[exp03] stage {sc.stage}: {sc.description}")
    return cfg


def run_stage(
    stage: int,
    seed: int,
    variant: str,
    device: torch.device,
    with_val: bool,
    fresh: bool,
) -> None:
    cfg = build_cfg(stage, seed, variant)
    out = OUTPUT_ROOT / f"stage{stage}"
    if fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    run_sac_fop(
        cfg=cfg,
        output_path=out,
        device=device,
        dtype=torch.float32,
        reuse_code_dir=default_controller_code_path(),
        with_val=with_val,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Reshaped-reward SAC-FOP curriculum on race_car (exp03).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--stage", type=int, choices=list(STAGES), help="Run a single stage.")
    g.add_argument("--all", action="store_true", help="Run all six stages, in order.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", type=str, default="fop", choices=["fop", "fopc", "foa"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--no-val", action="store_true", help="Disable validation channel logging.")
    p.add_argument("--fresh", action="store_true", help="Wipe each stage dir before running.")
    args = p.parse_args()

    device = torch.device(args.device)
    with_val = not args.no_val

    if args.all or args.stage is None:
        stages = list(STAGES)
    else:
        stages = [args.stage]

    failures: list[tuple[int, str]] = []
    for st in stages:
        print(f"\n{'=' * 60}\n[exp03] launching stage {st}  ->  {OUTPUT_ROOT / f'stage{st}'}\n{'=' * 60}")
        try:
            run_stage(st, args.seed, args.variant, device, with_val, args.fresh)
        except Exception as exc:  # noqa: BLE001 -- one stage must not abort the rest
            import traceback

            traceback.print_exc()
            failures.append((st, repr(exc)))
            if len(stages) == 1:
                raise
            print(f"[exp03] stage {st} FAILED, continuing to next stage: {exc}")

    if failures:
        print(f"[exp03] finished with {len(failures)} failed stage(s): {failures}")


if __name__ == "__main__":
    main()
