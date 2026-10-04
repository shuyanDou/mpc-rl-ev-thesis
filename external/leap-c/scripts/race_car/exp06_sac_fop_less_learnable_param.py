"""exp06_sac_fop_less_learnable_param.py -- SAC-FOP curriculum with a ONE-dimensional
learnable parameter: only ``Q[0]``.

Every previous experiment (exp01/exp03/exp05) let the actor emit all 14 cost weights
(``q_diag_sqrt`` 6 + ``r_diag_sqrt`` 2 + ``q_e_diag_sqrt`` 6). exp04's static sweep
showed that lap time is governed almost entirely by ``Q[0]``, the arc-length tracking
weight -- the other 13 dimensions are search space the actor must explore without
a corresponding payoff. exp06 removes them.

  1. Learnable dimension 14 -> 1 (``controller="race_car_q0"``).

     ``create_race_car_params(param_interface="q0_only")`` splits the Q diagonal into
     a learnable scalar ``q_diag_sqrt_0`` and a ``fix`` remainder ``q_diag_sqrt_rest``;
     ``r_diag_sqrt`` and ``q_e_diag_sqrt`` also become ``fix``. ``fix`` parameters are
     returned by ``AcadosParameterManager.get()`` as raw ndarrays and never enter
     ``p_global``, so the realized ``W`` / ``W_e`` are numerically IDENTICAL to the
     14-param controller at its default -- only the differentiable surface shrinks.

     Box (2026-07-27): logical ``Q[0]`` in **[0.01, 0.17]**, set in
     ``create_race_car_params`` and converted to the sqrt the parameter carries. This is
     the widest interval whose FIXED-Q0 laps complete on both plants in exp04's sweep:

         Q[0]=0.01   -> 7.10 s nominal / 7.38 s mismatch   slow edge
         Q[0]=0.02   -> 6.92 s        / 7.20 s             DEFAULT = residual ANCHOR = init
         Q[0]=0.10   -> 6.54 s        / 6.74 s             pure-MPC baseline
         Q[0]=0.17   -> 6.32 s        / 6.54 s             fast edge, |n|max 0.159 / 0.162
         Q[0]=0.18   -> DNF on both                        EXCLUDED (|n| > 0.17 limit)

     ``cfg.trainer.actor.residual = True`` (see ``build_cfg``) is what makes the default
     the starting point; with the ``run_sac_fop.py`` setting of False the policy would
     instead start at the sqrt-space box centre, Q0 = 0.0656 (6.62 s / 6.80 s).

     The previous +/-50%-on-the-sqrt box ([0.025, 0.225]) INCLUDED the 0.18+ off-track
     region. Discounted, one crash is ~ -47 against a +13 speed prize, so the
     expected-return optimum sat BELOW the speed optimum -- run200k's actual failure mode.
     Note two fixed-Q0 DNFs remain inside the new box (0.14 nominal, |n|max 0.1778; 0.15
     mismatch, 0.1751), so off-track events during exploration are expected, not a bug.

     The actor still emits a STATE-DEPENDENT Q[0] (high on straights, backed off in
     corners), which no fixed weight in exp04's sweep can do, so the 6.32 s fast edge is
     a floor on what is achievable rather than a ceiling.

     NOTE ``p_global`` shrinks from 14 to 1, so the generated acados C code is
     INCOMPATIBLE with the 14-param controller's. This is handled automatically:
     ``_create_from_registry`` exports to ``reuse_code_base_dir / <controller_name>``,
     so ``race_car_q0`` gets its own directory and cannot collide with ``race_car``.
     The first run of each stage pays a one-off code-generation cost.

  2. Entropy regime changes with the parameter count -- and improves.

     ``entropy_norm = param_dim / action_dim`` (sac_fop.py:127) goes 14/2 = 7 -> 1/2 = 0.5,
     and ``target_entropy = -action_dim = -2`` is unchanged. So the tuner now compares
     ``log_p = log_prob / 0.5 = 2 * log_prob`` against -2, where ``log_prob`` is that of a
     scalar squashed Gaussian -- an O(1) quantity, not the +10.5 that a 14-dim Gaussian
     produced in exp05.

     This matters because exp05's change 5 had to FREEZE alpha: with ``log_p = +10.5``
     against a target of -2, the tuner pushed alpha 0.050 -> 0.1004 and still climbing,
     until the entropy cost ``alpha*log_p`` = 1.054/step OVERTOOK the env's +0.946/step
     and made "crash at step 0" the optimal policy. At one learnable dimension the same
     tuner sees ``alpha*log_p`` ~ ``0.05 * 2 * O(1)`` ~ 0.1/step against the same ~1.0/step
     reward -- a 10:1 margin instead of a deficit. alpha is therefore left AUTO-TUNED
     here (``lr_alpha=3e-4``, the ``run_sac_fop.py`` default), reverting exp05's freeze.
     Worth watching in ``loss_log.csv`` regardless: if ``alpha`` climbs past ~0.3 the
     margin is gone and freezing at 0.05 is the fix.

  3. gamma = 0.99, tau = 0.02, 100k steps -- gamma fixed by the REWARD, tau by cost.

     exp05's model of the critic's reach, validated on three runs,

         critic effective horizon ~= (gradient updates) * tau,  needed = 1/(1-gamma)
         => updates >= 1 / (tau * (1 - gamma))

     leaves gamma and tau free to trade off. gamma is NOT a free knob here, because the
     discounted signal the actor is being asked to climb depends on it (computed over
     exp04's measured lap times with the ds profile of the run200k validation laps):

         gamma    sum g^t   J(start) @ Q0=0.1   signal width across the box
         0.995     161      +27.4                73.7
         0.99       96       +3.8                44.3   <-- w_time=186 zeroes the baseline
         0.98       50      -13.3                23.4        here (zeroing w_time = 172.7)
         0.95       20      -25.3                 8.7

     Dropping to gamma=0.98 halves the signal AND breaks the zero-baseline calibration
     that change 4 exists to provide, so it is the wrong economy. tau is the right one:
     tau=0.02 needs 5000 updates (80k steps) for reach >= 100 instead of 10000 (160k) at
     tau=0.01. 100k steps = 6250 updates = reach 125 = **ratio 1.25**, the same ratio the
     run200k_g0.99_tau0.01 run reached when its critic demonstrably saturated
     (q 0.75 -> 42.87, slope decelerating 0.46 -> 0.22 per 1k steps).

     Where the signal lives, i.e. why reach 125 is enough (cumulative discounted gap
     between the 316-step and 355-step lap, gamma=0.99): 52% within the first 50 steps,
     74% within 100, 83% within 150, 100% by 300.

  4. Rewards (see ``EXP06_REWARDS``). The hybrid reward was rescaled x3 and
     zero-baselined on 2026-07-27; per-step magnitudes at the nominal lap
     (v ~ 1.33 m/s, ds ~ 0.0328 m, dt = 0.02 s):

         progress:  40*ds                                     = +1.31/step
         hybrid:    120*ds - 186*dt + 30 bonus - 150 violation = +0.40/step
         lap_time:  -1*dt + 100 bonus - 50 violation           = -0.02/step (sparse)

     ``w_time = 1.55 * w_progress`` is what zeroes the DISCOUNTED baseline at gamma=0.99
     (120*sum(g^t ds) = 356.5 vs 186*dt*sum(g^t) = 357.4). run200k proved the baseline,
     not the ramp, is the binding constraint: true J = 80.6 and the critic reached 42.87
     = 53% of it, i.e. an absolute error of 38 against a 4.1 speed prize. At 120/186 the
     level is +3.8 and the prize is +13.4, so the required critic accuracy relaxes from
     2.5% of the level to 178% of it.

     48% of steps are now negative (all at the v~0 launch). That is NOT a bail-out
     incentive; the correct judge is the early-exit condition

         min_k [ sum_j g^j r_{k+j} + g^(N-1-k)*B + w_violation ] = +150.9  >> 0

     and w_violation=150 is sized by it. Terminal terms are nearly invisible either way
     (g^327 = 0.039, so the +30 bonus is worth +1.2 discounted) -- do not tune B or
     w_violation expecting gradient from them.

     ``progress_forward_only=True`` on progress and hybrid, carried over from exp05's
     change 4: ``s`` advances whenever ``v*cos(alpha) > 0``, which is also true once the
     car has spun around and drives the track in REVERSE, and the ``s > pathlength``
     termination never checks heading -- so a reverse lap "completes" and banks the full
     progress reward. exp05 measured 3/11 validations reversing, with the run's
     HIGHEST-scoring validation being its SLOWEST lap. The flag withholds ``w_progress``
     while ``v <= 0``. (No-op on lap_time, where ``w_progress`` is 0.)

     ``w_violation`` is on BOTH hybrid and lap_time. Off-track exit is a TRUNCATION and
     the buffer stores only ``is_terminated`` (sac_fop.py:171), so ``te=0`` and the critic
     target bootstraps straight through the exit -- the dense progress term is NOT a guard
     rail (that was exp05's stage-2 collapse). ``w_violation`` works because it lands in
     the REWARD, where the critic can see it.

KNOWN LIMITATION (stage 1 only, inherited from exp05): the ``progress`` reward's
undiscounted return is speed-INVARIANT -- the track is a fixed 10.71 m, so score
= 40 * 10.71 ~= 430 for ANY completed lap, and only gamma-discounting prefers a fast one.
Judge stage 1 by lap time from ``val_log.csv`` (= ``length`` * dt), never by score.
Stages 2/4/5/6 have speed-sensitive scores: at ``w_time=186`` the undiscounted lap score
is ``120*dS - 186*T + 30`` with dS = 10.7391 m fixed, so ``dScore/dT = -186/s`` and a
0.12 s lap gain is worth +22.3 = 23% of the score (it was 0.78% at ``w_time=20``).

HOW TO JUDGE THE RESULT (methodology, from run20k's near-miss false claim): compare the
MEAN of the trained validations against the pure-MPC baseline (6.54 s stage2 / 6.74 s
stage4, both deterministic), never best-of-N against it -- min-of-N noisy draws beats a
noise-free constant about half the time with zero learning. Quote the quantum (one env
step = 0.02 s) and the scatter (run200k: 2.1 steps std over 10 clean laps = 0.042 s).

--- Schedule ---

``run_sac_fop.py``'s own defaults target a 500k-step run, so five schedule fields
deviate from it. Each is a consequence of the shorter run, not a tuning choice:

    train_start      5_000 ->  2_000   (5k of a 100k run is 5% spent not learning)
    val_freq        25_000 ->  5_000   (25k would give 4 validations in 100k; 5k gives 21,
                                        so >= 10 trained laps for the mean; SEM ~ 0.013 s
                                        against an expected 0.14-0.22 s effect)
    val_num_rollouts     3 ->      1   (leap_c validate() np.means per-rollout stats and
                                        crashes on ragged/unequal-length arrays -- exp05's
                                        finding, inherited here, not re-verified)
    buffer_size  1_000_000 -> 200_000  (a 100k run cannot fill 1M)
    log.interval     1_000 ->    500

Everything else -- optimizer LRs, critic/actor MLP shapes, num_critics, extractor,
distribution, entropy_reward_bonus, soft_update_freq -- comes unchanged from
``create_cfg`` in ``run_sac_fop.py``.

Each stage writes to its own config-derived directory::

    output/exp06_sac_fop_less_learnable_param/<run_tag>/stage{N}/
    e.g. run100k_g0.99_tau0.02_wp120wt186_box0.01-0.17/stage2/

so neither stages nor configs overwrite each other -- ``run_tag`` encodes schedule,
gamma/tau, reward weights AND the Q0 box, because leap_c ``init_run`` RESUMES from an
existing directory and would otherwise silently continue a run trained under a different
objective. Pass ``--fresh`` to wipe the stage directory and start over.

The acados env vars (``ACADOS_SOURCE_DIR`` / ``LD_LIBRARY_PATH``) are set
automatically at startup, so no manual ``export`` is needed.

Validation laps are rendered by default; pass ``--no-val`` to turn them off.

Examples
--------
    # stages 1-3 (the first batch: check the signal before committing to 4-6)
    python scripts/race_car/exp06_sac_fop_less_learnable_param.py --stages 1 2 3

    # one stage
    python scripts/race_car/exp06_sac_fop_less_learnable_param.py --stage 1

    # all six stages, in order
    python scripts/race_car/exp06_sac_fop_less_learnable_param.py --all
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import cast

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

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum import STAGES, stage_config  # noqa: E402
from run_sac_fop import create_cfg, run_sac_fop  # noqa: E402

from leap_c.examples.race_car.acados_ocp import create_race_car_params  # noqa: E402
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402

# ---- the point of exp06: one learnable weight (Q[0]) instead of 14 ----
# Registered in leap_c/examples/__init__.py -> param_interface="q0_only".
# Gets its own generated-code directory, so it cannot collide with "race_car".
CONTROLLER = "race_car_q0"

# ---- schedule + lightened updates (see "Schedule" in the module docstring) ----
TRAIN_STEPS = 100_000  # 100000 / 16 = 6250 gradient updates
VAL_FREQ = 5_000       # -> validations at 0/5k/.../100k (21 points, >=10 for the trained mean)
TRAIN_START = 2_000
VAL_NUM_ROLLOUTS = 1  # 1, not >1: leap_c validate() np.means per-rollout stats
#                       and crashes on ragged (unequal-length) arrays across rollouts.
BUFFER_SIZE = 200_000
LOG_INTERVAL = 500
BATCH_SIZE = 64       # upstream 256; dominates FOP backward cost
UPDATE_FREQ = 16      # upstream 4; steps between gradient updates
NUM_THREADS_BATCH_SOLVER = 6  # parallelize the batch-64 FOP backward across the 6 physical
#                               cores (leap-c default is 4). Perf only; results unchanged.

# ---- critic horizon ----
# Requirement from exp05's validated model (reach ~= updates * tau, needed reach = 1/(1-gamma)):
#     updates >= 1 / (tau * (1 - gamma))
# gamma is pinned at 0.99 by the REWARD, not by cost: the discounted signal width across the
# Q0 box is 44.3 at gamma=0.99 but only 23.4 at gamma=0.98, and w_time=186 zeroes the
# discounted baseline only at 0.99 (the zeroing value is 172.7 at 0.98, so 186 would leave a
# -13.3 level against a 23.4 signal). tau is then the free cost knob: 0.02 reaches the same
# horizon ratio 1.25 that run200k_g0.99_tau0.01 demonstrably saturated, at 100k steps
# instead of 160k. See RESULTS/NOTES for the full table.
GAMMA = 0.99
TAU = 0.02

# ---- alpha auto-tuned: run_sac_fop.py defaults, reverting exp05's freeze ----
# Safe here because entropy_norm drops 7 -> 0.5 with param_dim 14 -> 1, so log_p is
# O(1) rather than +10.5 and the tuner has no runaway to chase (docstring change 2).
LR_ALPHA = 3e-4
INIT_ALPHA = 0.05

OUTPUT_ROOT = Path("output/exp06_sac_fop_less_learnable_param")

# ---- exp06 rewards, keyed by curriculum reward_mode (see docstring change 4) ----
# Defined here rather than in curriculum.py so exp01/exp02 keep their semantics.
EXP06_REWARDS: dict[str, RaceCarRewardConfig] = {
    # 40*ds = +1.01/step at the nominal lap.
    "progress": RaceCarRewardConfig(
        w_progress=40.0,
        progress_forward_only=True,
    ),
    # ZERO-BASELINE, x3-RESCALED hybrid (replaces 40/20/10/50, which run200k showed
    # cannot be learned). w_time = 1.55*w_progress zeroes the DISCOUNTED baseline at
    # gamma=0.99: 120*sum(g^t ds) = 356.5 vs 186*dt*sum(g^t) = 357.4, so J(start) = +3.8
    # instead of +80.6. The critic then spends its budget on the +-22 signal rather than
    # on regressing an 80 constant it only ever reached 53% of.
    # Per-step it is 120*ds - 3.72 = +0.40/step on a nominal lap (48% of steps negative,
    # all at the v~0 launch); that is FINE -- the judge is the early-exit condition
    #   min_k [ sum_j g^j r_{k+j} + g^(N-1-k)*B + w_violation ] = +150.9 >> 0,
    # i.e. bailing out is never worth it. Undiscounted lap score = 120*dS - 186*T + 30,
    # which is +98.2 (stage2, 6.56 s) / +61.0 (stage4, 6.76 s) at the MPC default.
    "hybrid": RaceCarRewardConfig(
        w_progress=120.0,
        w_time=186.0,
        w_bonus=30.0,
        w_violation=150.0,
        progress_forward_only=True,
    ),
    # Sparse control: -dt per step, +100 on lap complete, -50 on off-track exit.
    # (progress_forward_only would be a no-op here -- w_progress is 0.)
    "lap_time": RaceCarRewardConfig(
        w_progress=0.0,
        w_time=1.0,
        w_bonus=100.0,
        w_violation=50.0,
    ),
}


def reward_tag() -> str:
    """Short signature of the hybrid reward, Q0 box and anchor, for the output dir name."""
    rw = EXP06_REWARDS["hybrid"]
    p = create_race_car_params("q0_only")[0]
    box = cast(gym.spaces.Box, p.space)
    q0_lo = float(box.low[0]) ** 2 / 50.0  # Q0 = qsqrt^2 / unscale, unscale = N/Tf = 50
    q0_hi = float(box.high[0]) ** 2 / 50.0
    q0_anchor = float(p.default[0]) ** 2 / 50.0
    return f"wp{rw.w_progress:g}wt{rw.w_time:g}_box{q0_lo:g}-{q0_hi:g}_res{q0_anchor:g}"


def run_tag(train_steps: int, gamma: float, tau: float) -> str:
    """Output subdirectory encoding the config that distinguishes one run from another.

    Two runs that differ in schedule, critic horizon, REWARD or Q0 BOX MUST NOT share a
    stage directory: leap_c ``init_run`` RESUMES from an existing one, so the second run
    would silently continue the first run's checkpoints under a different config. Deriving
    the subdirectory from the config makes that collision impossible.
    """
    return f"run{train_steps // 1000}k_g{gamma:g}_tau{tau:g}_{reward_tag()}"


def build_cfg(
    stage: int,
    seed: int,
    variant: str,
    train_steps: int = TRAIN_STEPS,
    gamma: float = GAMMA,
    tau: float = TAU,
):
    """create_cfg() on the q0_only controller + curriculum stage preset applied."""
    # ckpt_modus="last", NOT "best": "best" only save()s when a validation beats the running
    # max, so run200k -- whose step-0 score was never beaten -- wrote ZERO checkpoints and
    # left no actor to inspect or resume. "last" always leaves something on disk.
    cfg = create_cfg(controller=CONTROLLER, seed=seed, variant=variant, ckpt_modus="last")

    # --- schedule + lightened update cost ---
    cfg.trainer.train_steps = train_steps
    cfg.trainer.val_freq = VAL_FREQ
    cfg.trainer.train_start = TRAIN_START
    cfg.trainer.val_num_rollouts = VAL_NUM_ROLLOUTS
    cfg.trainer.buffer_size = BUFFER_SIZE
    cfg.trainer.log.interval = LOG_INTERVAL
    cfg.trainer.batch_size = BATCH_SIZE
    cfg.trainer.update_freq = UPDATE_FREQ

    # --- critic horizon (see the OPEN RISK note in the module docstring) ---
    cfg.trainer.gamma = gamma
    cfg.trainer.tau = tau

    # --- alpha auto-tuned (run_sac_fop.py defaults) ---
    cfg.trainer.lr_alpha = LR_ALPHA
    cfg.trainer.init_alpha = INIT_ALPHA

    # --- residual actor: anchor the parameter distribution on the controller default ---
    # run_sac_fop.py:150 sets residual=False, under which the emitted parameter is
    # loc + scale*tanh(mlp(obs)) with loc = (low+high)/2 -- the untrained policy starts at
    # the BOX CENTRE (Q0 = 0.0656 for this box) and the default is never read.
    # With residual=True the mean is shifted by inverse-squash(default_param) so the
    # untrained policy starts at the DEFAULT, Q0 = 0.02 (6.92 s nominal / 7.20 s mismatch).
    # This makes the run a test of "can RL recover a good weight from a poor initial
    # guess", with ~0.4-0.6 s of headroom to the box's fast edge.
    # Requires noise == "param", which is the HierachicalMPCActorConfig default and what
    # the fop variant uses (mpc_actor.py:148 silently disables residual otherwise).
    cfg.trainer.actor.residual = True
    assert cfg.trainer.actor.noise == "param", "residual actor requires parameter-noise mode"

    # --- curriculum stage preset (plant/mismatch from curriculum.py) ---
    sc = stage_config(stage)
    cfg.stage = sc.stage
    cfg.cm1_scale = sc.cm1_scale
    cfg.cr0_scale = sc.cr0_scale
    cfg.cr2_scale = sc.cr2_scale
    cfg.randomize_params = sc.randomize_params
    cfg.param_noise_scale = sc.param_noise_scale
    cfg.randomize_init_state = sc.randomize_init_state
    cfg.init_state_jitter = sc.init_state_jitter
    cfg.random_seed = seed

    # --- exp06 reward override (stage -> reward_mode still from curriculum.py) ---
    cfg.reward = EXP06_REWARDS[sc.reward_mode]

    print(f"[exp06] stage {sc.stage}: {sc.description}")
    print(
        f"[exp06]   controller={CONTROLLER!r} (1 learnable param: Q[0], "
        f"box [0.01, 0.17], residual anchor 0.02)"
    )
    print(f"[exp06]   reward_mode={sc.reward_mode!r} -> {cfg.reward}")
    reach = train_steps / UPDATE_FREQ * tau
    needed = 1.0 / (1.0 - gamma)
    print(
        f"[exp06]   train_steps={train_steps} gamma={gamma} tau={tau}"
        f"  -> critic horizon ~= {train_steps // UPDATE_FREQ} updates * {tau} ="
        f" {reach:.1f} steps (gamma needs {needed:.0f}, ratio {reach / needed:.2f})"
    )
    return cfg


def run_stage(
    stage: int,
    seed: int,
    variant: str,
    device: torch.device,
    with_val: bool,
    fresh: bool,
    train_steps: int = TRAIN_STEPS,
    gamma: float = GAMMA,
    tau: float = TAU,
) -> None:
    cfg = build_cfg(stage, seed, variant, train_steps, gamma, tau)
    out = OUTPUT_ROOT / run_tag(train_steps, gamma, tau) / f"stage{stage}"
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
        num_threads_batch_solver=NUM_THREADS_BATCH_SOLVER,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="SAC-FOP curriculum on race_car with Q[0] as the only learnable param (exp06).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--stage", type=int, choices=list(STAGES), help="Run a single stage.")
    g.add_argument(
        "--stages",
        type=int,
        nargs="+",
        choices=list(STAGES),
        help="Run these stages, in the order given.",
    )
    g.add_argument("--all", action="store_true", help="Run all six stages, in order.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", type=str, default="fop", choices=["fop", "fopc", "foa"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--no-val", action="store_true", help="Disable validation channel logging.")
    p.add_argument("--fresh", action="store_true", help="Wipe each stage dir before running.")
    p.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument(
        "--tau",
        type=float,
        default=TAU,
        help="Soft target-update rate. Critic horizon ~= (train_steps/update_freq) * tau.",
    )
    args = p.parse_args()

    device = torch.device(args.device)
    with_val = not args.no_val
    out_root = OUTPUT_ROOT / run_tag(args.train_steps, args.gamma, args.tau)

    if args.stage is not None:
        stages = [args.stage]
    elif args.stages:
        stages = args.stages
    else:
        stages = list(STAGES)

    failures: list[tuple[int, str]] = []
    for st in stages:
        print(f"\n{'=' * 60}\n[exp06] launching stage {st}  ->  {out_root / f'stage{st}'}\n{'=' * 60}")
        try:
            run_stage(
                st,
                args.seed,
                args.variant,
                device,
                with_val,
                args.fresh,
                args.train_steps,
                args.gamma,
                args.tau,
            )
        except Exception as exc:  # noqa: BLE001 -- one stage must not abort the rest
            import traceback

            traceback.print_exc()
            failures.append((st, repr(exc)))
            if len(stages) == 1:
                raise
            print(f"[exp06] stage {st} FAILED, continuing to next stage: {exc}")

    if failures:
        print(f"[exp06] finished with {len(failures)} failed stage(s): {failures}")


if __name__ == "__main__":
    main()
