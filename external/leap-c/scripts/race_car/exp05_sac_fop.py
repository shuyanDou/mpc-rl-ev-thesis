"""exp05_sac_fop.py -- SAC-FOP curriculum: rescaled dense reward, re-centred Q box,
critic-horizon fix.

exp05 is a rerun of the exp03 curriculum (same stages, seeds, batch/update sizes,
output layout) with THREE changes, all motivated by evidence from exp03's logs,
exp04's static sweep, and exp05's own first (interrupted) stage-1 run.

  1. Reward rescale (local to this file -- ``curriculum.py`` is NOT touched).
     exp03's diagnosis was that MPC+RL lost to pure MPC because the reward was
     swamped by the completion bonus. The logs say something sharper. exp03's
     hybrid preset was ``w_progress=0, w_time=5``: every on-track step earns an
     identical -0.1, so the reward carries NO local information about speed, and
     all of it must propagate 345 steps back from the +10 bonus. Measured at
     gamma=0.995, the Q spread across the whole learnable box was ~0.64, while
     the actor loss's entropy term ``alpha*log_p ~= 0.064 * 10.4 ~= 0.67``
     (``output/exp03_sac_fop/stage2/loss_log.csv``). The entropy term was as large
     as the entire reward signal, so the actor drifted toward the box centre
     instead of tracking the reward -- which is why stages 1/2/3, with three very
     different rewards, produced near-identical curves (6.84 -> 6.96 s).

     The fix is to make the dense term speed-proportional AND O(1) per step. Note
     ``w_time`` multiplies ``-dt`` and is speed-INDEPENDENT; the term that scales
     with speed is ``w_progress * (s - s_prev) = w_progress * v * dt``.

         progress:  w_progress=40                                  (~+1.0/step)
         hybrid:    w_progress=40, w_time=20, w_bonus=10, w_violation=0
         lap_time:  w_progress=0,  w_time=1,  w_bonus=100          (sparse control)

     This lifts the in-box Q spread from ~0.64 to ~9.2, i.e. from 1x to ~14x the
     entropy term. ``w_violation=0`` is safe *because* ``w_progress=40`` is
     restored: leaving the track at s=4 m forfeits ~71 of discounted future
     progress reward, a far stronger penalty than the old explicit -100. The dense
     progress term IS the guard rail. (``w_violation`` was near-dead in exp03
     anyway: every in-box point in exp04 held max|n| <= 0.129 vs. the 0.17 edge.)

     Stage 3 keeps the unchanged sparse ``lap_time`` preset on purpose: it is the
     control that should FAIL, demonstrating that density -- not scale alone -- is
     what matters.

  2. Q box re-centred (``leap_c/examples/race_car/acados_ocp.py``).
     ``_Q_DIAG_DEFAULT[0]``: 3e-2 -> 1e-1 (reverting exp03's "weaken the MPC
     baseline" change; the +/-50% sqrt box is kept).

     exp03 detuned the MPC to 0.03 to leave RL headroom, but since Q ~ qsqrt^2 the
     +/-50% sqrt box around 0.03 spans logical Q[0] in [0.0075, 0.068] -- it cannot
     even climb back to 0.1. Per exp04's sweep the box topped out at ~6.65 s while
     the *honest* pure-MPC baseline (exp02, Q[0]=0.1, confirmed via the recorded
     diff in ``output/exp02_mpc_baseline/stage1/git.txt``) runs 6.54 s. A perfect
     actor still lost. exp03 compared RL-on-a-crippled-MPC against a strawman.

     With the default back at 0.1 the box spans Q[0] in [0.025, 0.225], which
     brackets all three landmarks from exp04:

         Q[0]=0.1    -> 6.54 s   pure-MPC baseline (RL now STARTS here)
         Q[0]=0.134  -> 6.44 s   best fixed weight -- reachable
         Q[0]=0.186  -> DNF      off-track cliff -- must be learned around

     The actor emits a STATE-DEPENDENT Q[0] (high on straights, backed off in
     corners), which no fixed weight in exp04's sweep can do, so 6.44 s is a floor
     on what is achievable rather than a ceiling.

  3. Critic horizon: ``gamma`` 0.995 -> 0.98 and ``tau`` 0.005 -> 0.02 (both local
     to this file).

     Diagnosed from exp05's own first stage-1 run (interrupted at 32k/40k steps).
     Changes 1+2 landed exactly as designed -- the per-step entropy cost baked into
     the critic target (``q_target -= alpha*log_prob/entropy_norm``, i.e.
     ``alpha*log_p`` ~= 0.5-0.9) used to SWAMP the progress reward 16:1 in exp01
     (r = 1*0.0327 = 0.033/step vs 0.52 entropy => effective reward NEGATIVE, and
     exp01's q duly fell -0.63 -> -2.80). At w_progress=40 the reward is
     1.31/step vs 0.87 entropy => effective +0.44, and q rose +0.56 -> +4.39.
     The sign flip is the rescale working.

     But q was still only ~10% of its converged value (~+45) after 32k steps, so
     the actor's reward gradient ran at ~10% strength against a full-strength
     entropy gradient, and lap time drifted 6.58 -> 6.68 s. The cause is NOT the
     reward: the target net is a soft copy (``q_target <- (1-tau)*q_target + tau*q``),
     so value propagates back roughly ``tau`` of a step per gradient update, giving

         critic effective horizon ~= (gradient updates) * tau

     This model reproduces BOTH runs, in level and in slope (~30% accurate):
         exp01: 1250 updates * 0.005 =  6.3 steps -> q ~ -3.0  (measured -2.80)
         exp05: 2500 updates * 0.005 = 12.5 steps -> q ~ +5.3  (measured +4.39)
     while gamma=0.995 NEEDS a horizon of 1/(1-gamma) = 200 steps. We had 6% of it.
     (Upstream works because 500k steps / update_freq 4 = 125k updates * 0.005 =
     625 steps > 200. Their budget is 50x ours -- that, not the reward, is why the
     same method learns upstream and not here.)

     Fix, chosen to need no extra wall-clock (reducing ``update_freq`` to buy the
     missing 16x would need ~40k updates = ~76 h/stage):
         gamma 0.98  -> needed horizon 1/(1-0.98) = 50 steps (1.0 s)
         tau   0.02  -> actual horizon 2500 * 0.02 = 50 steps   -- matched.
     gamma=0.98's 1.0 s lookahead also equals the MPC's own ``T_horizon=1.0``, so
     the actor values the future over exactly the window it is tuning weights for.
     Cost: myopia (a 1 s critic cannot see "brake now for the next corner") -- but
     at 4 s it could not see a 6.6 s lap either, and at 1 s it can at least converge.

     NOTE ``alpha`` was NOT frozen. It rises (0.050 -> 0.083) because
     ``target_entropy=None`` -> ``-action_dim`` = -2 while log_p = +10.49, so the
     tuner keeps pushing. That is standard SAC working as designed, not a
     misconfiguration: leap-c normalizes by ``entropy_norm = param_dim/action_dim``
     = 14/2 = 7, and SAC's -dim heuristic for 14 learnable params is -14 raw =
     -14/7 = -2 normalized -- i.e. the default is already the right target.

  4. Reverse-driving exploit closed: ``progress_forward_only=True`` on the
     ``progress`` and ``hybrid`` presets (new flag on ``RaceCarRewardConfig``,
     default False so every other experiment stays bit-identical).

     Found in stage 1's 40k run. ``s`` advances whenever ``v*cos(alpha) > 0``, which
     is also true once the car has spun around (``alpha ~ pi``) and drives the track
     in REVERSE (``v < 0``); ``s > pathlength`` termination never checks heading, so
     a reverse lap "completes" and banks the full progress reward. Since the
     undiscounted progress total is pinned by the track length, the reward then
     cannot rank a reverse lap below a clean one. Measured: 3/11 validations reversed
     (16k 49.3%, 28k 17.7%, 36k 49.9%), and the run's HIGHEST-scoring validation
     (430.1 @ 28k) was its SLOWEST lap (7.00 s, 17.7% reversed) -- tied with a clean
     6.74 s lap. The flag withholds the ``w_progress`` payout while ``v <= 0``, which
     costs the car ~1.31/step the moment it reverses.

     Truncating on ``|alpha| > pi/2`` would NOT have worked: the buffer stores only
     ``is_terminated`` (sac_fop.py:171), so truncation leaves ``te=0`` and the critic
     target keeps bootstrapping -- the critic never learns the episode ended, and the
     critic is what drives the actor. Only withholding reward creates a gradient.

     ``info["task"]["reversing"]`` now reports ``v <= 0`` unconditionally (independent
     of the flag) so the rate is measurable from the logs in any configuration.

  5. ``w_violation`` 0 -> 25 and ``alpha`` frozen at 0.05 (``lr_alpha=None``).

     Diagnosed from stage 2's collapse: its last 5/11 validations all drove off-track
     at ~2.5-3.0 s (max|n| 0.176-0.186 vs the 0.17 line) while mean speed CLIMBED
     1.404 -> 1.492. Two compounding causes, both mine:

     (a) ``w_violation=0`` rested on a WRONG argument -- "the dense progress term IS
         the guard rail; leaving the track forfeits ~71 of discounted future reward".
         It forfeits nothing the critic can see: off-track is a TRUNCATION, the buffer
         stores only ``is_terminated`` (sac_fop.py:171), so ``te=0`` and
         ``r + gamma*(1-te)*q_target`` keeps bootstrapping straight through the exit.
         The guard rail never existed. (This is the SAME ``te=0`` mechanism that makes
         truncate-on-reversal useless in change 4 -- it invalidates both, and I missed
         the connection the first time.) ``w_violation`` works only because it is
         applied to the REWARD (``reward -= rw.w_violation``), landing in ``r``.

     (b) The runaway ``alpha`` ate the reward. SAC's critic optimizes
         ``r - alpha*log_p``, not the env reward. Measured by
         ``exp05_calibrate_violation.py`` on a real 6.54 s MPC lap:

             env reward         : +0.9458/step, undiscounted +309.28, discounted +37.17
             critic's view      : -0.1084/step, undiscounted  -35.45, discounted -15.47

         alpha ran 0.050 -> 0.1004 (still climbing), so ``alpha*log_p`` = 1.054/step
         OVERTOOK the env's 0.946/step. In the critic's eyes every on-track step is
         worth -0.108 and the whole lap is worth -15.47, making **"exit at step 0" the
         optimal policy** -- exactly what the car did, as early as the MPC's own
         stability allowed. The calibration's "W > 14.02" is the cost of making the
         car ENDURE a lap it believes is a net loss: a prison, not an incentive.

     Frozen alpha restores the sign: 0.05*10.5 = 0.525 vs 0.946 -> **r_eff = +0.42**,
     whole-lap value ~ +18. Then W only has to be visible, not coercive; the
     reward-only calibration says any W>0 suffices and 25 gives margin.

     NOTE this REVERSES the call in change 3's note ("alpha rising is standard SAC
     working as designed, not a misconfiguration -- do not fix it"). That reasoning
     was right about the mechanism (``target_entropy=-2`` IS the correct -dim
     heuristic for 14 params under ``entropy_norm=7``) and wrong about the
     consequence: a target the policy cannot reach (log_p is +10.5 and RISING, not
     falling toward 2) means alpha climbs without bound and eventually swamps ANY
     fixed reward scale. The ``w_progress`` x40 rescale of change 1 bought margin at
     alpha=0.05 and lost it when alpha doubled. Freezing is a deviation from standard
     SAC, taken on this evidence. An alternative not tried: set ``target_entropy`` to
     a value the policy can actually reach (~-10).

NOTE: change 2 edits the shared ``acados_ocp.py``, so re-running exp01/exp02/exp03/
exp04 now picks it up (exp03 carried the same caveat). Change 4 adds a FIELD to the
shared ``RaceCarRewardConfig`` but defaults it to False, so no existing preset or
experiment changes behaviour. Change 5 is local to this file. Changes 1 and 3 are local to this file --
``build_cfg`` overrides ``cfg.reward`` *after* ``stage_config()``, so the stage ->
reward_mode mapping (and every plant/mismatch setting) still comes from
``curriculum.py`` and exp01/exp02 keep their original reward semantics. Both the
learnable-param defaults and the box bounds are runtime/Python-side, so reusing the
generated acados C code needs no regeneration.

KNOWN LIMITATION (stage 1 only): the ``progress`` reward's undiscounted return is
speed-INVARIANT -- the track is a fixed 10.71 m, so score = 40 * 10.71 ~= 430 for
ANY completed lap. Measured across 9 validations: score/40 spanned 10.729-10.754 m
(spread 0.025 m = one final-step overshoot, v*dt ~= 0.028) and corr(lap time, score)
= +0.26, i.e. noise. Only gamma-discounting prefers a fast lap. Consequence:
``ckpt_modus="best"`` selects stage-1 checkpoints on overshoot noise (it picked step
32000's 6.68 s lap over step 0's 6.58 s). Judge stage 1 by lap time from
``val_log.csv`` (= ``length`` * dt), never by score. Change 4 closes the reverse
exploit but NOT this invariance -- stage 1 remains a wiring check, not a lap-time
claim. Stages 2/4/5/6 have speed-sensitive scores (``w_time=20`` => -0.4/step).

KNOWN LIMITATION (gamma=0.98 vs w_time): ``-w_time*dt`` is a CONSTANT per step
(``dt`` is fixed), so it is action-independent and contributes NO actor gradient
except by shortening the episode -- which the critic can only see once the finish is
inside its horizon. At gamma=0.98 (50 steps) that is the last ~15% of a 330-step lap;
over the other 85% ``w_time`` is a constant offset (-0.4 * 43 = -17.2) and ``w_bonus``
is invisible (10 * 0.98^330 = 0.013). So stage 2's dense actor gradient is
``40*ds``, the same as stage 1's; ``w_time``'s real effect here is on the SCORE
(making it rank laps by speed, so ``best``-checkpoint selection finally works).
Making ``w_time`` drive the gradient would need a lap-length horizon: gamma ~0.997
and tau ~0.132 (26x the standard 0.005) -- not attempted.

--- Below mirrors exp03_sac_fop.py ---

A trimmed launcher over ``run_sac_fop`` for running on a laptop: the same pipeline
as ``run_sac_fop.py`` but with a lightened update cost (``batch_size=64``,
``update_freq=16``; upstream 256 / 4).

exp05 runs a LONGER schedule than exp03: ``train_steps=40_000`` (exp03: 20_000),
keeping ``val_freq=4_000`` so validations land at 0/4k/.../40k (11 checkpoints).
exp03's critic had not converged at 20k -- q was still drifting (-0.67 -> -2.83,
against an estimated converged value near -14.7) after only 20000/16 = 1250
gradient updates. 40k doubles that to 2500. Budget ~4 h per stage on a 12-core CPU
(exp03 stage 1 took 2 h 01 m for 20k).

Each stage writes to its own directory::

    output/exp05_sac_fop/stage{N}/

so stages never overwrite each other. Re-running a stage whose directory already
exists *resumes* from its last checkpoint (leap_c ``init_run``); pass ``--fresh``
to wipe the stage directory and start over.

The acados env vars (``ACADOS_SOURCE_DIR`` / ``LD_LIBRARY_PATH``) are set
automatically at startup, so no manual ``export`` is needed.

Validation laps are rendered by default; pass ``--no-val`` to turn them off.

Examples
--------
    # stages 1-3 (the first batch: check the signal before committing to 4-6)
    python scripts/race_car/exp05_sac_fop.py --stages 1 2 3

    # one stage
    python scripts/race_car/exp05_sac_fop.py --stage 1

    # all six stages, in order
    python scripts/race_car/exp05_sac_fop.py --all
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

from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402

# ---- shortened schedule + lightened updates (edit to trade speed vs. signal) ----
TRAIN_STEPS = 40_000  # exp03: 20_000; doubles gradient updates 1250 -> 2500
VAL_FREQ = 4_000
TRAIN_START = 2_000
VAL_NUM_ROLLOUTS = 1  # 1, not >1: leap_c validate() np.means per-rollout stats
#                       and crashes on ragged (unequal-length) arrays across rollouts.
BUFFER_SIZE = 200_000
LOG_INTERVAL = 500
BATCH_SIZE = 64       # upstream 256; dominates FOP backward cost
UPDATE_FREQ = 16      # upstream 4; steps between gradient updates

# ---- critic horizon (see change 3 in the docstring) ----
# Effective critic horizon ~= (TRAIN_STEPS/UPDATE_FREQ) * TAU = 2500 * 0.02 = 50 steps,
# matched to the horizon GAMMA needs: 1/(1-0.98) = 50 steps (1.0 s = the MPC's T_horizon).
# Defaults (0.995 / 0.005) need 200 steps but deliver 12.5 -- 6% -- at this update budget.
GAMMA = 0.98          # run_sac_fop default 0.995
TAU = 0.02            # run_sac_fop default 0.005

# ---- alpha frozen (see change 5 in the docstring) ----
# The critic optimizes r - alpha*log_p, NOT the env reward. Auto-tuned alpha ran away
# (0.050 -> 0.1004 and still climbing) until the entropy cost alpha*log_p = 1.054/step
# EXCEEDED the env's +0.946/step, flipping the effective reward negative and making
# "crash at step 0" the optimal policy. Frozen: 0.05*10.5 = 0.525 vs 0.946 -> +0.42/step.
LR_ALPHA = None       # run_sac_fop default 3e-4; None disables the tuner entirely
INIT_ALPHA = 0.05     # alpha is pinned here for the whole run

OUTPUT_ROOT = Path("output/exp05_sac_fop")

# ---- exp05 rewards, keyed by curriculum reward_mode (see module docstring) ----
# Defined here rather than in curriculum.py so exp01/exp02 keep their semantics.
# Per-step magnitudes at the nominal lap (v ~ 1.33 m/s, ds ~ 0.0252 m, dt = 0.02 s):
#   progress: 40*0.0252            = +1.01
#   hybrid:   40*0.0252 - 20*0.02  = +0.61   (positive for v > 0.5 m/s: no bail-out optimum)
EXP05_REWARDS: dict[str, RaceCarRewardConfig] = {
    "progress": RaceCarRewardConfig(w_progress=40.0, progress_forward_only=True),
    "hybrid": RaceCarRewardConfig(
        w_progress=40.0,
        w_time=20.0,
        w_bonus=10.0,
        # Calibrated, not guessed: exp05_calibrate_violation.py measures a real MPC lap
        # and solves for the smallest W making "exit" worse than "finish" at every step.
        # With alpha frozen the reward-only view already needs only W>0; 25 puts a
        # comfortable cost into `r` where the critic can actually see it (truncation
        # bootstraps, so the dense reward alone is NOT a guard rail -- that was the
        # exp05-stage2 collapse).
        w_violation=25.0,
        progress_forward_only=True,
    ),
    # Unchanged from RaceCarRewardConfig.lap_time(): the sparse control.
    # (progress_forward_only is a no-op here -- w_progress is 0.)
    "lap_time": RaceCarRewardConfig(w_progress=0.0, w_time=1.0, w_bonus=100.0),
}


def build_cfg(stage: int, seed: int, variant: str):
    """create_cfg() with a lengthened schedule + curriculum stage preset applied."""
    cfg = create_cfg(controller="race_car", seed=seed, variant=variant, ckpt_modus="best")

    # --- lengthened schedule + lightened update cost ---
    cfg.trainer.train_steps = TRAIN_STEPS
    cfg.trainer.val_freq = VAL_FREQ
    cfg.trainer.train_start = TRAIN_START
    cfg.trainer.val_num_rollouts = VAL_NUM_ROLLOUTS
    cfg.trainer.buffer_size = BUFFER_SIZE
    cfg.trainer.log.interval = LOG_INTERVAL
    cfg.trainer.batch_size = BATCH_SIZE
    cfg.trainer.update_freq = UPDATE_FREQ

    # --- critic horizon: match (updates * tau) to the horizon gamma needs ---
    cfg.trainer.gamma = GAMMA
    cfg.trainer.tau = TAU

    # --- alpha frozen: the auto-tuner ate the reward (see change 5) ---
    cfg.trainer.lr_alpha = LR_ALPHA
    cfg.trainer.init_alpha = INIT_ALPHA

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

    # --- exp05 reward override (stage -> reward_mode still from curriculum.py) ---
    cfg.reward = EXP05_REWARDS[sc.reward_mode]

    print(f"[exp05] stage {sc.stage}: {sc.description}")
    print(f"[exp05]   reward_mode={sc.reward_mode!r} -> {cfg.reward}")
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
        description="Rescaled dense reward + re-centred Q box SAC-FOP curriculum on race_car (exp05).",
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
    args = p.parse_args()

    device = torch.device(args.device)
    with_val = not args.no_val

    if args.stage is not None:
        stages = [args.stage]
    elif args.stages:
        stages = args.stages
    else:
        stages = list(STAGES)

    failures: list[tuple[int, str]] = []
    for st in stages:
        print(f"\n{'=' * 60}\n[exp05] launching stage {st}  ->  {OUTPUT_ROOT / f'stage{st}'}\n{'=' * 60}")
        try:
            run_stage(st, args.seed, args.variant, device, with_val, args.fresh)
        except Exception as exc:  # noqa: BLE001 -- one stage must not abort the rest
            import traceback

            traceback.print_exc()
            failures.append((st, repr(exc)))
            if len(stages) == 1:
                raise
            print(f"[exp05] stage {st} FAILED, continuing to next stage: {exc}")

    if failures:
        print(f"[exp05] finished with {len(failures)} failed stage(s): {failures}")


if __name__ == "__main__":
    main()
