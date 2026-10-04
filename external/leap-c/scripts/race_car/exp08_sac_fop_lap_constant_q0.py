"""exp08_sac_fop_lap_constant_q0.py -- SAC-FOP with a Q[0] that is CONSTANT WITHIN A LAP.

exp06 let the actor emit a fresh ``Q[0]`` at every one of the 50 Hz MPC steps. exp07
measured what that bought and what it cost:

  * E2 (K-hold): holds from 0.02 s to a whole lap all score within a few steps of the
    50 Hz reference. **The weight needs no bandwidth.**
  * E1 (90 schedules): no within-lap schedule reliably beats the best CONSTANT Q[0]
    found anywhere in the run.
  * exp06 run100k measured the cost of having the bandwidth anyway: the trained actor
    swept 99% of its box seven times per lap, which cost **0.16 s and 40% of the score**
    against simply holding its own mean.

exp08 takes the bandwidth away entirely. The MPC weight ``Q[0]`` is drawn ONCE per lap
and frozen for the whole lap; it changes only between the end of one lap and the start of
the next, as learning progresses. Every other cost weight stays at its default forever
(``interface="fix"``, inherited from the ``race_car_q0`` controller). The algorithm is
still SAC-FOP -- same trainer, same controller, same reward as exp06 -- so the ONLY
variable against exp06 is the weight's bandwidth.

Two mechanisms implement "constant within a lap", and both are needed:

  1. ``cfg.trainer.actor.mlp.hidden_dims = None``.

     leap-c's ``Mlp`` degenerates to a bare ``nn.Parameter(zeros(output_dim))`` in that
     case ([mlp.py:135-137](leap_c/torch/nn/mlp.py)) -- it never looks at the observation.
     The high-level policy is therefore exactly two learnable scalars, ``mean`` and
     ``log_std``. A state-dependent Q[0], and with it exp06's 7-peaks-per-lap limit cycle,
     becomes STRUCTURALLY impossible rather than merely discouraged.

     The zero initialisation matters: with ``residual=True`` the emitted parameter is
     ``squash(mlp_mean + inverse_squash(default))``, so ``mlp_mean = 0`` puts the untrained
     policy at EXACTLY the controller default, logical ``Q[0] = 0.02`` (6.92 s nominal /
     7.20 s mismatch) -- the intended starting point, verified numerically in exp06.

     This does not weaken the learning signal. SAC-FOP's actor gradient is PATHWISE, not
     REINFORCE:

         d(pi_loss)/d(theta) = E_{o ~ buffer}[ -dQ/du * du/dp * dp/dtheta ]

     Every update still samples ``batch_size`` states from the buffer, re-samples ``p``,
     re-solves the batched MPC and back-propagates through acados' ``du0/dQ0`` (exp06
     measured ``nonzero_dudp = 1.0`` throughout, i.e. that Jacobian is never dead). So the
     number of GRADIENT updates is unchanged at ``train_steps / update_freq``; only the
     number of distinct Q[0] REALISATIONS drops to one per lap (~303 in 100k steps).

     And the objective really is lap time: the reward sums over a lap to
     ``score = 120*dS - 186*T + 30`` with ``dS = 10.7391 m`` fixed, so the critic is
     regressing an affine function of lap time (slope -186/s) and the actor climbs it
     through the critic.

  2. ``LapConstantMPCActor`` (below) latches the SAMPLED parameter for the whole episode.

     Without it, item 1 alone gives a lap-constant policy MEAN but a fresh exploration
     draw at every step -- the car would still see a jittering weight during training.
     The latch keys off the trainer's own episode boundary: ``train_loop`` sets
     ``policy_state = None`` on reset ([sac_fop.py:161-164](leap_c/torch/rl/sac_fop.py)) and
     ``validate()`` does the same per rollout ([trainer.py:328](leap_c/trainer.py)), so
     ``ctx is None`` means "first step of a lap". Lap length is irrelevant: a 330-step
     clean lap, a 147-step off-track truncation and a 4000-step timeout all align
     automatically.

     Only the BEHAVIOUR policy is changed. Gradient updates still draw a fresh ``p`` per
     buffer sample, so the objective SAC optimises is untouched -- this is ordinary
     temporally-correlated exploration (cf. OU noise in DDPG), which off-policy learning
     is free to use.

WHAT THIS EXPERIMENT CAN ANSWER, AND WHAT IT CANNOT
---------------------------------------------------
``RaceCarEnv.reset()`` is deterministic on stages 1-5, so "one constant per lap" is
mathematically "one global scalar" -- exp07 E2 already observed that a whole-lap hold
degenerates to the start-state value. That is a feature here, because it gives the run a
GROUND TRUTH that no previous experiment had. From exp04's sweep (``output/exp04_sweep_qbox/
sweep.csv``, 22 fixed-Q0 points x 2 plants), lap time is monotone-decreasing in Q[0]
across the whole box:

    stage 2 (nominal)    Q0=0.02 -> 6.92 s     Q0=0.10 -> 6.54 s (MPC)   Q0=0.17 -> 6.32 s
    stage 4 (mismatch)   Q0=0.02 -> 7.20 s     Q0=0.10 -> 6.74 s (MPC)   Q0=0.17 -> 6.54 s

So the run is a POSITIVE CONTROL with a pre-registered target: the policy must walk from
0.02 to ~0.17, i.e. 6.92 -> 6.32 s (stage 2). That is 0.22 s = 11 quanta faster than the
pure-MPC baseline, against a measured validation scatter of 0.042 s. If SAC-FOP cannot
find a single scalar whose landscape is monotone, the negative result is about the method,
not about the parameterisation.

What it CANNOT answer is whether a per-lap weight should ADAPT to the lap -- there is
nothing to adapt to while every lap starts identically. Stage 6 (per-reset init jitter) is
the only preset where lap-start conditions vary; making the weight react to them would
additionally require the lap context to be visible in the observation, which it is not.
exp07 E3 bounds the prize there at 0.05 s/lap anyway.

CONFIG NOTES (everything not listed is inherited from ``run_sac_fop.create_cfg``)
---------------------------------------------------------------------------------
* Box ``Q[0] in [0.01, 0.17]``, anchor 0.02 -- UNCHANGED from exp06, so ``acados_ocp.py``
  is not touched and the two runs share one calibration. The optimum sits ON the upper
  edge, so "learned" here reads as "saturated at 0.17"; that is the true optimum of this
  landscape, not an artefact. Opening the box past 0.17 re-admits exp06's crash cliff and
  E1b's feasibility sieve (only 7 of 25 values in 0.155-0.215 complete a lap).

* ``log_std_min = -1.0`` (std >= 0.37 in pre-squash space) instead of leap-c's -4.
  With the policy reduced to two scalars, premature std collapse is the dominant failure
  mode: exp06 measured alpha 0.050 -> 0.011 and entropy 1.36 -> 0.36 well before the critic
  was accurate. The floor keeps exploration alive; alpha stays auto-tuned. At the initial
  std = 1 the draws already span essentially the whole box (mean is at inverse-squash(0.02)
  = -0.939, so tanh maps +-2 sigma onto Q0 in [0.010, 0.144]).

* ``critic_extractor_name = "scaling"`` while the actor's extractor is irrelevant (the
  degenerate Mlp ignores it). The critic is an estimator and closes no loop, so it should
  see everything, normalised; the env's observation bounds were made finite for exactly
  this ([env.py:355-380](leap_c/examples/race_car/env.py)).

* Reward, gamma, tau, schedule: imported from exp06 (``EXP06_REWARDS["hybrid"]`` =
  ``120 ds - 186 dt + 30 B - 150 V``, ``progress_forward_only=True``), gamma=0.99,
  tau=0.02, 100k steps, update_freq=16, batch=64. Critic horizon
  ``(100000/16) * 0.02 = 125`` vs the ``1/(1-gamma) = 100`` gamma needs -> ratio 1.25,
  the ratio at which run200k's critic demonstrably saturated.

* ``lr_pi = 1e-3``, NOT leap-c's 3e-4 -- and this is the one number the 5k smoke run
  proved has to change. The smoke measured the policy mean drifting at
  ``1.71e-4`` per gradient update = **57% of the Adam step ceiling** (which for a
  consistently-signed gradient is just ``lr_pi``). A ratio that high means the actor is
  RATE-limited, not signal-limited: it already knows which way to go.

  The distance it has to cover is fixed by the inverse squash, measured from the
  ``Q0 = 0.02`` anchor at pre-squash ``-0.9386``:

      target Q0    mean needed    updates @ 1.71e-4    steps (update_freq 16)
        0.05          0.727            4 255                  68k
        0.10          1.344            7 867                 126k     <- MPC baseline
        0.15          2.160           12 640                 202k
        0.16          2.537           14 844                 238k

  So 100k steps at ``lr_pi = 3e-4`` stops at ``Q0 ~ 0.075``, and the smoke's own lap at
  ``Q0 = 0.0800`` took **6.60 s -- SLOWER than the 6.54 s pure-MPC baseline**. That
  budget would have produced a false "RL loses to MPC", mechanically, exactly like exp06's
  two earlier false negatives. Even at 100% Adam efficiency 100k tops out at Q0 ~ 0.135.

  The fix is the learning rate, not the step count: this actor is TWO SCALARS, while
  leap-c's 3e-4 default is sized for a 256^3 MLP. At ``lr_pi = 1e-3`` (same 57%
  efficiency) Q0 = 0.16 arrives in ~71k steps, so 100k keeps ~40% margin at unchanged
  cost. Nothing else moves: gamma, tau and the critic-horizon ratio 1.25 are untouched,
  and an overshoot can only saturate against the box edge, which exp06 measured to be
  violation-free (74/74 episodes).

* ``ckpt_modus="last"``. "best" writes nothing when the untrained policy is never beaten,
  which is how run200k ended with no actor to inspect.

WHERE TO READ THE RESULT
------------------------
* ``train_episode_log.csv`` -- one row per finished lap, NOT smoothed, with a ``q0`` column
  added by this script: the exact weight that lap was driven with, next to its lap_time,
  lap_return, success and violation. This is the bandit view of the run; plotting
  ``lap_return`` against ``q0`` reconstructs the reward landscape from the run itself.
* ``q0_greedy.csv`` -- written at every validation: the Q[0] the GREEDY policy would emit,
  plus the current exploration std. This is the "weight vs training progress" curve.
* Never read either quantity off ``loss_log.csv`` / ``train_trajectory_log.csv``: every
  column there is a 10000-step moving average (~30 laps per point).

JUDGING THE RESULT: compare the MEAN of the trained validations against the pure-MPC
baseline (6.54 s stage 2 / 6.74 s stage 4, both deterministic and scatter-free), never
best-of-N. Quote the quantum (one env step = 0.02 s) and the scatter (2.1 steps std over
10 clean laps). Check ``reversing`` before believing any completed lap -- a backwards lap
still trips the ``s > pathlength`` termination.

Examples
--------
    # smoke test first (~5k steps, a few minutes): verifies the latch, the 0.02 init
    # and that both CSVs land, without committing to a 10 h run
    python scripts/race_car/exp08_sac_fop_lap_constant_q0.py --smoke --stages 2

    # the real thing: stage 2 then stage 4, sequentially
    python scripts/race_car/exp08_sac_fop_lap_constant_q0.py --stages 2 4

    # one stage, custom budget
    python scripts/race_car/exp08_sac_fop_lap_constant_q0.py --stage 4 --train-steps 200000 --tau 0.01
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import sys
from pathlib import Path

# The dynamic linker reads LD_LIBRARY_PATH only at process start, so acados' shared libs
# are undiscoverable if it is unset. Set it (plus ACADOS_SOURCE_DIR) and re-exec once. The
# membership guard on the split path prevents an infinite re-exec loop.
#
# Re-exec via ``sys.orig_argv``, NOT ``[sys.executable, *sys.argv]``: sys.argv drops the
# interpreter's own flags, so ``python -u exp08...`` silently loses ``-u`` on the re-exec
# and stdout goes back to being block-buffered. On a detached run that swallows every
# print() until the 8 KB buffer fills -- which is how the first smoke run produced CSVs
# but an empty log. ``sys.orig_argv`` (3.10+) carries the interpreter flags through.
_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_ACADOS_LIB = f"{_ACADOS}/lib"
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + (f":{_prev}" if _prev else "")
    os.execv(sys.executable, sys.orig_argv)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curriculum import STAGES, stage_config  # noqa: E402
from exp06_sac_fop_less_learnable_param import EXP06_REWARDS, reward_tag  # noqa: E402
from run_sac_fop import create_cfg  # noqa: E402
from sac_race_car_mixin import RaceCarValChannelsMixin, make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.run import default_controller_code_path, init_run  # noqa: E402
from leap_c.torch.rl.mpc_actor import (  # noqa: E402
    HierachicalMPCActor,
    StochasticMPCActorOutput,
)
from leap_c.torch.rl.sac_fop import SacFopTrainer  # noqa: E402

# ---- the controller: Q[0] is the ONLY learnable weight (14 -> 1), box [0.01, 0.17],
# default/residual anchor 0.02. Every other weight is interface="fix". ----
CONTROLLER = "race_car_q0"

# ---- schedule (see "CONFIG NOTES") ----
TRAIN_STEPS = 100_000
VAL_FREQ = 5_000
TRAIN_START = 2_000
VAL_NUM_ROLLOUTS = 1  # >1 crashes leap_c validate() on ragged per-rollout stats
BUFFER_SIZE = 200_000
LOG_INTERVAL = 500
BATCH_SIZE = 64
UPDATE_FREQ = 16
NUM_THREADS_BATCH_SOLVER = 6

# ---- critic horizon: (train_steps / update_freq) * tau >= 1 / (1 - gamma) ----
GAMMA = 0.99
TAU = 0.02

# ---- actor step size ----
# leap-c's 3e-4 is sized for a 256^3 MLP; here the actor is two scalars, and the 5k smoke
# showed the policy mean drifting at 57% of the Adam ceiling -- i.e. rate-limited. At 3e-4
# a 100k run cannot even reach the Q0 = 0.10 MPC baseline (it needs 126k steps). See the
# table in "CONFIG NOTES".
LR_PI = 1e-3

# ---- exploration ----
LR_ALPHA = 3e-4
INIT_ALPHA = 0.05
# Floor on the pre-squash standard deviation (exp(-1) = 0.37). The policy is two scalars
# here, so a collapsing std is the dominant failure mode; alpha stays auto-tuned.
LOG_STD_MIN = -1.0

OUTPUT_ROOT = Path("output/exp08_lap_constant_q0")

# Fraction of the Adam step ceiling the policy mean actually achieved in the 5k smoke run
# (1.71e-4 measured against lr_pi = 3e-4). Used only to print a pre-registered prediction
# of how far Q[0] can travel on a given budget.
SMOKE_ADAM_EFF = 0.57


def _reachable_q0(mean_travel: float) -> float:
    """Logical ``Q[0]`` after the policy mean has moved ``mean_travel`` from the anchor.

    Inverts ``SquashedGaussian``: the emitted parameter is
    ``loc + padded_scale * tanh(mlp_mean + inverse_squash(default))``, and
    ``Q0 = param^2 / unscale``. The anchor offset is negative (the default 0.02 sits well
    below the box centre), which is why the mean has real distance to cover.
    """
    unscale = 50.0  # N_horizon / T_horizon for race_car
    lo, hi = math.sqrt(0.01 * unscale), math.sqrt(0.17 * unscale)
    loc, scale = (lo + hi) / 2.0, (hi - lo) / 2.0
    padding = 1e-4
    anchor = math.atanh((math.sqrt(0.02 * unscale) - loc) / (scale * (1.0 + 2.0 * padding)))
    param = loc + scale * (1.0 - 2.0 * padding) * math.tanh(mean_travel + anchor)
    return param**2 / unscale


# ======================================================================================
# The actor: one parameter draw per lap
# ======================================================================================
class LapConstantMPCActor(HierachicalMPCActor):
    """``HierachicalMPCActor`` that draws ONE parameter sample per episode (lap).

    A rollout call is identified by ``batch == 1 and not torch.is_grad_enabled()``:

    * ``train_loop`` collects with ``batch == 1`` under ``torch.no_grad()``
      ([sac_fop.py:166-171](leap_c/torch/rl/sac_fop.py)) and ``act()`` uses
      ``torch.inference_mode()``;
    * the two gradient-update calls use ``batch == cfg.batch_size`` (>= 2, asserted by the
      trainer below), so they can never be mistaken for a rollout and always draw fresh
      per-sample parameters -- the SAC objective is unchanged.

    Within a rollout, ``ctx is None`` marks the first step of an episode, because the
    trainer resets ``policy_state`` to ``None`` on every env reset. That is what triggers
    a redraw; every later step of the lap reuses the latched value.

    Training and validation keep SEPARATE latches, keyed on ``self.training``: the trainer
    calls ``self.eval()`` around ``validate()`` ([trainer.py:219-235](leap_c/trainer.py))
    and resumes the interrupted training episode afterwards, so a shared latch would leak
    the validation draw into the middle of a training lap.

    The latch is stored as numpy, not as a tensor: parameters sampled inside
    ``torch.inference_mode()`` are inference tensors and cannot be reused outside it.
    """

    def __init__(self, cfg, observation_space, action_space, controller) -> None:
        super().__init__(cfg, observation_space, action_space, controller)
        if cfg.noise != "param":
            raise ValueError(
                f"LapConstantMPCActor latches the PARAMETER draw, so it requires "
                f'noise="param" (got {cfg.noise!r}). The "foa" variant puts the noise on '
                f"the action, where a per-lap hold means something else entirely."
            )
        if not self.residual:
            raise ValueError(
                "LapConstantMPCActor expects residual=True, otherwise the untrained "
                "policy starts at the sqrt-space box centre (Q0 = 0.0656) instead of at "
                "the controller default (Q0 = 0.02)."
            )
        # {is_training: (param, log_prob, stats, dtype, device)}
        self._latch: dict[bool, tuple] = {}

    # -- internals ---------------------------------------------------------------------
    def _is_rollout(self, obs) -> bool:
        return int(obs.shape[0]) == 1 and not torch.is_grad_enabled()

    def _redraw(self, obs, deterministic: bool) -> None:
        out = HierachicalMPCActor.forward(self, obs, None, deterministic, only_param=True)
        self._latch[self.training] = (
            out.param.detach().cpu().numpy().copy(),
            out.log_prob.detach().cpu().numpy().copy(),
            dict(out.stats),
            out.param.dtype,
            out.param.device,
        )

    # -- public helpers used by the trainer for logging ---------------------------------
    def latched_param(self) -> float | None:
        """The scalar parameter the current TRAINING lap is being driven with (sqrt units).

        ``race_car_q0`` has a one-dimensional parameter space, so this is a single number;
        the assertion guards against silently reporting only ``p[0]`` if the controller is
        ever swapped for a multi-parameter one.
        """
        entry = self._latch.get(True)
        if entry is None:
            return None
        flat = np.asarray(entry[0]).reshape(-1)
        assert flat.size == 1, f"expected a scalar MPC parameter, got {flat.size} entries"
        return float(flat[0])

    @torch.no_grad()
    def greedy_param(self, obs_dummy: torch.Tensor) -> np.ndarray:
        """The parameter the greedy policy would emit right now (no MPC solve)."""
        out = HierachicalMPCActor.forward(self, obs_dummy, None, True, only_param=True)
        return out.param.cpu().numpy()[0]

    @torch.no_grad()
    def policy_scalars(self) -> tuple[np.ndarray, np.ndarray] | None:
        """``(mean, log_std)`` of the degenerate (obs-independent) Mlp, or None."""
        p = getattr(self.mlp, "param", None)
        if p is None:
            return None
        d = self.param_distribution.loc.numel()
        v = p.detach().cpu().numpy()
        return v[:d], v[d:]

    # -- forward -----------------------------------------------------------------------
    def forward(self, obs, ctx=None, deterministic=False, only_param=False):
        if not self._is_rollout(obs):
            # Gradient update: ordinary per-sample behaviour, objective untouched.
            return HierachicalMPCActor.forward(self, obs, ctx, deterministic, only_param)

        if ctx is None or self.training not in self._latch:
            self._redraw(obs, deterministic)

        param_np, log_prob_np, latched_stats, dtype, device = self._latch[self.training]
        param = torch.as_tensor(param_np, dtype=dtype, device=device)
        log_prob = torch.as_tensor(log_prob_np, dtype=dtype, device=device)
        stats = dict(latched_stats)

        if only_param:
            return StochasticMPCActorOutput(param, log_prob, stats)

        ctx, action = self.controller(obs, param, ctx=ctx)
        ctx.param_distribution_info = {
            "distribution": self.param_distribution,
            "dist_params": None,  # nothing reads this; the draw happened at lap start
            "deterministic": deterministic,
            "anchor": self.controller.default_param(obs),
            "lap_latched": True,
        }
        if ctx.log is not None:
            stats |= ctx.log
        return StochasticMPCActorOutput(param, log_prob, stats, action, ctx.status, ctx)


# ======================================================================================
# The trainer: swap in the latching actor, log the per-lap and per-validation Q[0]
# ======================================================================================
class Exp08Trainer(RaceCarValChannelsMixin, SacFopTrainer):
    """SAC-FOP with a lap-constant parameter, race_car validation channels, and Q[0] logs."""

    def __init__(
        self,
        cfg,
        val_env,
        output_path,
        device,
        dtype,
        train_env,
        controller,
        extractor_cls=None,
    ) -> None:
        obs_space = train_env.observation_space
        act_space = train_env.action_space
        super().__init__(
            cfg=cfg,
            val_env=val_env,
            output_path=output_path,
            device=device,
            dtype=dtype,
            train_env=train_env,
            controller=controller,
            extractor_cls=extractor_cls,
        )
        if cfg.batch_size < 2:
            raise ValueError(
                "LapConstantMPCActor tells rollouts from updates by batch size, so "
                "batch_size must be >= 2."
            )
        # Rebuild the actor (same ctor signature) with the lap-latching variant.
        self.pi = LapConstantMPCActor(cfg.actor, obs_space, act_space, controller)
        self.pi_optim = torch.optim.Adam(self.pi.parameters(), lr=cfg.lr_pi)

        # Q0 = q_diag_sqrt_0^2 / unscale, unscale = N_horizon / T_horizon.
        planner = getattr(controller, "planner", None)
        self._unscale = (
            float(planner.cfg.N_horizon) / float(planner.cfg.T_horizon)
            if planner is not None
            else 50.0
        )
        self._obs_dim = int(np.prod(obs_space.shape))
        self._q0_csv = Path(output_path) / "q0_greedy.csv"

    def _logical_q0(self, param_sqrt: float) -> float:
        return float(param_sqrt) ** 2 / self._unscale

    def report_stats(self, group, stats, verbose=False, with_smoothing=True) -> None:
        """Attach the lap's own Q[0] to the per-lap row before it is written."""
        if group == "train_episode":
            p = self.pi.latched_param() if isinstance(self.pi, LapConstantMPCActor) else None
            if p is not None:
                stats = dict(stats) | {
                    "q0": self._logical_q0(p),
                    "q0_sqrt": float(p),
                }
        super().report_stats(group, stats, verbose, with_smoothing)

    def validate(self) -> float:
        score = super().validate()
        if isinstance(self.pi, LapConstantMPCActor):
            self._write_greedy_q0()
        return score

    def _write_greedy_q0(self) -> None:
        """One row per validation: what the GREEDY policy emits, and how wide it explores."""
        # ``Trainer.to(device)`` moves the actor, so build the dummy where the actor lives.
        ref = self.pi.param_distribution.loc
        dummy = torch.zeros(1, self._obs_dim, dtype=ref.dtype, device=ref.device)
        param = self.pi.greedy_param(dummy)
        scalars = self.pi.policy_scalars()
        mean = float(scalars[0][0]) if scalars is not None else float("nan")
        log_std = float(scalars[1][0]) if scalars is not None else float("nan")
        log_std_clamped = float(
            np.clip(
                log_std,
                float(self.pi.param_distribution.log_std_min),
                float(self.pi.param_distribution.log_std_max),
            )
        )
        row = {
            "step": self.state.step,
            "q0": self._logical_q0(param[0]),
            "q0_sqrt": float(param[0]),
            "mlp_mean": mean,
            "mlp_log_std": log_std,
            "std": float(np.exp(log_std_clamped)),
        }
        new = not self._q0_csv.exists()
        with self._q0_csv.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(
            f"[exp08] step {row['step']:>7}  greedy Q[0] = {row['q0']:.4f}"
            f"  (sqrt {row['q0_sqrt']:.4f}, pre-squash std {row['std']:.3f})"
        )


# ======================================================================================
# Config
# ======================================================================================
def run_tag(train_steps: int, gamma: float, tau: float, lr_pi: float = LR_PI) -> str:
    """Output subdirectory encoding everything that distinguishes one run from another.

    ``init_run`` RESUMES from an existing directory, so two runs differing in schedule,
    critic horizon, reward or Q0 box must never share one -- deriving the name from the
    config makes that collision impossible. ``reward_tag()`` is exp06's, so the reward,
    box and residual anchor are encoded identically in both experiments.
    """
    return (
        f"run{train_steps // 1000}k_g{gamma:g}_tau{tau:g}_{reward_tag()}"
        f"_lapconst_lsmin{LOG_STD_MIN:g}_lrpi{lr_pi:g}"
    )


def build_cfg(
    stage: int,
    seed: int,
    train_steps: int = TRAIN_STEPS,
    gamma: float = GAMMA,
    tau: float = TAU,
    val_freq: int = VAL_FREQ,
    train_start: int = TRAIN_START,
    lr_pi: float = LR_PI,
):
    """``run_sac_fop.create_cfg`` on the q0_only controller, made lap-constant."""
    # "last", not "best": "best" only saves when a validation beats the running max, so a
    # run whose step-0 score is never beaten writes no checkpoint at all (run200k).
    cfg = create_cfg(controller=CONTROLLER, seed=seed, variant="fop", ckpt_modus="last")

    # --- schedule ---
    cfg.trainer.train_steps = train_steps
    cfg.trainer.val_freq = val_freq
    cfg.trainer.train_start = train_start
    cfg.trainer.val_num_rollouts = VAL_NUM_ROLLOUTS
    cfg.trainer.buffer_size = BUFFER_SIZE
    cfg.trainer.log.interval = LOG_INTERVAL
    cfg.trainer.batch_size = BATCH_SIZE
    cfg.trainer.update_freq = UPDATE_FREQ

    # --- critic horizon ---
    cfg.trainer.gamma = gamma
    cfg.trainer.tau = tau

    # --- actor step size: the binding constraint on how far Q[0] can travel ---
    cfg.trainer.lr_pi = lr_pi

    # --- alpha auto-tuned (exp06 measured a monotone decay, never a runaway) ---
    cfg.trainer.lr_alpha = LR_ALPHA
    cfg.trainer.init_alpha = INIT_ALPHA

    # --- THE POINT OF exp08 -------------------------------------------------------
    # (1) obs-independent high-level policy: leap-c's Mlp degenerates to a bare
    #     nn.Parameter(zeros(2)) = (mean, log_std). Zero-init + residual=True puts the
    #     untrained policy exactly at the controller default, Q[0] = 0.02.
    cfg.trainer.actor.mlp.hidden_dims = None
    cfg.trainer.actor.residual = True
    assert cfg.trainer.actor.noise == "param", "residual + parameter latch require param noise"
    # (2) exploration floor, so the two-scalar policy cannot stop exploring early.
    cfg.trainer.actor.distribution_kwargs = {"log_std_min": LOG_STD_MIN}
    # The actor's extractor is unused (the degenerate Mlp ignores its input); the critic
    # is an estimator that closes no loop, so it sees everything, min-max normalised.
    cfg.trainer.actor.extractor_name = "identity"
    cfg.trainer.critic_extractor_name = "scaling"
    # ------------------------------------------------------------------------------

    # --- curriculum stage preset (plant / mismatch) ---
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

    # --- reward: exp06's, imported rather than copied, so the two stay comparable ---
    cfg.reward = EXP06_REWARDS[sc.reward_mode]

    reach = train_steps / UPDATE_FREQ * tau
    needed = 1.0 / (1.0 - gamma)
    laps = train_steps / 330.0  # ~330 steps on a nominal lap
    updates_after_start = max(train_steps - train_start, 0) / UPDATE_FREQ
    q0_at = {
        eff: _reachable_q0(updates_after_start * lr_pi * eff) for eff in (SMOKE_ADAM_EFF, 1.0)
    }
    print(f"[exp08] stage {sc.stage}: {sc.description}")
    print(
        f"[exp08]   controller={CONTROLLER!r}, Q[0] box [0.01, 0.17], residual anchor 0.02, "
        f"CONSTANT within each lap"
    )
    print(f"[exp08]   reward_mode={sc.reward_mode!r} -> {cfg.reward}")
    print(
        f"[exp08]   train_steps={train_steps} gamma={gamma} tau={tau}"
        f"  -> critic horizon ~= {int(train_steps // UPDATE_FREQ)} updates * {tau} ="
        f" {reach:.1f} steps (gamma needs {needed:.0f}, ratio {reach / needed:.2f})"
    )
    print(
        f"[exp08]   ~{laps:.0f} laps = {laps:.0f} distinct Q[0] draws; "
        f"{int(train_steps // UPDATE_FREQ)} gradient updates (unchanged by the latch)"
    )
    # Pre-registered prediction: how far the policy mean can travel at this lr_pi, and the
    # Q[0] that reaches. The optimum sits at the box edge, so a budget whose reachable Q[0]
    # is below ~0.10 cannot beat the pure-MPC baseline no matter how good the critic is.
    print(
        f"[exp08]   lr_pi={lr_pi:g} -> {updates_after_start:.0f} post-warmup updates -> "
        f"reachable Q[0] = {q0_at[SMOKE_ADAM_EFF]:.4f} at the smoke's "
        f"{SMOKE_ADAM_EFF:.0%} Adam efficiency, {q0_at[1.0]:.4f} at the ceiling "
        f"(MPC baseline sits at Q[0] = 0.10)"
    )
    return cfg


# ======================================================================================
# Run
# ======================================================================================
def run_stage(
    stage: int,
    seed: int,
    device: torch.device,
    with_val: bool,
    fresh: bool,
    train_steps: int,
    gamma: float,
    tau: float,
    val_freq: int,
    train_start: int,
    num_threads: int,
    lr_pi: float,
) -> float:
    cfg = build_cfg(stage, seed, train_steps, gamma, tau, val_freq, train_start, lr_pi)
    out = OUTPUT_ROOT / run_tag(train_steps, gamma, tau, lr_pi) / f"stage{stage}"
    if fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    def _make_env(render_mode: str | None = None):
        return make_mismatched_env(
            render_mode=render_mode,
            cm1_scale=cfg.cm1_scale,
            cr0_scale=cfg.cr0_scale,
            cr2_scale=cfg.cr2_scale,
            max_steps=cfg.max_steps,
            reward=cfg.reward,
            randomize_params=cfg.randomize_params,
            param_noise_scale=cfg.param_noise_scale,
            random_seed=cfg.random_seed,
            randomize_init_state=cfg.randomize_init_state,
            init_state_jitter=cfg.init_state_jitter,
        )

    trainer = Exp08Trainer(
        cfg=cfg.trainer,
        val_env=_make_env(render_mode="rgb_array") if with_val else None,
        output_path=out,
        device=device,
        # float32 everywhere: leap-c casts the critic to the trainer dtype but not the
        # actor MLP, so float64 mixes Double x Float and crashes. acados stays double.
        dtype=torch.float32,
        train_env=_make_env(),
        controller=create_controller(
            CONTROLLER,
            default_controller_code_path(),
            num_threads_batch_solver=num_threads,
        ),
    )
    init_run(trainer, cfg, out)
    return trainer.run()


def main() -> None:
    p = argparse.ArgumentParser(
        description="SAC-FOP on race_car with a Q[0] held constant within each lap (exp08).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--stage", type=int, choices=list(STAGES), help="Run a single stage.")
    g.add_argument(
        "--stages",
        type=int,
        nargs="+",
        choices=list(STAGES),
        help="Run these stages, in the order given. Default: 2 then 4.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--no-val", action="store_true", help="Disable the validation env.")
    p.add_argument("--fresh", action="store_true", help="Wipe each stage dir before running.")
    p.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    p.add_argument("--val-freq", type=int, default=VAL_FREQ)
    p.add_argument("--train-start", type=int, default=TRAIN_START)
    p.add_argument("--gamma", type=float, default=GAMMA)
    p.add_argument(
        "--tau",
        type=float,
        default=TAU,
        help="Soft target-update rate. Critic horizon ~= (train_steps/update_freq) * tau.",
    )
    p.add_argument("--num-threads", type=int, default=NUM_THREADS_BATCH_SOLVER)
    p.add_argument(
        "--lr-pi",
        type=float,
        default=LR_PI,
        help=(
            "Actor learning rate. This, not the step count, bounds how far Q[0] can "
            "travel: Adam's step for a consistently-signed gradient is ~lr_pi, and the "
            "policy mean must cover ~1.34 pre-squash units just to reach the Q[0]=0.10 "
            "MPC baseline from the 0.02 anchor."
        ),
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Short pipeline check: 5000 steps, validation every 1000, train_start 500. "
            "Writes to its own run dir, so it cannot pollute a real run."
        ),
    )
    args = p.parse_args()

    train_steps, val_freq, train_start = args.train_steps, args.val_freq, args.train_start
    if args.smoke:
        train_steps, val_freq, train_start = 5_000, 1_000, 500

    stages = [args.stage] if args.stage is not None else (args.stages or [2, 4])
    device = torch.device(args.device)
    with_val = not args.no_val
    out_root = OUTPUT_ROOT / run_tag(train_steps, args.gamma, args.tau, args.lr_pi)

    failures: list[tuple[int, str]] = []
    for st in stages:
        print(f"\n{'=' * 70}\n[exp08] stage {st}  ->  {out_root / f'stage{st}'}\n{'=' * 70}")
        try:
            run_stage(
                st,
                args.seed,
                device,
                with_val,
                args.fresh,
                train_steps,
                args.gamma,
                args.tau,
                val_freq,
                train_start,
                args.num_threads,
                args.lr_pi,
            )
        except Exception as exc:  # noqa: BLE001 -- one stage must not abort the rest
            import traceback

            traceback.print_exc()
            failures.append((st, repr(exc)))
            if len(stages) == 1:
                raise
            print(f"[exp08] stage {st} FAILED, continuing to next stage: {exc}")

    if failures:
        print(f"[exp08] finished with {len(failures)} failed stage(s): {failures}")


if __name__ == "__main__":
    main()
