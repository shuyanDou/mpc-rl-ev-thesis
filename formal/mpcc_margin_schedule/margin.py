"""Shared pieces of the 0.12 m margin experiment (PROTOCOL.md): pass rules, starts, the
straight/corner schedule rule, the observation wrapper of the schedule actor, and one lap.

The platform itself (controller, plant, fallback, start jitter) is formal/common/mpcc.py,
unchanged. This module only adds what the protocol adds on top of it.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import torch

from formal.common import mpcc as P

import common as exp12                                     # scripts/exp12 (path set by P)
from continuous_mu_oracle import ContinuousCurvatureMuPolicy, ContinuousMuConfig

EXPERIMENT = "mpcc_margin_schedule"

# ---------------------------------------------------------------------------- rules

N_MAX_MARGIN = 0.12        # pass_012 and the training violation threshold
N_MAX_TRACK = 0.17         # pass_017 (the nominal-training rule)
RULES = ("pass_012", "pass_017")
PRIMARY_RULE = "pass_012"

VALIDATION_STARTS = tuple(range(7000, 7020))               # 20, selection only
TEST_STARTS = P.NOMINAL_TEST_STARTS                         # 8000-8059, reports only

# ------------------------------------------------------------------------ schedule rule

KAPPA_LO, KAPPA_HI = 0.25, 3.75       # smoothstep gate on |kappa|
ENTRY_GAIN = 0.5                      # corner weight with a corner 1.6 m ahead, still straight
RATE = 0.01                           # largest change of the scheduled mu per 0.1 s step
PREVIEW_HERE, PREVIEW_FAR = 6, 6 + len(exp12.CURVATURE_PREVIEW) - 1   # obs columns 6 and 10
HAND_SCHEDULES = ((0.135, 0.115), (0.140, 0.115))

# The schedule actor's observation: the 11 environment entries, then the lap's (mu_s, mu_c)
# and the previous scheduled mu (the rate limit's state).
OBS_ENV = 11
COL_MU_S, COL_MU_C, COL_PREV = 11, 12, 13
OBS_AUG = 14
AUG_BOUNDS = (0.09, 0.16)             # observation bounds of the three added entries (scaling)


def hand_schedule_policy(controller, mu_s: float, mu_c: float) -> ContinuousCurvatureMuPolicy:
    """The development hand schedule (exp13 task 1), unchanged: a NEW object for every lap."""
    cfg = ContinuousMuConfig(base_mu=mu_s, peak_mu=mu_c, kappa_lo=KAPPA_LO, kappa_hi=KAPPA_HI,
                             entry_gain=ENTRY_GAIN, max_delta_mu=RATE)
    return ContinuousCurvatureMuPolicy(controller, cfg)


def _smoothstep(x: float) -> float:
    z = min(max((x - KAPPA_LO) / (KAPPA_HI - KAPPA_LO), 0.0), 1.0)
    return z * z * (3.0 - 2.0 * z)


def corner_weight(obs) -> float:
    """c_t of PROTOCOL.md: 0 on a straight, 0.5 with a corner 1.6 m ahead, 1 in a corner.

    Same arithmetic as ``ContinuousCurvatureMuPolicy.target`` (float32 inputs, Python floats).
    """
    s = float(np.float32(obs[0]))
    if s <= 0.0:
        return 0.0
    here = _smoothstep(abs(float(np.float32(obs[PREVIEW_HERE]))))
    far = _smoothstep(abs(float(np.float32(obs[PREVIEW_FAR]))))
    return far * (ENTRY_GAIN + (1.0 - ENTRY_GAIN) * here)


def scheduled_mu(mu_s: float, mu_c: float, obs, previous: float) -> float:
    """Rate-limited schedule value for one step (the hand schedule's update, in numpy)."""
    target = mu_s + (mu_c - mu_s) * corner_weight(obs)
    return previous + float(np.clip(target - previous, -RATE, RATE))


def corner_weight_torch(obs: torch.Tensor) -> torch.Tensor:
    """``corner_weight`` for a batch of observations, shape (B, 1)."""
    def smooth(x):
        z = ((x - KAPPA_LO) / (KAPPA_HI - KAPPA_LO)).clamp(0.0, 1.0)
        return z * z * (3.0 - 2.0 * z)
    here = smooth(obs[:, PREVIEW_HERE:PREVIEW_HERE + 1].abs())
    far = smooth(obs[:, PREVIEW_FAR:PREVIEW_FAR + 1].abs())
    c = far * (ENTRY_GAIN + (1.0 - ENTRY_GAIN) * here)
    return torch.where(obs[:, 0:1] <= 0.0, torch.zeros_like(c), c)


def scheduled_mu_torch(backbone: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Rate-limited schedule for a batch: ``backbone`` (B, 2) = (mu_s, mu_c), obs (B, 14)."""
    c = corner_weight_torch(obs)
    target = backbone[:, 0:1] + (backbone[:, 1:2] - backbone[:, 0:1]) * c
    previous = obs[:, COL_PREV:COL_PREV + 1]
    return previous + (target - previous).clamp(-RATE, RATE)


class ScheduleObsWrapper(gym.Wrapper):
    """Appends the lap's (mu_s, mu_c) and the previous scheduled mu to the observation.

    ``backbone_source()`` returns the (mu_s, mu_c) of a new lap; it is called once per reset.
    The wrapper keeps the rate limit's state itself: after every step it stores the scheduled
    mu of that step, computed from the observation the actor saw, so the actor (which computes
    the same value from the observation) and the wrapper never disagree on it.
    """

    def __init__(self, env: gym.Env, backbone_source) -> None:
        super().__init__(env)
        self.backbone_source = backbone_source
        low = np.concatenate([np.asarray(env.observation_space.low, dtype=np.float64),
                              np.full(3, AUG_BOUNDS[0])])
        high = np.concatenate([np.asarray(env.observation_space.high, dtype=np.float64),
                               np.full(3, AUG_BOUNDS[1])])
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float64)
        self._backbone = (math.nan, math.nan)
        self._previous = math.nan
        self._obs = None

    @property
    def plant(self):
        return self.env.plant

    def _augment(self, obs) -> np.ndarray:
        self._obs = np.asarray(obs, dtype=np.float64)
        return np.concatenate([self._obs, [self._backbone[0], self._backbone[1],
                                           self._previous]])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        mu_s, mu_c = (float(x) for x in self.backbone_source())
        self._backbone = (mu_s, mu_c)
        self._previous = mu_s
        return self._augment(obs), info

    def step(self, action):
        self._previous = scheduled_mu(self._backbone[0], self._backbone[1], self._obs,
                                      self._previous)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs), reward, terminated, truncated, info


def find_task_wrapper(env):
    """The exp12 ``ExpTaskWrapper`` inside ``env`` (holds the sub-step |n| limit)."""
    e = env
    while e is not None:
        if isinstance(e, exp12.ExpTaskWrapper):
            return e
        e = getattr(e, "env", None)
    raise ValueError("no ExpTaskWrapper in this env")


def make_train_env(seed: int):
    """Training env: nominal car, jittered starts, a sub-step beyond 0.12 m ends the episode."""
    env = P.make_perturbed_env(P.NOMINAL, P.INIT_JITTER, seed=seed)
    env.hard_substep_failure = True
    env.hard_n_max = N_MAX_MARGIN
    return env


# ----------------------------------------------------------------------- one lap

def lap_record(result: dict, rows: list[dict], seed: int) -> dict:
    """formal/common/mpcc.py's lap record plus both pass rules of this protocol."""
    rec = P.lap_record(result, rows, seed)
    rec["pass_017"] = bool(rec["passed"])
    rec["pass_012"] = bool(rec["passed"]) and float(rec["max_abs_n"]) <= N_MAX_MARGIN
    return rec


def drive(controller, fallback, seed: int, mu: float | None = None, policy=None,
          backbone=None, save_rows: bool = False):
    """One evaluation lap from ``seed`` on the nominal car.

    Exactly one of ``mu`` (constant), ``policy`` (an object with the leap-c actor call
    signature) is given. ``backbone`` = (mu_s, mu_c) wraps the env for a schedule actor.
    """
    env = P.make_start_env(seed)
    if backbone is not None:
        env = ScheduleObsWrapper(env, lambda: backbone)
    if policy is None:
        result, rows = exp12.rollout(controller, mu=mu, fallback=fallback, env=env, seed=seed,
                                     diagnostics=False)
    else:
        result, rows = exp12.rollout(controller, policy=policy, fallback=fallback, env=env,
                                     seed=seed, diagnostics=False)
    rec = lap_record(result, rows, seed)
    return (rec, rows) if save_rows else rec


def summarise(laps: list[dict], rule: str) -> dict:
    """``P.summarise`` with ``passed`` replaced by the given rule."""
    return P.summarise([dict(r, passed=r[rule]) for r in laps])


def selection_key(summary: dict) -> tuple:
    return P.selection_key(summary)


def configure_evaluation() -> dict:
    """Process switches of every evaluation lap: the platform's, and a sub-step beyond 0.17 m
    ends the lap, as in the nominal training's validation laps. Passing laps never reach
    0.17 m, so this changes no passing lap."""
    switches = P.configure()
    exp12.HARD_SUBSTEP_FAILURE = True
    torch.set_num_threads(1)
    return switches
