"""The E5 actor: a straight/corner schedule backbone plus a network residual (PROTOCOL.md).

    every lap:   (mu_s, mu_c) from the backbone distribution, held (the env wrapper stores them)
    every step:  mu_sched = rate-limited mu_s + (mu_c - mu_s) c_t        (margin.scheduled_mu)
                 delta    = residual network(n, alpha, v, 5 curvatures, mu_s, mu_c) in [-0.01, 0.01]
                 mu_t     = mu_sched + delta  ->  MPC  ->  control

Drop-in for leap-c's ``HierachicalMPCActor`` as the exp12 trainer uses it: same call
signature and output, ``controller``, ``mlp`` (all trainable parameters, for the gradient
diagnostics) and ``param_distribution.scale`` (ones: ``log_prob`` is returned directly in the
box-normalised coordinate z, summed over the three action dimensions).

Which (mu_s, mu_c) a call uses:
  * ``resample_backbone=True`` (the trainer's current-state call of an update): a fresh
    reparameterised draw; ``last_backbone`` keeps it for the critic of the actor loss;
  * otherwise the values in the observation (the lap's latched draw in training, the means in
    validation, or any values a test wants, e.g. the swapped backbone).
The log-probability always includes the backbone term, evaluated at the values used, as the
global actor of the nominal training did for its per-lap mu.
"""

from __future__ import annotations

from math import log, pi as PI

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from torch.nn.functional import softplus

from leap_c.torch.nn.bounded_distributions import SquashedGaussian
from leap_c.torch.nn.mlp import Mlp, MlpConfig
from leap_c.torch.nn.scale import min_max_scaling
from leap_c.torch.rl.mpc_actor import StochasticMPCActorOutput

from formal.mpcc_margin_schedule import margin as M

BACKBONE_BOX = (0.105, 0.145)
RESIDUAL_BOUND = 0.01
# n, heading error, v, 5 curvatures (observation columns), then the lap's mu_s, mu_c
RESIDUAL_OBS_COLUMNS = (1, 2, 3, 6, 7, 8, 9, 10)
N_RESIDUAL_INPUTS = len(RESIDUAL_OBS_COLUMNS) + 2
HIDDEN = (256, 256, 256)


class _UnitScale(nn.Module):
    """Stands in for ``param_distribution``: the trainer adds log(scale) = 0."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(1))


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(2))       # pre-squash; 0 -> box centre 0.125
        self.log_std = nn.Parameter(torch.zeros(2))
        lo, hi = BACKBONE_BOX
        self.dist = SquashedGaussian(spaces.Box(low=np.full(2, lo), high=np.full(2, hi)))


class ScheduleResidualActor(nn.Module):
    def __init__(self, controller, observation_space: spaces.Box) -> None:
        super().__init__()
        if observation_space.shape[0] != M.OBS_AUG:
            raise ValueError("the schedule actor needs the 14-entry wrapped observation")
        self.controller = controller
        self.observation_space = observation_space
        self.backbone = Backbone()
        self.residual = Mlp(input_sizes=N_RESIDUAL_INPUTS, output_sizes=(1, 1),
                            mlp_cfg=MlpConfig(hidden_dims=HIDDEN, activation="relu",
                                              weight_init="orthogonal"))
        last = [m for m in self.residual.mlp if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():                           # delta = 0, log std 0, in every state
            last.weight.zero_()
            last.bias.zero_()
        self.delta_dist = SquashedGaussian(
            spaces.Box(low=np.array([-RESIDUAL_BOUND]), high=np.array([RESIDUAL_BOUND])))
        self.mlp = nn.ModuleDict(dict(backbone=self.backbone, residual=self.residual))
        self.param_distribution = _UnitScale()
        self.residual_off = False
        self.last_backbone: torch.Tensor | None = None

    # ------------------------------------------------------------------ backbone
    @torch.no_grad()
    def backbone_mean(self) -> tuple[float, float]:
        b, _, _ = self.backbone.dist(self.backbone.mean[None], deterministic=True)
        return tuple(float(x) for x in b[0])

    @torch.no_grad()
    def sample_backbone(self) -> tuple[float, float]:
        b, _, _ = self.backbone.dist(self.backbone.mean[None], self.backbone.log_std[None])
        return tuple(float(x) for x in b[0])

    def _backbone_log_prob_z(self, b: torch.Tensor) -> torch.Tensor:
        """log density of given (mu_s, mu_c) in the box-normalised coordinate, (B, 1)."""
        d = self.backbone.dist
        u = (b - d.loc) / (d.scale * (1.0 - 2.0 * d.padding))
        y = torch.atanh(u.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        log_std = self.backbone.log_std.clamp(d.log_std_min, d.log_std_max)
        std = log_std.exp()
        lp = -0.5 * ((y - self.backbone.mean) / std).square() - log_std - 0.5 * log(2.0 * PI)
        lp = lp - 2.0 * (log(2.0) - y - softplus(-2.0 * y))
        return lp.sum(-1, keepdim=True)

    # ------------------------------------------------------------------ residual
    def _residual_features(self, obs: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        scaled = min_max_scaling(obs, self.observation_space)
        cols = list(RESIDUAL_OBS_COLUMNS)
        lo, hi = M.AUG_BOUNDS
        return torch.cat([scaled[:, cols], (b - lo) / (hi - lo)], dim=1)

    # ------------------------------------------------------------------ forward
    def forward(self, obs: torch.Tensor, ctx=None, deterministic: bool = False,
                only_param: bool = False, resample_backbone: bool = False
                ) -> StochasticMPCActorOutput:
        n = obs.shape[0]
        stats = {}
        if resample_backbone and not deterministic:
            mean = self.backbone.mean.expand(n, 2)
            log_std = self.backbone.log_std.expand(n, 2)
            b, lp_b, _ = self.backbone.dist(mean, log_std)
            lp_b = lp_b + self.backbone.dist.scale.log().sum()       # physical -> z
            self.last_backbone = b
        else:
            b = obs[:, M.COL_MU_S:M.COL_PREV]
            lp_b = None if deterministic else self._backbone_log_prob_z(b)
        mu_sched = M.scheduled_mu_torch(b, obs)
        if self.residual_off:
            delta = torch.zeros_like(mu_sched)
            lp_d = torch.zeros_like(mu_sched)
        else:
            d_mean, d_log_std = self.residual(self._residual_features(obs, b))
            delta, lp_d, d_stats = self.delta_dist(
                d_mean, None if deterministic else d_log_std, deterministic=deterministic)
            lp_d = lp_d + self.delta_dist.scale.log().sum()
            stats |= {f"residual_{k}": v for k, v in d_stats.items()}
        param = mu_sched + delta
        if deterministic:
            log_prob = torch.zeros_like(param)
        else:
            log_prob = lp_b + lp_d
        stats |= dict(backbone_mu_s=float(b[:, 0].mean()), backbone_mu_c=float(b[:, 1].mean()),
                      residual_abs_mean=float(delta.detach().abs().mean()))
        if only_param:
            return StochasticMPCActorOutput(param, log_prob, stats)
        ctx, action = self.controller(obs, param, ctx=ctx)
        if ctx.log is not None:
            stats |= ctx.log
        return StochasticMPCActorOutput(param, log_prob, stats, action, ctx.status, ctx)
