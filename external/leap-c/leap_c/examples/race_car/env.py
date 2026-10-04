"""Frenet-frame race-car Gymnasium environment.

State (matches the OCP exactly): ``[s, n, alpha, v, D, delta]``.
Action: ``[derD, derDelta]`` - control rates that integrate into ``D, delta`` as part of the state.

Dynamics: explicit RK4 with the same continuous expression that the OCP uses for its
``disc_dyn_expr``; this guarantees plant-model alignment up to the integrator choice
(env: 1 RK4 step per ``dt``; OCP: ``integrate_erk4`` per stage).

See ``RaceCarEnv`` below for the full observation / action / reward / termination spec.

References:
----------
- Reiter, R., Nurkanović, A., Frey, J., Diehl, M. (2023).
  "Frenet-Cartesian model representations for automotive obstacle avoidance
  within nonlinear MPC."
  European Journal of Control, Vol. 74, 100847.
  Preprint: https://arxiv.org/abs/2212.13115
  Published: https://www.sciencedirect.com/science/article/pii/S0947358023000766
- Upstream code: ``external/acados/examples/acados_python/race_cars/``
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import spaces

from leap_c.examples.race_car.bicycle_model import (
    DDELTA_MAX_DEFAULT,
    DDELTA_MIN_DEFAULT,
    DEFAULT_TRACK_FILE,
    DELTA_MAX_DEFAULT,
    DELTA_MIN_DEFAULT,
    DTHROTTLE_MAX_DEFAULT,
    DTHROTTLE_MIN_DEFAULT,
    N_MAX_DEFAULT,
    THROTTLE_MAX_DEFAULT,
    THROTTLE_MIN_DEFAULT,
    f_explicit_numpy_factory,
    frenet_to_cartesian,
    get_track,
)
from leap_c.examples.race_car.dynamics import RaceCarDynamicsParameters
from leap_c.examples.utils.matplotlib_env import MatplotlibRenderEnv
from leap_c.ocp.acados.torch import AcadosDiffMpcCtx


@dataclass(kw_only=True)
class RaceCarRewardConfig:
    """Per-term weights for the race-car step reward.

    The reward is a weighted sum of six terms. All weights are non-negative; the
    sign is built into each term. Setting a weight to ``0.0`` disables that term.

    Dense (per-step):
        ``w_progress``  -> ``+ (s_new - s_prev)``               (Option A: true arc-length)
        ``w_time``      -> ``- dt``                             (explicit time cost)
        ``w_lateral``   -> ``- n**2 * dt``                      (stay near centerline)
        ``w_slip``      -> ``- (alpha + C1*delta)**2 * dt``     (discourage drift)

    One-shot (terminal step):
        ``w_bonus``     -> ``+ 1`` when the lap terminates successfully.
        ``w_violation`` -> ``- 1`` when the episode truncates off-track.

    Flags:
        ``progress_forward_only`` -> pay ``w_progress`` only while ``v > 0``.

            Closes a reward exploit. ``s`` advances whenever ``v*cos(alpha) > 0``,
            which is ALSO true once the car has spun around (``alpha ~ pi``) and is
            driving the track in reverse (``v < 0``) -- the env's ``s > pathlength``
            termination never checks heading, so a reverse lap "completes" and
            collects the full progress reward. Because the undiscounted progress
            total is pinned by the track length (fixed 10.71 m => ~430 at
            w_progress=40), the reward then cannot tell a reverse lap from a clean
            one. Measured in exp05 stage 1 (40k steps): 3/11 validations drove up to
            50% of the lap backwards, and the run's HIGHEST-scoring validation
            (430.1) was its SLOWEST lap (7.00 s, 17.7% reversed) -- tied with a clean
            6.74 s lap that scored the same 430.1.

            Truncating on reversal does NOT fix this: the replay buffer stores only
            ``is_terminated`` (sac_fop.py:171), so a truncation leaves ``te=0`` and
            the critic target still bootstraps -- the critic never learns the episode
            ended. Withholding the dense reward is what creates an actual gradient.

            Default ``False`` keeps every existing preset/experiment bit-identical.

    NOTE: Every dense term scales linearly with ``dt``, rescale weights if ``dt`` changes

    Factory methods reproduce the wiki's documented options:
        ``.progress()``   -> Option A (default): ``ds`` per step.
        ``.lap_time(K)``  -> Option B: ``-dt`` per step plus ``+K`` on lap complete.
        ``.hybrid(c,K,Kv)`` -> Option C: ``ds - c*dt`` plus ``+K`` / ``-Kv`` terminals.
    """

    w_progress: float = 1.0
    w_time: float = 0.0
    w_bonus: float = 0.0
    w_violation: float = 0.0
    w_lateral: float = 0.0
    w_slip: float = 0.0
    progress_forward_only: bool = False

    @classmethod
    def progress(cls) -> "RaceCarRewardConfig":
        """Option A: reward is the actual arc-length progression per step."""
        return cls()

    @classmethod
    def lap_time(cls, bonus: float = 100.0) -> "RaceCarRewardConfig":
        """Option B: sparse lap-time reward (``-dt`` + ``+bonus`` on lap complete)."""
        return cls(w_progress=0.0, w_time=1.0, w_bonus=bonus)

    @classmethod
    def hybrid(
        cls,
        c: float = 0.1,
        bonus: float = 100.0,
        violation: float = 50.0,
    ) -> "RaceCarRewardConfig":
        """Option C: ``ds - c*dt`` plus terminal bonus and off-track penalty."""
        return cls(w_time=c, w_bonus=bonus, w_violation=violation)


@dataclass(kw_only=True)
class RaceCarEnvConfig:
    """Configuration for the race-car environment.

    Bounds mirror the acados example. ``init_state = [-2, 0, 0, 0, 0, 0]``
    starts the car 2 m before the start line; the curvature spline is extended backwards to keep
    this region well-defined.

    Attributes:
        track_file: Path to a whitespace-separated track file with columns
            ``(s, x, y, psi, kappa)``.
        dt: Simulation step size [s].
        n_max: Track half-width [m]; ``|n| > n_max + n_violation_margin`` truncates the episode.
        n_violation_margin: Extra tolerance [m] beyond ``n_max`` before the off-track flag fires.
        dynamics_params: Bicycle-model parameters (mass, cornering/motor/rolling coefficients).
            If ``None``, defaults to ``RaceCarDynamicsParameters()``.
        randomize_params: If ``True``, perturb ``dynamics_params`` once at ``__init__``
            (Gaussian, std = ``param_noise_scale * |value|`` per field).
        param_noise_scale: Std of the Gaussian perturbation applied to each dynamics
            parameter when ``randomize_params=True``.
        random_seed: Seed for the param-randomization RNG (only used when
            ``randomize_params=True``). Reproducible across instances.
        init_state: Nominal initial ``[s, n, alpha, v, D, delta]`` used by ``reset``.
        randomize_init_state: If ``True``, ``reset`` jitters the first three components
            of ``init_state`` (``s, n, alpha``) by ``init_state_jitter``.
        init_state_jitter: Half-widths of the per-component uniform jitter applied to
            ``(s, n, alpha)`` when ``randomize_init_state=True``.
        throttle_min, throttle_max: Hard saturation on ``D`` (throttle / duty cycle, dimensionless).
        delta_min, delta_max: Hard saturation on ``delta`` (steering angle) [rad].
        dthrottle_min, dthrottle_max: Action bounds on ``derD`` (throttle rate) [1/s].
        ddelta_min, ddelta_max: Action bounds on ``derDelta`` (steering rate) [rad/s].
        max_steps: Truncation step budget per episode.
        reward: ``RaceCarRewardConfig`` selecting per-term weights for the step reward.
            Defaults to Option A (arc-length progression).
    """

    track_file: Path = field(default_factory=lambda: DEFAULT_TRACK_FILE)
    dt: float = 0.02
    n_max: float = N_MAX_DEFAULT
    n_violation_margin: float = 0.05

    # exp07: arc-length offsets [m] at which the track curvature kappa(s + d) is appended
    # to the observation. Empty tuple = OFF, which keeps the observation exactly the 6-dim
    # Frenet state that exp02/exp04/exp06 assume -- so this field is backward compatible
    # and only exp07 turns it on.
    #
    # Why curvature and not s: on a fixed track s already determines kappa, so a preview
    # adds ZERO information -- but it changes the representation from "memorise a lookup
    # table over this track's arc length" to "react to local geometry", which is the only
    # form that transfers to another track. The MPC itself already sees the map: kappa
    # enters its own dynamics (bicycle_model.py:116) over an N=50 / T=1.0 s horizon, about
    # 1.35 m at racing speed -- so the default offsets span a comparable distance and give
    # the actor no more of the map than the controller it is tuning already has.
    curvature_preview: tuple[float, ...] = ()
    curvature_max: float = 5.0  # |kappa| bound used for the observation space (track: 4.0)
    dynamics_params: RaceCarDynamicsParameters | None = None
    randomize_params: bool = False
    param_noise_scale: float = 0.3
    random_seed: int = 0
    init_state: np.ndarray = field(
        default_factory=lambda: np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    randomize_init_state: bool = False
    init_state_jitter: tuple[float, float, float] = (0.0, 0.0, 0.0)
    throttle_min: float = THROTTLE_MIN_DEFAULT
    throttle_max: float = THROTTLE_MAX_DEFAULT
    delta_min: float = DELTA_MIN_DEFAULT
    delta_max: float = DELTA_MAX_DEFAULT
    dthrottle_min: float = DTHROTTLE_MIN_DEFAULT
    dthrottle_max: float = DTHROTTLE_MAX_DEFAULT
    ddelta_min: float = DDELTA_MIN_DEFAULT
    ddelta_max: float = DDELTA_MAX_DEFAULT
    max_steps: int = 4000
    reward: RaceCarRewardConfig = field(default_factory=RaceCarRewardConfig)


class RaceCarEnv(MatplotlibRenderEnv[np.ndarray, np.ndarray, AcadosDiffMpcCtx]):
    """One-lap Frenet-frame race-car environment matching the acados race_cars example.

    The state and observation are identical: a 6-vector ``[s, n, alpha, v, D, delta]``
    expressed in the Frenet frame aligned with the track centerline. The action is a
    2-vector of control *rates* ``[derD, derDelta]`` that integrate into the ``D``
    and ``delta`` components of the state via the bicycle model.

    Observation Space:
    ------------------
    The observation is a ``np.ndarray`` with shape ``(6,)`` and dtype ``np.float64``.
    Bounds are deliberately looser than the OCP / saturation limits so that
    observations outside the safe set remain valid under the Gymnasium spec.

    | Num | Observation                              | Min    | Max    | Units |
    |-----|------------------------------------------|--------|--------|-------|
    | 0   | s     (arc length along centerline)      | -inf   | +inf   | m     |
    | 1   | n     (lateral offset from centerline)   | -1.0   |  1.0   | m     |
    | 2   | alpha (heading offset from tangent)      | -pi    |  pi    | rad   |
    | 3   | v     (longitudinal velocity)            | -inf   | +inf   | m/s   |
    | 4   | D     (throttle / duty cycle)            | -1.5   |  1.5   | -     |
    | 5   | delta (steering angle)                   | -0.6   |  0.6   | rad   |

    NOTE: ``step`` enforces the *physical* limits every step by saturating
    ``D in [throttle_min, throttle_max]`` and ``delta in [delta_min, delta_max]``
    (defaults ``[-1, 1]`` and ``[-0.40, 0.40]`` rad, matching the OCP hard path
    constraints). The observation-space bounds are wider on purpose.

    NOTE: ``s`` starts at ``init_state[0]`` (default ``-2.0``, i.e. 2 m before the
    start line) and grows monotonically; the episode terminates when ``s`` exceeds
    the track length.

    Action Space:
    -------------
    The action is a ``np.ndarray`` with shape ``(2,)`` of control rates:

    | Num | Action                        | Min    | Max    | Units  |
    |-----|-------------------------------|--------|--------|--------|
    | 0   | derD     (throttle rate)      | -10.0  |  10.0  | 1/s    |
    | 1   | derDelta (steering rate)      |  -2.0  |   2.0  | rad/s  |

    Actions are clipped to the action-space bounds inside ``step`` and then integrated
    via one RK4 step of the same continuous dynamics that the OCP uses for its
    ``disc_dyn_expr``, ensuring plant-model alignment.

    Reward:
    -------
    The reward is a weighted sum over ``cfg.reward`` (see ``RaceCarRewardConfig``).
    Default (``progress``) is the arc-length progression ``s_new - s_prev`` per step.
    Other presets: ``lap_time`` (sparse Option B), ``hybrid`` (dense Option C with
    terminal bonus and off-track penalty).
    Individual term weights can be mixed freely for ablation sweeps.

    Terminates:
    -----------
    When ``s > pathlength`` (lap completed, ``info['task']['success'] == True``).

    Truncates:
    ----------
    - When ``|n| > n_max + n_violation_margin`` (off-track,
      ``info['task']['violation'] == True``).
    - When the step counter reaches ``cfg.max_steps``.

    Info:
    -----
    - ``task.violation`` (bool): off-track flag; cause of truncation.
    - ``task.success`` (bool): lap-completed flag; cause of termination.
    - ``step`` (int): current step index within the episode.

    Attributes:
        cfg: ``RaceCarEnvConfig`` with bounds, timestep, dynamics params, init state.
        params: ``RaceCarDynamicsParameters`` actually used by the plant. Equal to
            ``cfg.dynamics_params`` when ``cfg.randomize_params`` is ``False``;
            otherwise a Gaussian-perturbed copy sampled once at ``__init__``.
        integrator: RK4 integrator ``(x, u, dt) -> x_next`` from the same continuous
            dynamics as the OCP.
        x: Current state, or ``None`` before the first ``reset``.
        x_trajectory: List of past states recorded since the last ``reset``.
        observation_space: ``gym.spaces.Box`` described above.
        action_space: ``gym.spaces.Box`` described above.
        render_mode: ``"human"`` / ``"rgb_array"`` / ``None``.
        ctx: Last planner ``AcadosDiffMpcCtx`` (used to overlay the MPC plan when rendering).

    References:
        See module docstring for the Reiter et al. (2023) citation.
    """

    cfg: RaceCarEnvConfig
    params: RaceCarDynamicsParameters
    integrator: Callable[[np.ndarray, np.ndarray, float], np.ndarray]
    x: np.ndarray | None
    x_trajectory: list[np.ndarray]

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        render_mode: str | None = None,
        cfg: RaceCarEnvConfig | None = None,
    ) -> None:
        super().__init__(render_mode=render_mode)
        self.cfg = RaceCarEnvConfig() if cfg is None else cfg

        if self.cfg.dynamics_params is None:
            self.cfg.dynamics_params = RaceCarDynamicsParameters()

        if self.cfg.randomize_params:
            rng = np.random.default_rng(self.cfg.random_seed)
            self.params = self.cfg.dynamics_params.randomize(rng, self.cfg.param_noise_scale)
        else:
            self.params = self.cfg.dynamics_params

        self._sref, self._xref, self._yref, self._psiref, _kapparef = get_track(self.cfg.track_file)
        self._pathlength = float(self._sref[-1])

        # exp07 curvature preview: a numpy kappa(s) tiled one lap back and one lap forward,
        # so lookahead past the finish line (and the s0 = -2 start before it) stays defined.
        # Mirrors the wrap-around trick in build_curvature_spline, in numpy rather than CasADi
        # because this is evaluated per env step, not inside the solver.
        self._kappa_s = np.concatenate(
            [self._sref - self._pathlength, self._sref, self._sref + self._pathlength]
        )
        self._kappa_v = np.concatenate([_kapparef, _kapparef, _kapparef])
        self._preview = np.asarray(self.cfg.curvature_preview, dtype=np.float64)

        def _rk4_step(f, x, u, h):
            k1 = f(x, u)
            k2 = f(x + 0.5 * h * k1, u)
            k3 = f(x + 0.5 * h * k2, u)
            k4 = f(x + h * k3, u)
            return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

        self._rk4_step = _rk4_step
        self._build_integrator()

        # FINITE observation bounds (exp07, 2026-07-27). These were `[inf, 1.0, pi, inf,
        # 1.5, 0.6]`, and the two `inf` entries made any normalising extractor unusable:
        # `min_max_scaling` computes `(x - low) / (high - low)` (scale.py:38), so s and v
        # came out as `inf/inf = nan` and poisoned the whole forward pass. That is why
        # `extractor_name` had to stay "identity", which in turn fed the actor MLP raw
        # physical quantities whose ranges differ by 40x (s spans 10.7 m, n spans 0.25 m)
        # -- the conditioning problem behind exp06's Q[0] oscillation.
        #
        # Each bound is now the TRUE constraint, not a guess:
        #   s      init -2.0, episode terminates at s > pathlength (8.71) -> [-2.5, 9.0]
        #   n      episode truncates at |n| > n_max + margin = 0.17      -> [-0.25, 0.25]
        #   alpha  unbounded in principle (a spun car reaches +-pi)      -> [-pi, pi]
        #   v      no hard bound; measured max 2.26 on a fast lap        -> [-1.0, 3.0]
        #   D      HARD saturation to +-throttle_max in step()           -> [-1.0, 1.0]
        #   delta  HARD saturation to +-delta_max in step()              -> [-0.40, 0.40]
        # The previous n/D/delta bounds (1.0 / 1.5 / 0.6) were all far looser than the
        # real ones, which wasted normalisation range on states that never get there.
        obs_high = np.array(
            [
                9.0,
                self.cfg.n_max + self.cfg.n_violation_margin + 0.08,
                np.pi,
                3.0,
                self.cfg.throttle_max,
                self.cfg.delta_max,
            ],
            dtype=np.float64,
        )
        obs_low = np.array(
            [
                -2.5,
                -(self.cfg.n_max + self.cfg.n_violation_margin + 0.08),
                -np.pi,
                -1.0,
                self.cfg.throttle_min,
                self.cfg.delta_min,
            ],
            dtype=np.float64,
        )
        if self._preview.size:
            kmax = float(self.cfg.curvature_max)
            obs_high = np.concatenate([obs_high, np.full(self._preview.size, kmax)])
            obs_low = np.concatenate([obs_low, np.full(self._preview.size, -kmax)])
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float64)
        self.action_space = spaces.Box(
            low=np.array([self.cfg.dthrottle_min, self.cfg.ddelta_min], dtype=np.float64),
            high=np.array([self.cfg.dthrottle_max, self.cfg.ddelta_max], dtype=np.float64),
            dtype=np.float64,
        )

        self.x = None
        self.x_trajectory = []
        self._step = 0
        self._reset_needed = True

        # Rendering placeholders
        self._car_dot = None
        self._traj_scatter = None
        self._plan_line = None
        self.ctx: AcadosDiffMpcCtx | None = None

    def _obs(self) -> np.ndarray:
        """Observation = the 6-dim Frenet state, plus the curvature preview if enabled.

        The state MUST stay the leading 6 entries: ``RaceCarPlanner.forward`` slices
        ``obs[:, :6]`` as the MPC's initial state ``x0``, and several scripts index
        ``obs[1]`` (n) and ``obs[3]`` (v) directly.
        """
        if not self._preview.size:
            return self.x.copy()
        kappa = np.interp(float(self.x[0]) + self._preview, self._kappa_s, self._kappa_v)
        return np.concatenate([self.x, kappa])

    def _build_integrator(self) -> None:
        """Build the casadi-backed RK4 integrator from ``self.params``.

        Called once at construction. Params are fixed for the env's lifetime,
        so the integrator does not need rebuilding on reset.
        """
        vp = self.params.to_dict()
        self._c1 = float(vp["C1"])
        f_numpy = f_explicit_numpy_factory(self.cfg.track_file, vp)
        self.integrator = lambda x, u, t: self._rk4_step(f_numpy, x, u, t)

    def reset(
        self,
        state_0: np.ndarray | None = None,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        if seed is not None:
            super().reset(seed=seed)
            self.observation_space.seed(seed)
            self.action_space.seed(seed)

        if state_0 is not None:
            init_state = np.asarray(state_0, dtype=np.float64).copy()
        elif self.cfg.randomize_init_state:
            init_state = self.cfg.init_state.copy()
            jitter = np.asarray(self.cfg.init_state_jitter, dtype=np.float64)
            init_state[:3] = init_state[:3] + self.np_random.uniform(-jitter, jitter)
        else:
            init_state = self.cfg.init_state.copy()

        self.x = init_state.copy()
        self.x_trajectory = [self.x.copy()]
        self._step = 0
        self._reset_needed = False
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._reset_needed:
            raise RuntimeError("Call reset() before step().")

        action = np.clip(
            np.asarray(action, dtype=np.float64),
            self.action_space.low,
            self.action_space.high,
        )

        s_prev = float(self.x[0])
        self.x = self.integrator(self.x, action, self.cfg.dt)
        # Saturate throttle D and steering angle delta
        self.x[4] = float(np.clip(self.x[4], self.cfg.throttle_min, self.cfg.throttle_max))
        self.x[5] = float(np.clip(self.x[5], self.cfg.delta_min, self.cfg.delta_max))
        self.x_trajectory.append(self.x.copy())
        self._step += 1

        s, n, alpha, v, _, delta = self.x
        dt = self.cfg.dt

        terminated = bool(s > self._pathlength)
        off_track = bool(abs(n) > self.cfg.n_max + self.cfg.n_violation_margin)
        truncated = bool(off_track or self._step >= self.cfg.max_steps)

        rw = self.cfg.reward
        slip = alpha + self._c1 * delta
        # ds is signed by v*cos(alpha), so a spun-around car (alpha ~ pi, v < 0) still
        # advances s. Withhold the progress payout unless the car is in forward motion.
        progress = s - s_prev
        reversing = bool(rw.progress_forward_only and v <= 0.0)
        if reversing:
            progress = 0.0
        reward = (
            rw.w_progress * progress
            - rw.w_time * dt
            - rw.w_lateral * (n * n * dt)
            - rw.w_slip * (slip * slip * dt)
        )
        if terminated:
            reward += rw.w_bonus
        if off_track:
            reward -= rw.w_violation
        reward = float(reward)

        info: dict[str, Any] = {
            "task": {
                "violation": off_track,
                "success": terminated,
                "reversing": bool(v <= 0.0),
            },
            "step": self._step,
        }
        self._reset_needed = terminated or truncated
        return self._obs(), reward, terminated, truncated, info

    def _render_setup(self) -> None:
        import matplotlib.pyplot as plt

        self._fig, self._ax = plt.subplots(figsize=(8, 8))
        nx = -np.sin(self._psiref)
        ny = np.cos(self._psiref)
        inner_x = self._xref + self.cfg.n_max * nx
        inner_y = self._yref + self.cfg.n_max * ny
        outer_x = self._xref - self.cfg.n_max * nx
        outer_y = self._yref - self.cfg.n_max * ny
        self._ax.plot(self._xref, self._yref, "k--", lw=0.4, label="centerline")
        self._ax.plot(inner_x, inner_y, "k-", lw=0.6)
        self._ax.plot(outer_x, outer_y, "k-", lw=0.6)
        self._ax.set_aspect("equal")
        self._ax.set_xlabel("x [m]")
        self._ax.set_ylabel("y [m]")
        self._ax.set_title("Race car (Frenet) - Cartesian view")

        # Arc-length markers every 1 m, matching external/acados plotFcn.plotTrackProj.
        for i in range(int(self._pathlength) + 1):
            k = int(np.argmin(np.abs(self._sref - i)))
            s_k = float(self._sref[k])
            lx, ly, _ = frenet_to_cartesian(
                s_k,
                self.cfg.n_max + 0.06,
                self._sref,
                self._xref,
                self._yref,
                self._psiref,
            )
            tin_x, tin_y, _ = frenet_to_cartesian(
                s_k,
                self.cfg.n_max,
                self._sref,
                self._xref,
                self._yref,
                self._psiref,
            )
            tout_x, tout_y, _ = frenet_to_cartesian(
                s_k,
                -self.cfg.n_max,
                self._sref,
                self._xref,
                self._yref,
                self._psiref,
            )
            self._ax.plot(
                [np.asarray(tin_x).item(), np.asarray(tout_x).item()],
                [np.asarray(tin_y).item(), np.asarray(tout_y).item()],
                "k-",
                lw=0.3,
                alpha=0.5,
            )
            self._ax.text(
                np.asarray(lx).item(),
                np.asarray(ly).item(),
                f"{i}m",
                fontsize=6,
                ha="center",
                va="center",
                alpha=0.7,
            )

        # Velocity-colored trajectory scatter
        # vmin/vmax are fixed so the colorbar doesn't jump between video frames.
        self._traj_scatter = self._ax.scatter(
            [],
            [],
            c=[],
            cmap="rainbow",
            s=4,
            edgecolor="none",
            vmin=0.0,
            vmax=2.0,
            label="trajectory",
        )
        self._cbar = self._fig.colorbar(self._traj_scatter, ax=self._ax, fraction=0.035)
        self._cbar.set_label("v [m/s]")

        (self._plan_line,) = self._ax.plot([], [], "g--", lw=1.0, alpha=0.6, label="MPC plan")
        (self._car_dot,) = self._ax.plot([], [], "ro", ms=8, label="car")
        self._ax.legend(loc="upper right", fontsize=8)

    def _render_frame(self) -> None:
        if self.x is None:
            return

        traj_arr = np.asarray(self.x_trajectory)
        x_traj, y_traj, _ = frenet_to_cartesian(
            traj_arr[:, 0], traj_arr[:, 1], self._sref, self._xref, self._yref, self._psiref
        )
        v_traj = traj_arr[:, 3]
        self._traj_scatter.set_offsets(np.c_[x_traj, y_traj])
        self._traj_scatter.set_array(v_traj)

        car_x, car_y, _ = frenet_to_cartesian(
            self.x[0], self.x[1], self._sref, self._xref, self._yref, self._psiref
        )
        self._car_dot.set_data(car_x, car_y)

        if self.ctx is not None and getattr(self.ctx, "iterate", None) is not None:
            try:
                x_plan = np.asarray(self.ctx.iterate.x[0]).reshape(-1, 6)
            except Exception:
                x_plan = None
            if x_plan is not None:
                px, py, _ = frenet_to_cartesian(
                    x_plan[:, 0],
                    x_plan[:, 1],
                    self._sref,
                    self._xref,
                    self._yref,
                    self._psiref,
                )
                self._plan_line.set_data(px, py)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    env = RaceCarEnv(render_mode="human")
    obs, _ = env.reset(seed=0)
    print("init obs:", obs)
    for _ in range(50):
        obs, r, term, trunc, info = env.step(np.array([5.0, 0.0]))
        if term or trunc:
            print("terminated/truncated", info)
            break
    print("final obs:", obs)
    env.render()
    plt.show()
