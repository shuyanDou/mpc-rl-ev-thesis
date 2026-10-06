"""SAC-FOP train loop: exp10's P0 fixes, plus exp11's plan 5/7/9/12 additions.

Structurally this is still upstream ``SacFopTrainer.train_loop``. Every deviation is marked
with the section it implements -- ``N`` for the exp09 P0 checklist that exp10 executed, and
``plan N`` for the exp11 plan. Nothing in ``leap_c/`` is modified.

Replay tuple (7.1 / 7.2 / 18 / plan 5):
    (obs, executed_action, reward, obs_prime, done_for_value, kind, ctx_executed, meta)

``kind``: 0 non-terminal, 1 completion, 2 violation, 3 timeout. Failure transitions are kept.
``meta`` is a dict of scalars -- collated to a TensorDict -- carrying everything plan 5 asks
to record: the mu actually executed, the deterministic mu at the same state, the previous mu,
both solver statuses, the KKT residual, the plant's ``a_lat``, ``|n|``, the fallback flag, and
episode/step identity. It also carries the risk label, which is written RETROACTIVELY: when a
violation happens, the preceding ``RISK_HORIZON`` transitions are relabelled in place. That is
the only field in the buffer that is not final at insertion time, and it is mutated rather than
re-inserted so no transition is ever duplicated (plan 7).
"""
from common import *
from boundary import (StratifiedReplayBuffer, RiskModel, risk_metrics,
                      RunUpLabeller, transition_tags, is_risk_event)
from leap_c.torch.rl.sac_fop import SacFopTrainer
from leap_c.torch.rl.mpc_actor import StochasticMPCActorOutput
from leap_c.torch.rl.utils import soft_target_update
from leap_c.torch.utils.seed import mk_seed
from leap_c.utils.gym import seed_env
from leap_c.examples.race_car.bicycle_model import N_MAX_DEFAULT
from pair_supervision import PairDataset, PairLossMode, pair_critic_loss
from typing import Generator
import collections
import torch.nn.functional as F

KIND_NONTERMINAL, KIND_COMPLETION, KIND_VIOLATION, KIND_TIMEOUT = 0., 1., 2., 3.

# Diagnostics that only the current-state solve produces; NaN on an update that skipped it.
CURRENT_STATE_KEYS = (
    'entropy_mu', 'entropy_z', 'normalized_entropy_z', 'entropy_gap_z', 'mu_mean', 'mu_std',
    'physical_dudp_norm', 'physical_dudp_zero_fraction', 'dudp_nonzero_fraction',
    'dudp_norm_median', 'dudp_norm_max', 'solver_failure_fraction', 'actor_kept_fraction',
    'both_active_fraction', 'actor_dropped_by_active_set', 'actor_dropped_by_kkt',
    'batch_kkt_stat_max', 'batch_kkt_stat_median')

# plan 5: the fixed key set of the replay meta dict. Fixed because the collate turns it into a
# TensorDict -- a key missing from one transition would make the batch inhomogeneous, and a key
# that only appears later would be as invisible as the CSV-header columns exp10 lost.
META_FIELDS = (
    'mu_sampled', 'mu_deterministic', 'previous_mu',
    'primary_status', 'executed_status', 'kkt_stat',
    'max_abs_a_lat', 'a_lat_excess', 'a_lat_violation',
    'max_abs_n', 'nominal_violation', 'near_boundary',
    'fallback_used', 'episode_id', 'step_id', 'global_step',
    'risk_label', 'steps_to_violation',
)


def batch_kkt_stat(controller, batch_size: int) -> np.ndarray:
    """Per-sample stationarity residual of the last batch solve.

    Measured at 0.1% of one 64-sample batch solve, so this is taken for every sample rather
    than for element 0 as in exp10's ``solver_residuals``.
    """
    planner = controller.planner if hasattr(controller, 'planner') else controller
    solvers = planner.diff_mpc.diff_mpc_fun.forward_batch_solver.ocp_solvers
    out = np.full(batch_size, np.nan)
    for i in range(min(batch_size, len(solvers))):
        try:
            out[i] = float(np.asarray(solvers[i].get_residuals(), dtype=float).reshape(-1)[0])
        except Exception:
            pass
    return out


def simultaneous_active(ctx, n_horizon: int, tol: float = 1e-3) -> np.ndarray:
    """Per-sample flag: are the grip AND contouring constraints active in the same plan?

    This is the exact configuration exp10's sensitivity audit found the analytic ``du/dmu``
    failing in -- at mu = 0.085 only 2 of 6 probe states were usable and 18 of 42 finite
    difference comparisons pointed the wrong way, and the states where that happened were the
    ones where ``a_lat`` and ``e_c`` reached their bounds together. Both are SOFT constraints,
    so "active" means the slack is being paid, which is visible in the iterate itself -- no
    extra solver call.
    """
    x = np.asarray(ctx.iterate.x).reshape(-1, n_horizon + 1, NX_MPCC_V2)
    v, d, delta, e_c = x[:, :, 3], x[:, :, 4], x[:, :, 5], x[:, :, 1]
    vp = VEHICLE_PARAMS_DEFAULT
    fxd = (vp['Cm1'] - vp['Cm2'] * v) * d - vp['Cr2'] * v * v - vp['Cr0'] * np.tanh(5 * v)
    a_lat = vp['C2'] * v * v * delta + fxd * np.sin(vp['C1'] * delta) / vp['m']
    grip = (np.abs(a_lat) >= ALAT_MAX - tol).any(axis=1)
    contour = (np.abs(e_c) >= N_MAX_DEFAULT - tol).any(axis=1)
    return grip & contour


class StateActorTrainer(SacFopTrainer):
    """Attributes set from the runner script (they are not part of SacFopTrainerConfig):

    fallback            ``Fallback`` armed in front of ``env.step``                     (18)
    actor_start_step    environment step before which actor+alpha stay frozen           (13)
    critic_min_updates  critic gradient updates required before that release            (13)
    policy_delay        actor/alpha update once every N critic updates                  (14)
    risk                ``RiskModel`` or None                                      (plan 9)
    risk_optim          its optimiser
    lambda_risk         weight of the risk term in the actor loss                  (plan 9)
    risk_start_step     environment step from which the risk term enters that loss  (plan 9)
    mask_simultaneous_active  drop task-gradient samples in the known-bad active set (plan 12)
    kkt_mask_tol        drop task-gradient samples whose stationarity residual exceeds this (plan 12)
    skip_frozen_actor_solve  skip the current-state batch solve while the actor is frozen (stage 1)
    episode_id_base     first online episode id; keeps online ids disjoint from the prefill's
    """

    fallback: Fallback | None = None
    actor_start_step: int = 0
    critic_min_updates: int = 0
    policy_delay: int = 1
    risk_optim = None
    lambda_risk: float = 0.0
    risk_start_step: int = 0
    mask_simultaneous_active: bool = False
    skip_frozen_actor_solve: bool = False
    actor_terms: str = 'all'            # 'all' | 'entropy_only' | 'q_only' (diagnostic, docs/07)
    kkt_mask_tol: float = float('inf')
    episode_id_base: int = 0
    # Optional, static same-state counterfactual data. These defaults make the old training
    # path unchanged when no --pair-data is supplied by smoke.py.
    pair_buffer: PairDataset | None = None
    pair_weight: float = 0.0
    pair_batch_size: int = 0
    pair_loss_mode: PairLossMode = 'slope'
    pair_target_scale: float = 1.0
    # A second pair replay carries discontinuous safety cliffs. It is deliberately separate
    # from the smooth secants: magnitude regression on a completion/failure jump is not a local
    # derivative target, while its ordering is valid information for the critic.
    cliff_pair_buffer: PairDataset | None = None
    cliff_pair_weight: float = 0.0
    cliff_pair_batch_size: int = 0
    cliff_pair_target_scale: float = 1.0
    # task1_r2 (exp13.md remedy 2): periodic on-policy pair refresh. 0 = off (old behaviour).
    refresh_every: int = 0
    refresh_states: int = 0
    refresh_h: float = 0.01
    refresh_mu_box: tuple = (0.0, 1.0)
    refresh_cliff: bool = True
    risk_online: bool = True            # task1_r2: False = frozen pretrained safety critic
    # task1_r2 aligned reward: a fallback step is an acceptance failure, so it ends the episode
    # with the off-track penalty (the sub-step |n| part lives in ExpTaskWrapper).
    fallback_is_failure: bool = False
    fallback_penalty: float = 0.0
    # formal/mpcc_margin_schedule (2026-10-06): keyword arguments of the CURRENT-state actor
    # call of an update (the one whose output feeds the actor and alpha losses). Empty = the
    # old call. A schedule actor uses it to redraw its per-lap parameters at that call only.
    current_state_pi_kwargs: dict = {}

    # ``risk`` deliberately has NO class-level default. ``Trainer`` is an ``nn.Module``, so
    # ``trainer.risk = RiskModel(...)`` stores the module in ``self._modules`` -- but a class
    # attribute ``risk = None`` would satisfy ordinary attribute lookup, so ``self.risk`` would
    # keep returning None and ``nn.Module.__getattr__`` (which is the thing that reads
    # ``_modules``) would never run. The placeholder below is registered in ``_modules``
    # instead, which both resolves before assignment and lets the module be swapped in later.
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.add_module('risk', None)

    # -------------------------------------------------- plan 9: checkpointing the risk head

    @property
    def optimizers(self):
        """Upstream returns [q, pi, alpha]; the risk optimiser has to be added or a resumed
        run would restart its Adam moments from zero while its weights carried on."""
        base = list(super().optimizers)
        if self.risk_optim is not None:
            base.append(self.risk_optim)
        return base

    def periodic_ckpt_modules(self) -> list[str]:
        base = super().periodic_ckpt_modules()
        return (base + ['risk']) if self.risk is not None else base

    # ------------------------------------------------------------------ helpers (unchanged)

    def bellman_target(self, r: torch.Tensor, done_for_value: torch.Tensor,
                       q_next_min: torch.Tensor, log_p_z_next: torch.Tensor,
                       alpha: float) -> torch.Tensor:
        """7.3: y = r + gamma*(Q' - alpha*H') for a normal transition, y = r for a value terminal.

        ``done_for_value`` is 1 for completion, off-track violation and timeout alike, so a
        failure step's target contains neither the next-state Q nor the next-state entropy.
        """
        factor = self.cfg.entropy_reward_bonus / self.entropy_norm
        q_target = q_next_min - alpha * log_p_z_next * factor
        return r[:, None] + self.cfg.gamma * (1 - done_for_value[:, None]) * q_target

    def actor_critic_obs(self, o: torch.Tensor) -> torch.Tensor:
        """Observation the critic sees in the ACTOR loss. Identity unless overridden.

        formal/mpcc_margin_schedule: a schedule actor whose per-lap parameters are part of the
        observation redraws them in the current-state call; the critic must then score the
        redrawn values, not the ones stored in the replay.
        """
        return o

    def _log_scale(self) -> torch.Tensor:
        """9: log|d mu / d z| for the physical <-> box-normalised change of variables."""
        return torch.log(self.pi.param_distribution.scale).sum()

    # --------------------------------------------------------- plan 5: replay bookkeeping

    def _new_episode(self) -> None:
        self._episode_id = getattr(self, '_episode_id', self.episode_id_base - 1) + 1
        self._episode_step = 0
        self._previous_mu = float('nan')
        if not hasattr(self, '_labeller'):
            self._labeller = RunUpLabeller(RISK_HORIZON)
        self._labeller.new_episode()

    def _put(self, data, meta: dict) -> None:
        if isinstance(self.buffer, StratifiedReplayBuffer):
            self.buffer.put(data, tags=transition_tags(meta, data[5] == KIND_VIOLATION))
        else:
            self.buffer.put(data)

    # ------------------------------------------------------------------------ train loop

    def train_loop(self) -> Generator[tuple[int, float], None, None]:
        is_terminated = is_truncated = True
        policy_state = None
        obs = None
        self.critic_updates = 0
        self.actor_updates = 0
        self.alpha_updates = 0
        self.risk_updates = 0
        self._new_episode()
        n_horizon = int(self.pi.controller.planner.cfg.N_horizon)

        self._last_refresh = self.actor_start_step
        while True:
            if is_terminated or is_truncated:
                # task1_r2: refresh same-state pairs around the CURRENT mu(s), at an episode
                # boundary so no live episode is interrupted.
                if (self.refresh_every and self.state.step >= self.actor_start_step
                        and self.state.step - self._last_refresh >= self.refresh_every):
                    from t1r2_refresh import refresh_pairs
                    refresh_pairs(self, since_step=self._last_refresh)
                    self._last_refresh = self.state.step
                obs, _ = seed_env(self.train_env, mk_seed(self.rng), {"mode": "train"})
                policy_state = None
                is_terminated = is_truncated = False
                if self.fallback is not None:
                    self.fallback.reset()
                self._new_episode()

            obs_batched = self.buffer.collate([obs])

            with torch.no_grad():
                pi_output: StochasticMPCActorOutput = self.pi(
                    obs_batched, policy_state, deterministic=False
                )
                # plan 5: the deterministic mu at the SAME state, for free -- only_param skips
                # the controller entirely, so this is one extractor + MLP pass, no solve.
                mu_det = float(self.pi(obs_batched, deterministic=True, only_param=True
                                       ).param.cpu().numpy()[0, 0])
            primary_action = pi_output.action.cpu().numpy()[0]  # type:ignore
            param = pi_output.param.cpu().numpy()[0]
            primary_status = int(np.asarray(pi_output.ctx.status).reshape(-1)[0])
            kkt_stat = float(batch_kkt_stat(self.pi.controller, 1)[0])

            # 18: do not push a non-converged iterate into the plant. `ctx_exec` is the plan
            # actually being followed, so replay warm starts match deployment.
            if self.fallback is not None:
                action, ctx_exec, fb = self.fallback.resolve(
                    obs, primary_status, primary_action, pi_output.ctx, ctx_before=policy_state)
            else:
                action, ctx_exec = primary_action, pi_output.ctx
                fb = dict(fallback_used=0, fallback_type='none', fallback_status=-1)

            self.report_stats("train_trajectory", {"param": param, "action": action}, verbose=True)
            self.report_stats("train_policy_rollout", pi_output.stats, verbose=True)

            obs_prime, reward, is_terminated, is_truncated, info = self.train_env.step(action)
            exp = info["exp"]
            if self.fallback_is_failure and fb['fallback_used'] and not exp['violation']:
                reward = float(reward) - self.fallback_penalty
                exp['violation'] = True
                exp['done_for_value'] = True
                is_terminated, is_truncated = False, True

            # 6.2 / 7.1: an explicit failure taxonomy instead of raw `is_terminated`.
            violation = bool(exp["violation"])
            timeout = bool(exp["timeout"])
            done_for_value = bool(is_terminated or violation or timeout)
            kind = (KIND_COMPLETION if is_terminated else
                    KIND_VIOLATION if violation else
                    KIND_TIMEOUT if timeout else KIND_NONTERMINAL)

            self._episode_step += 1
            meta = {
                'mu_sampled': float(param[0]),
                'mu_deterministic': mu_det,
                'previous_mu': self._previous_mu,
                'primary_status': float(primary_status),
                'executed_status': float(0 if not fb['fallback_used'] else fb['fallback_status']),
                'kkt_stat': kkt_stat,
                'max_abs_a_lat': float(exp['max_abs_a_lat']),
                'a_lat_excess': float(exp['a_lat_excess']),
                'a_lat_violation': float(exp['a_lat_violation']),
                'max_abs_n': float(exp['max_abs_n_substep']),
                'nominal_violation': float(exp['nominal_boundary_violation']),
                'near_boundary': float(exp['near_boundary']),
                'fallback_used': float(fb['fallback_used']),
                'episode_id': float(self._episode_id),
                'step_id': float(self._episode_step),
                'global_step': float(self.state.step),
                'risk_label': 0.0,
                'steps_to_violation': float(RISK_HORIZON + 1),
            }
            assert set(meta) == set(META_FIELDS), sorted(set(meta) ^ set(META_FIELDS))

            # 7.2: violation and timeout transitions are stored, not dropped.
            data = (obs, action, reward, obs_prime, float(done_for_value), kind, ctx_exec, meta)
            if is_risk_event(meta, violation):
                # plan 9: an event is off-track OR a grip violation. The event step itself is
                # a positive at distance 0, and its run-up is relabelled before insertion so
                # the tags below are already correct.
                meta['risk_label'] = 1.0
                meta['steps_to_violation'] = 0.0
                tagged = self._labeller.on_violation(self.buffer)
            else:
                tagged = 0
            self._put(data, meta)
            self._labeller.append(meta, data)
            self._previous_mu = float(param[0])

            if "episode" in info or "task" in info:
                self.report_stats("train", info.get("episode", {}) | info.get("task", {}))
            self.report_stats("train_step", {
                "primary_solver_failed": float(primary_status != 0),
                "fallback_used": float(fb["fallback_used"]),
                "done_for_value": float(done_for_value),
                "violation": float(violation), "timeout": float(timeout),
                "nominal_boundary_violation": float(exp["nominal_boundary_violation"]),
                "max_abs_n_substep": exp["max_abs_n_substep"],
                # 19 / plan 9: the labels the risk head is trained on.
                "solver_failure_label": float(primary_status != 0),
                "a_lat_violation": float(exp["a_lat_violation"]),
                "max_abs_a_lat": float(exp["max_abs_a_lat"]),
                "near_boundary": float(exp["near_boundary"]),
                "run_up_steps_tagged": float(tagged),
                "mu_sampled": float(param[0]),
                "mu_deterministic": mu_det,
            })
            if "train_episode" in info:
                self.report_stats("train_episode", info["train_episode"], with_smoothing=False)

            obs = obs_prime
            policy_state = ctx_exec

            if (
                self.state.step >= self.cfg.train_start
                and len(self.buffer) >= self.cfg.batch_size
                and self.state.step % self.cfg.update_freq == 0
            ):
                batch = self.buffer.sample(self.cfg.batch_size)
                o, a, r, o_prime, dfv, kind_b, ps_sol, meta_b = batch

                # 14: decided BEFORE the solves -- it depends only on counters -- so that a frozen
                # actor can skip the current-state solve (skip_frozen_actor_solve).
                train_actor = (
                    self.state.step >= self.actor_start_step
                    and self.critic_updates >= self.critic_min_updates
                    and self.critic_updates % self.policy_delay == 0
                )
                n_b = int(o.shape[0])
                # The current-state solve feeds ONLY the actor, alpha and their diagnostics; the
                # critic target needs the next-state solve and the risk head needs none. With the
                # actor frozen (plan 7 stage 1) it is half of every update's cost for nothing.
                current = train_actor or not self.skip_frozen_actor_solve
                if current:
                    # 15: the current state is the SAME time index, so the horizon must not shift.
                    with no_shift(self.pi.controller):
                        pi_o = self.pi(o, ps_sol, **self.current_state_pi_kwargs)
                    batch_kkt = batch_kkt_stat(self.pi.controller, n_b)
                    both_active = simultaneous_active(pi_o.ctx, n_horizon)
                else:
                    pi_o = None
                    batch_kkt = np.full(n_b, np.nan)
                    both_active = np.zeros(n_b, dtype=bool)
                with torch.no_grad():
                    # The next state IS one step ahead, so here shifting is correct.
                    pi_o_prime = self.pi(o_prime, ps_sol)

                pi_o_stats = pi_o.stats if current else {}

                if current:
                    dudp = self.pi.controller.jacobian_action_param(ctx=pi_o.ctx)
                    status_o = np.asarray(pi_o.status).reshape(-1) == 0
                    finite_a = torch.isfinite(pi_o.action).all(dim=-1).cpu().numpy()
                else:
                    dudp = np.full((n_b, NU_MPCC_V2, 1), np.nan)
                    status_o = np.ones(n_b, dtype=bool)
                    finite_a = np.ones(n_b, dtype=bool)
                dudp_norm = np.linalg.matrix_norm(dudp)
                zero_grads = np.isclose(dudp_norm, 0.0)
                finite_jac = np.isfinite(dudp).all(axis=(1, 2))

                status_op = np.asarray(pi_o_prime.status).reshape(-1) == 0
                finite_ap = torch.isfinite(pi_o_prime.action).all(dim=-1).cpu().numpy()
                terminal = dfv.detach().cpu().numpy().reshape(-1) > 0.5

                # 8.1 critic: every finite actual transition, including violation and timeout.
                # A terminal target needs no next-state action, so pi_o_prime may fail there.
                critic_np = terminal | (status_op & finite_ap)
                # 8.1 actor: only where the CURRENT policy's solve and its sensitivity are
                # usable. plan 12 optionally adds the grip+contouring active set. NOTE docs/06:
                # the whole-lap audit found NO wrong-direction du/dmu on any smooth step at mu
                # 0.05/0.080/0.085; the real defect is nonsmoothness (17-34% of steps), which
                # this set covers only partly and only at high mu.
                actor_np = status_o & finite_a & finite_jac
                # plan 12, "KKT not abnormal". With SQP, status 0 already means the stationarity
                # residual is <= tol_stat (integ_400: max 1.00e-4 over every converged batch
                # sample), so this is expected to drop nothing -- it is explicit so that the
                # implication is logged rather than assumed. Under SQP_RTI it would not hold.
                # A missing residual (nan) is left to the status test.
                kkt_ok = np.isnan(batch_kkt) | (batch_kkt <= self.kkt_mask_tol)
                actor_dropped_by_kkt = float((actor_np & ~kkt_ok).mean())
                actor_np = actor_np & kkt_ok
                if self.mask_simultaneous_active:
                    actor_np = actor_np & ~both_active
                critic_mask = torch.as_tensor(critic_np, dtype=torch.bool, device=self.buffer.device)
                actor_mask = torch.as_tensor(actor_np, dtype=torch.bool, device=self.buffer.device)

                if not bool(critic_mask.any()):
                    self.report_stats('skipped_update', {'all_failed': 1.0})
                    yield 1, float(reward)
                    continue

                log_scale = self._log_scale()
                # 9.1 / 9.2: one entropy coordinate (z) for alpha loss, critic bonus, actor loss
                # and every log line. log p_z = log p_mu + log|d mu / d z|.
                log_p_z_next = pi_o_prime.log_prob + log_scale
                log_p_z = (pi_o.log_prob + log_scale) if current else torch.full_like(log_p_z_next, float('nan'))
                log_p = log_p_z / self.entropy_norm

                # ---------------------------------------------------- temperature (13, 14)
                alpha_loss_value = float('nan')
                if self.alpha_optim is not None and train_actor:
                    alpha_loss = -torch.mean(
                        self.log_alpha.exp() * (log_p[actor_mask] + self.target_entropy).detach()
                    ) if bool(actor_mask.any()) and self.target_entropy is not None else None
                    if alpha_loss is not None:
                        self.alpha_optim.zero_grad()
                        alpha_loss.backward()
                        self.alpha_optim.step()
                        self.alpha_updates += 1
                        alpha_loss_value = float(alpha_loss.detach())

                # ---------------------------------------------------------- critic (7.3, 8)
                alpha = self.log_alpha.exp().item()
                oc, ac, rc = o[critic_mask], a[critic_mask], r[critic_mask]
                oc_prime, dfvc = o_prime[critic_mask], dfv[critic_mask]
                kindc = kind_b[critic_mask]
                with torch.no_grad():
                    q_next = torch.cat(
                        self.q_target(oc_prime, pi_o_prime.action[critic_mask]), dim=1)
                    q_next_min = torch.min(q_next, dim=1, keepdim=True).values
                    target = self.bellman_target(rc, dfvc, q_next_min,
                                                 log_p_z_next[critic_mask], alpha)

                q = torch.cat(self.q(oc, ac), dim=1)
                td = q - target
                td_loss = td.square().mean()
                pair_loss_value = float('nan')
                pair_diag = {
                    'pair_loss': float('nan'), 'pair_pred_mean': float('nan'),
                    'pair_target_mean': float('nan'), 'pair_sign_agreement': float('nan'),
                    'pair_resolved_fraction': float('nan'), 'pair_weight_mean': float('nan'),
                }
                cliff_pair_loss_value = float('nan')
                cliff_diag = {
                    'cliff_pair_loss': float('nan'), 'cliff_pair_pred_mean': float('nan'),
                    'cliff_pair_target_mean': float('nan'),
                    'cliff_pair_sign_agreement': float('nan'),
                    'cliff_pair_resolved_fraction': float('nan'),
                    'cliff_pair_weight_mean': float('nan'),
                }
                q_loss = td_loss
                if self.pair_buffer is not None and self.pair_weight > 0:
                    pair_batch = self.pair_buffer.sample(self.pair_batch_size)
                    pair_loss, pair_diag = pair_critic_loss(
                        self.q, pair_batch, self.pair_loss_mode, self.pair_target_scale)
                    q_loss = q_loss + self.pair_weight * pair_loss
                    pair_loss_value = float(pair_loss.detach())
                if self.cliff_pair_buffer is not None and self.cliff_pair_weight > 0:
                    cliff_batch = self.cliff_pair_buffer.sample(self.cliff_pair_batch_size)
                    cliff_loss, raw_cliff_diag = pair_critic_loss(
                        self.q, cliff_batch, 'rank', self.cliff_pair_target_scale)
                    q_loss = q_loss + self.cliff_pair_weight * cliff_loss
                    cliff_pair_loss_value = float(cliff_loss.detach())
                    cliff_diag = {f'cliff_{key}': value
                                  for key, value in raw_cliff_diag.items()}
                self.q_optim.zero_grad()
                q_loss.backward()
                self.q_optim.step()
                self.critic_updates += 1

                # -------------------------------------------------------- risk head (plan 9)
                risk_stats = {}
                risk_loss_value = float('nan')
                if self.risk is not None and self.risk_online:
                    labels = meta_b['risk_label'].reshape(-1, 1)
                    mu_exec = meta_b['mu_sampled'].reshape(-1, 1)
                    logits = self.risk.logits(o, mu_exec)
                    risk_loss = F.binary_cross_entropy_with_logits(logits, labels)
                    self.risk_optim.zero_grad()
                    risk_loss.backward()
                    self.risk_optim.step()
                    self.risk_updates += 1
                    risk_loss_value = float(risk_loss.detach())
                    risk_stats = risk_metrics(logits.detach(), labels)

                # 8.2 / 23.1: is the failure -> low-Q -> actor link actually present?
                # Every key is emitted on EVERY update (nan when that kind is absent from the
                # batch), because the CSV logger fixes its header from the first row it sees:
                # a key that only appears later would never reach the file.
                per_kind = {}
                for name, code in (('success', KIND_COMPLETION), ('violation', KIND_VIOLATION),
                                   ('timeout', KIND_TIMEOUT), ('nonterminal', KIND_NONTERMINAL)):
                    sel = (kindc == code)
                    n = int(sel.sum())
                    per_kind[f'n_{name}'] = float(n)
                    per_kind[f'critic_loss_{name}'] = float(td[sel].square().mean()) if n else float('nan')
                    per_kind[f'Q_{name}'] = float(q[sel].mean()) if n else float('nan')
                    per_kind[f'target_{name}'] = float(target[sel].mean()) if n else float('nan')

                # ------------------------------------------------------------ actor (8.1, 14)
                gq = ge = gr = None
                pi_loss_value = risk_term_value = float('nan')
                if train_actor and bool(actor_mask.any()):
                    oa = self.actor_critic_obs(o)[actor_mask]
                    q_pi = torch.cat(self.q(oa, pi_o.action[actor_mask]), dim=1)
                    min_q_pi = torch.min(q_pi, dim=1, keepdim=True).values
                    log_p_a = log_p[actor_mask]
                    # diagnostic ablation (docs/07): which term actually moves mu? The gradient
                    # norms below are always of the FULL terms, whatever enters the update.
                    w_q = 0.0 if self.actor_terms == 'entropy_only' else 1.0
                    w_e = 0.0 if self.actor_terms == 'q_only' else 1.0
                    pi_loss = (w_e * alpha * log_p_a - w_q * min_q_pi).mean()
                    parameters = tuple(self.pi.mlp.parameters())
                    gq = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
                        -min_q_pi.mean(), parameters, retain_graph=True)])
                    ge = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
                        (alpha * log_p_a).mean(), parameters, retain_graph=True)])
                    # plan 9/12: the risk term is applied to the WHOLE batch, not to
                    # actor_mask. Its gradient w.r.t. mu is ordinary backprop through the risk
                    # network and never touches the MPC sensitivity, so it survives exactly the
                    # states where du/dmu is unusable -- which is the point of having it.
                    risk_frozen = False
                    if (self.risk is not None and self.lambda_risk
                            and self.state.step >= self.risk_start_step):
                        # Frozen for the whole actor step, not just for the probe: the risk
                        # network is a fixed critic of safety here, and leaving it trainable
                        # would let pi_loss.backward() write into risk.grad -- wasted work, and
                        # a trap if the two optimisers' zero_grad order ever changes.
                        for p_ in self.risk.parameters():
                            p_.requires_grad_(False)
                        risk_frozen = True
                        risk_term = self.risk(o, pi_o.param).mean()
                        gr = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
                            self.lambda_risk * risk_term, parameters, retain_graph=True)])
                        if self.actor_terms != 'entropy_only':
                            pi_loss = pi_loss + self.lambda_risk * risk_term
                        risk_term_value = float(risk_term.detach())
                    self.pi_optim.zero_grad()
                    pi_loss.backward()
                    self.pi_optim.step()
                    if risk_frozen:
                        for p_ in self.risk.parameters():
                            p_.requires_grad_(True)
                    self.actor_updates += 1
                    pi_loss_value = float(pi_loss.detach())

                if self.state.step % self.cfg.soft_update_freq == 0:
                    soft_target_update(self.q, self.q_target, self.cfg.tau)

                physical_dudp = dudp[:, :2, :]
                entropy_z = float(-log_p_z.mean().detach())
                composition = getattr(self.buffer, 'last_composition', {})
                mu_b = meta_b['mu_sampled'].detach().cpu().numpy().reshape(-1)
                diagnostic = {
                    # 9.4 entropy bookkeeping, all in one coordinate
                    'entropy_mu': float(-pi_o.log_prob.mean().detach()) if current else float('nan'),
                    'entropy_z': entropy_z,
                    'normalized_entropy_z': float(-log_p.mean().detach()),
                    'target_entropy': float('nan') if self.target_entropy is None
                                      else float(self.target_entropy),
                    'entropy_gap_z': float('nan') if self.target_entropy is None else
                                     float(-log_p.mean().detach()) - float(self.target_entropy),
                    'log_scale': float(log_scale),
                    'alpha': alpha,
                    'mu_mean': float(pi_o.param.detach().mean()) if current else float('nan'),
                    'mu_std': float(pi_o.param.detach().std()) if current else float('nan'),
                    # plan 3: is the STATE actor emitting different mu for different states?
                    # For exp10's global actor this is 0 by construction.
                    'mu_batch_std': float(np.std(mu_b)),
                    'mu_batch_range': float(np.ptp(mu_b)) if len(mu_b) else float('nan'),
                    'mu_deterministic_std': float(
                        meta_b['mu_deterministic'].detach().cpu().numpy().std()),
                    # 23.1 gradient decomposition
                    'actor_q_grad_norm': float(gq.norm()) if gq is not None else float('nan'),
                    'actor_entropy_grad_norm': float(ge.norm()) if ge is not None else float('nan'),
                    'actor_risk_grad_norm': float(gr.norm()) if gr is not None else float('nan'),
                    'actor_gradient_cosine': (float(torch.dot(gq, ge) / (gq.norm() * ge.norm() + 1e-20))
                                              if gq is not None else float('nan')),
                    'actor_risk_q_cosine': (float(torch.dot(gq, gr) / (gq.norm() * gr.norm() + 1e-20))
                                            if gr is not None and gq is not None else float('nan')),
                    'physical_dudp_norm': float(np.linalg.matrix_norm(physical_dudp).mean()),
                    'physical_dudp_zero_fraction': float(
                        np.isclose(np.linalg.matrix_norm(physical_dudp), 0).mean()),
                    'dudp_nonzero_fraction': float(1 - zero_grads.mean()),
                    'dudp_norm_median': float(np.median(dudp_norm)),
                    'dudp_norm_max': float(np.max(dudp_norm)),
                    # 18 / 23.1 reliability
                    'solver_failure_fraction': float(1 - status_o.mean()),
                    'next_solver_failure_fraction': float(1 - status_op.mean()),
                    'critic_kept_fraction': float(critic_np.mean()),
                    'actor_kept_fraction': float(actor_np.mean()),
                    'critic_dropped_nonterminal_fraction': float((~critic_np & ~terminal).mean()),
                    'terminal_fraction': float(terminal.mean()),
                    # plan 12: how often the known-bad active set occurs, and what masking costs
                    'both_active_fraction': float(both_active.mean()),
                    'actor_dropped_by_active_set': float(
                        (status_o & finite_a & finite_jac & kkt_ok & both_active).mean()),
                    'actor_dropped_by_kkt': actor_dropped_by_kkt,
                    'batch_kkt_stat_max': float(np.nanmax(batch_kkt)),
                    'batch_kkt_stat_median': float(np.nanmedian(batch_kkt)),
                    # plan 7: what the batch was actually made of
                    'batch_risk_positive_fraction': float(
                        meta_b['risk_label'].detach().cpu().numpy().mean()),
                    'batch_a_lat_violation_fraction': float(
                        meta_b['a_lat_violation'].detach().cpu().numpy().mean()),
                    'batch_near_boundary_fraction': float(
                        meta_b['near_boundary'].detach().cpu().numpy().mean()),
                    # 14 update accounting
                    'critic_updates': float(self.critic_updates),
                    'actor_updates': float(self.actor_updates),
                    'alpha_updates': float(self.alpha_updates),
                    'risk_updates': float(self.risk_updates),
                    'actor_released': float(train_actor),
                    'risk_loss': risk_loss_value,
                    'risk_term': risk_term_value,
                    'current_state_solved': float(current),
                } | per_kind | composition | risk_stats | pair_diag | cliff_diag
                if not current:
                    # these are properties of the skipped current-state solve, not zeros
                    diagnostic.update({k: float('nan') for k in CURRENT_STATE_KEYS})
                self.report_stats('gradient', diagnostic, with_smoothing=False)
                self.report_stats("loss", {
                    "q_loss": q_loss.item(), "td_loss": td_loss.item(),
                    "pair_loss": pair_loss_value, "pair_loss_weight": float(self.pair_weight),
                    "cliff_pair_loss": cliff_pair_loss_value,
                    "cliff_pair_loss_weight": float(self.cliff_pair_weight),
                    "pi_loss": pi_loss_value, "alpha_loss": alpha_loss_value,
                    "alpha": alpha, "q": q.mean().item(), "q_target": target.mean().item(),
                    "entropy": entropy_z,
                } | diagnostic)
                self.report_stats("train_policy_update", pi_o_stats, verbose=True)

            yield 1, float(reward)


# exp10 called it P0Trainer; the alias keeps `checks.py`'s unit tests of bellman_target working
# against either name without a second copy of the class.
P0Trainer = StateActorTrainer
