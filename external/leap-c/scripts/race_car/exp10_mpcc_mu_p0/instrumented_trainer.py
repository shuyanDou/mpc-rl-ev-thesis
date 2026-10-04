"""SAC-FOP train loop with the P0 fixes of sections 7, 8, 9, 13, 14, 15, 18, 19 and 23.

Structurally this is still upstream ``SacFopTrainer.train_loop``; every deviation is marked
with the checklist section it implements. Nothing in ``leap_c/`` is modified.

Replay tuple (7.1 / 7.2 / 18):
    (obs, executed_action, reward, obs_prime, done_for_value, kind, ctx_executed)
``kind``: 0 non-terminal, 1 completion, 2 violation, 3 timeout. Failure transitions are kept.
"""
from common import *
from leap_c.torch.rl.sac_fop import SacFopTrainer
from leap_c.torch.rl.mpc_actor import StochasticMPCActorOutput
from leap_c.torch.rl.utils import soft_target_update
from leap_c.torch.utils.seed import mk_seed
from leap_c.utils.gym import seed_env
from typing import Generator

KIND_NONTERMINAL, KIND_COMPLETION, KIND_VIOLATION, KIND_TIMEOUT = 0., 1., 2., 3.


class P0Trainer(SacFopTrainer):
    """Attributes set from the runner script (they are not part of SacFopTrainerConfig):

    fallback            ``Fallback`` armed in front of ``env.step``            (18)
    actor_start_step    environment step before which actor+alpha stay frozen  (13)
    critic_min_updates  critic gradient updates required before that release   (13)
    policy_delay        actor/alpha update once every N critic updates         (14)
    """

    fallback: Fallback | None = None
    actor_start_step: int = 0
    critic_min_updates: int = 0
    policy_delay: int = 1

    def bellman_target(self, r: torch.Tensor, done_for_value: torch.Tensor,
                       q_next_min: torch.Tensor, log_p_z_next: torch.Tensor,
                       alpha: float) -> torch.Tensor:
        """7.3: y = r + gamma*(Q' - alpha*H') for a normal transition, y = r for a value terminal.

        Factored out of ``train_loop`` so ``checks.py`` can unit-test it on synthetic inputs.
        ``done_for_value`` is 1 for completion, off-track violation and timeout alike, so a
        failure step's target contains neither the next-state Q nor the next-state entropy.
        """
        factor = self.cfg.entropy_reward_bonus / self.entropy_norm
        q_target = q_next_min - alpha * log_p_z_next * factor
        return r[:, None] + self.cfg.gamma * (1 - done_for_value[:, None]) * q_target

    def _log_scale(self) -> torch.Tensor:
        """9: log|d mu / d z| for the physical <-> box-normalised change of variables.

        Read from the distribution's own ``scale`` rather than hard-coded, so the mu box can
        change without touching this code (16, last bullet).
        """
        return torch.log(self.pi.param_distribution.scale).sum()

    def train_loop(self) -> Generator[tuple[int, float], None, None]:
        is_terminated = is_truncated = True
        policy_state = None
        obs = None
        self.critic_updates = 0
        self.actor_updates = 0
        self.alpha_updates = 0

        while True:
            if is_terminated or is_truncated:
                obs, _ = seed_env(self.train_env, mk_seed(self.rng), {"mode": "train"})
                policy_state = None
                is_terminated = is_truncated = False
                if self.fallback is not None:
                    self.fallback.reset()

            obs_batched = self.buffer.collate([obs])

            with torch.no_grad():
                pi_output: StochasticMPCActorOutput = self.pi(
                    obs_batched, policy_state, deterministic=False
                )
            primary_action = pi_output.action.cpu().numpy()[0]  # type:ignore
            param = pi_output.param.cpu().numpy()[0]
            primary_status = int(np.asarray(pi_output.ctx.status).reshape(-1)[0])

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

            # 6.2 / 7.1: an explicit failure taxonomy instead of raw `is_terminated`.
            violation = bool(exp["violation"])
            timeout = bool(exp["timeout"])
            done_for_value = bool(is_terminated or violation or timeout)
            kind = (KIND_COMPLETION if is_terminated else
                    KIND_VIOLATION if violation else
                    KIND_TIMEOUT if timeout else KIND_NONTERMINAL)

            if "episode" in info or "task" in info:
                self.report_stats("train", info.get("episode", {}) | info.get("task", {}))
            self.report_stats("train_step", {
                "primary_solver_failed": float(primary_status != 0),
                "fallback_used": float(fb["fallback_used"]),
                "done_for_value": float(done_for_value),
                "violation": float(violation), "timeout": float(timeout),
                "nominal_boundary_violation": float(exp["nominal_boundary_violation"]),
                "max_abs_n_substep": exp["max_abs_n_substep"],
                # 19: the solver-failure label. The risk model C_psi itself is NOT trained here.
                "solver_failure_label": float(primary_status != 0),
            })
            if "train_episode" in info:
                self.report_stats("train_episode", info["train_episode"], with_smoothing=False)

            # 7.2: violation and timeout transitions are stored, not dropped.
            self.buffer.put((obs, action, reward, obs_prime, float(done_for_value), kind, ctx_exec))

            obs = obs_prime
            policy_state = ctx_exec

            if (
                self.state.step >= self.cfg.train_start
                and len(self.buffer) >= self.cfg.batch_size
                and self.state.step % self.cfg.update_freq == 0
            ):
                o, a, r, o_prime, dfv, kind_b, ps_sol = self.buffer.sample(self.cfg.batch_size)

                # 15: the current state is the SAME time index, so the horizon must not shift.
                with no_shift(self.pi.controller):
                    pi_o = self.pi(o, ps_sol)
                with torch.no_grad():
                    # The next state IS one step ahead, so here shifting is correct.
                    pi_o_prime = self.pi(o_prime, ps_sol)

                pi_o_stats = pi_o.stats

                dudp = self.pi.controller.jacobian_action_param(ctx=pi_o.ctx)
                dudp_norm = np.linalg.matrix_norm(dudp)
                zero_grads = np.isclose(dudp_norm, 0.0)
                finite_jac = np.isfinite(dudp).all(axis=(1, 2))

                status_o = np.asarray(pi_o.status).reshape(-1) == 0
                status_op = np.asarray(pi_o_prime.status).reshape(-1) == 0
                finite_a = torch.isfinite(pi_o.action).all(dim=-1).cpu().numpy()
                finite_ap = torch.isfinite(pi_o_prime.action).all(dim=-1).cpu().numpy()
                terminal = dfv.detach().cpu().numpy().reshape(-1) > 0.5

                # 8.1 critic: every finite actual transition, including violation and timeout.
                # A terminal target needs no next-state action, so pi_o_prime may fail there.
                critic_np = terminal | (status_op & finite_ap)
                # 8.1 actor: only where the CURRENT policy's solve and its sensitivity are usable.
                actor_np = status_o & finite_a & finite_jac
                critic_mask = torch.as_tensor(critic_np, dtype=torch.bool, device=self.buffer.device)
                actor_mask = torch.as_tensor(actor_np, dtype=torch.bool, device=self.buffer.device)

                if not bool(critic_mask.any()):
                    self.report_stats('skipped_update', {'all_failed': 1.0})
                    yield 1, float(reward)
                    continue

                log_scale = self._log_scale()
                # 9.1 / 9.2: one entropy coordinate (z) for alpha loss, critic bonus, actor loss
                # and every log line. log p_z = log p_mu + log|d mu / d z|.
                log_p_z = pi_o.log_prob + log_scale
                log_p_z_next = pi_o_prime.log_prob + log_scale
                log_p = log_p_z / self.entropy_norm

                train_actor = (
                    self.state.step >= self.actor_start_step
                    and self.critic_updates >= self.critic_min_updates
                    and self.critic_updates % self.policy_delay == 0
                )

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
                q_loss = td.square().mean()
                self.q_optim.zero_grad()
                q_loss.backward()
                self.q_optim.step()
                self.critic_updates += 1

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
                gq = ge = None
                pi_loss_value = float('nan')
                if train_actor and bool(actor_mask.any()):
                    oa = o[actor_mask]
                    q_pi = torch.cat(self.q(oa, pi_o.action[actor_mask]), dim=1)
                    min_q_pi = torch.min(q_pi, dim=1, keepdim=True).values
                    log_p_a = log_p[actor_mask]
                    pi_loss = (alpha * log_p_a - min_q_pi).mean()
                    parameters = tuple(self.pi.mlp.parameters())
                    gq = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
                        -min_q_pi.mean(), parameters, retain_graph=True)])
                    ge = torch.cat([g.reshape(-1) for g in torch.autograd.grad(
                        (alpha * log_p_a).mean(), parameters, retain_graph=True)])
                    self.pi_optim.zero_grad()
                    pi_loss.backward()
                    self.pi_optim.step()
                    self.actor_updates += 1
                    pi_loss_value = float(pi_loss.detach())

                if self.state.step % self.cfg.soft_update_freq == 0:
                    soft_target_update(self.q, self.q_target, self.cfg.tau)

                physical_dudp = dudp[:, :2, :]
                entropy_z = float(-log_p_z.mean().detach())
                diagnostic = {
                    # 9.4 entropy bookkeeping, all in one coordinate
                    'entropy_mu': float(-pi_o.log_prob.mean().detach()),
                    'entropy_z': entropy_z,
                    'normalized_entropy_z': float(-log_p.mean().detach()),
                    'target_entropy': float('nan') if self.target_entropy is None
                                      else float(self.target_entropy),
                    'entropy_gap_z': float('nan') if self.target_entropy is None else
                                     float(-log_p.mean().detach()) - float(self.target_entropy),
                    'log_scale': float(log_scale),
                    'alpha': alpha,
                    'mu_mean': float(pi_o.param.detach().mean()),
                    'mu_std': float(pi_o.param.detach().std()),
                    # 23.1 gradient decomposition
                    'actor_q_grad_norm': float(gq.norm()) if gq is not None else float('nan'),
                    'actor_entropy_grad_norm': float(ge.norm()) if ge is not None else float('nan'),
                    'actor_gradient_cosine': (float(torch.dot(gq, ge) / (gq.norm() * ge.norm() + 1e-20))
                                              if gq is not None else float('nan')),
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
                    # 14 update accounting
                    'critic_updates': float(self.critic_updates),
                    'actor_updates': float(self.actor_updates),
                    'alpha_updates': float(self.alpha_updates),
                    'actor_released': float(train_actor),
                } | per_kind
                self.report_stats('gradient', diagnostic, with_smoothing=False)
                self.report_stats("loss", {
                    "q_loss": q_loss.item(), "pi_loss": pi_loss_value, "alpha_loss": alpha_loss_value,
                    "alpha": alpha, "q": q.mean().item(), "q_target": target.mean().item(),
                    "entropy": entropy_z,
                } | diagnostic)
                self.report_stats("train_policy_update", pi_o_stats, verbose=True)

            yield 1, float(reward)
