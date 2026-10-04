"""Instrumented copy of upstream train_loop; losses and updates are unchanged.
Adds gradient decomposition and handles an entirely failed batch by skipping it.
Legacy zero_dudp_perc retains its original (nonzero-fraction) meaning.
"""
from common import *
from leap_c.torch.rl.sac_fop import SacFopTrainer
from leap_c.torch.rl.mpc_actor import StochasticMPCActorOutput
from leap_c.torch.rl.utils import soft_target_update
from leap_c.torch.utils.seed import mk_seed
from leap_c.utils.gym import seed_env
from typing import Generator

class InstrumentedTrainer(SacFopTrainer):
    def train_loop(self) -> Generator[tuple[int, float], None, None]:
        is_terminated = is_truncated = True
        policy_state = None
        obs = None

        while True:
            if is_terminated or is_truncated:
                obs, _ = seed_env(self.train_env, mk_seed(self.rng), {"mode": "train"})
                policy_state = None
                is_terminated = is_truncated = False

            obs_batched = self.buffer.collate([obs])

            with torch.no_grad():
                pi_output: StochasticMPCActorOutput = self.pi(
                    obs_batched, policy_state, deterministic=False
                )
            action = pi_output.action.cpu().numpy()[0]  # type:ignore
            param = pi_output.param.cpu().numpy()[0]

            self.report_stats("train_trajectory", {"param": param, "action": action}, verbose=True)
            self.report_stats("train_policy_rollout", pi_output.stats, verbose=True)

            obs_prime, reward, is_terminated, is_truncated, info = self.train_env.step(action)

            if "episode" in info or "task" in info:
                self.report_stats("train", info.get("episode", {}) | info.get("task", {}))

            if "train_episode" in info:
                # Skip smoothing so each episode shows up as a distinct CSV row.
                self.report_stats("train_episode", info["train_episode"], with_smoothing=False)

            self.buffer.put(
                (
                    obs,
                    action,
                    reward,
                    obs_prime,
                    is_terminated,
                    pi_output.ctx,
                )
            )

            obs = obs_prime
            policy_state = pi_output.ctx

            if (
                self.state.step >= self.cfg.train_start
                and len(self.buffer) >= self.cfg.batch_size
                and self.state.step % self.cfg.update_freq == 0
            ):
                # sample batch
                o, a, r, o_prime, te, ps_sol = self.buffer.sample(self.cfg.batch_size)

                # sample action
                pi_o = self.pi(o, ps_sol)
                with torch.no_grad():
                    pi_o_prime = self.pi(o_prime, ps_sol)

                pi_o_stats = pi_o.stats

                # Only use samples where MPC solver was successful for both current and next action.
                mask_status = torch.as_tensor(
                    (pi_o.status == 0) & (pi_o_prime.status == 0),
                    dtype=torch.bool,
                    device=self.buffer.device,
                )

                if not bool(mask_status.any()):
                    self.report_stats('skipped_update', {'all_failed': 1.0})
                    yield 1, float(reward)
                    continue

                # Log the gradients of the solution map wrt. params
                dudp = self.pi.controller.jacobian_action_param(ctx=pi_o.ctx)
                dudp_norm = np.linalg.matrix_norm(dudp[mask_status])
                zero_grads = np.isclose(dudp_norm, np.zeros_like(dudp_norm))

                # Mask observations (works with TensorDict for dict observations)
                o = o[mask_status]
                a = a[mask_status]
                r = r[mask_status]
                o_prime = o_prime[mask_status]
                te = te[mask_status]
                pi_o = pi_o.select(mask_status)
                pi_o_prime = pi_o_prime.select(mask_status)

                log_p = pi_o.log_prob / self.entropy_norm

                # update temperature
                if self.alpha_optim is not None:
                    alpha_loss = -torch.mean(
                        self.log_alpha.exp() * (log_p + self.target_entropy).detach()
                    )
                    self.alpha_optim.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optim.step()

                # update critic
                alpha = self.log_alpha.exp().item()
                with torch.no_grad():
                    q_target = torch.cat(self.q_target(o_prime, pi_o_prime.action), dim=1)
                    q_target = torch.min(q_target, dim=1, keepdim=True).values

                    # add entropy
                    factor = self.cfg.entropy_reward_bonus / self.entropy_norm
                    q_target = q_target - alpha * pi_o_prime.log_prob * factor

                    target = r[:, None] + self.cfg.gamma * (1 - te[:, None]) * q_target

                q = torch.cat(self.q(o, a), dim=1)
                q_loss = (q - target).square().mean()

                self.q_optim.zero_grad()
                q_loss.backward()
                self.q_optim.step()

                # update actor
                q_pi = torch.cat(self.q(o, pi_o.action), dim=1)
                min_q_pi = torch.min(q_pi, dim=1).values
                pi_loss = (alpha * log_p - min_q_pi).mean()

                parameters = tuple(self.pi.mlp.parameters())
                gq = torch.cat([g.reshape(-1) for g in torch.autograd.grad(-min_q_pi.mean(), parameters, retain_graph=True)])
                ge = torch.cat([g.reshape(-1) for g in torch.autograd.grad(alpha * log_p.mean(), parameters, retain_graph=True)])
                dqdu = torch.autograd.grad(min_q_pi.sum(), pi_o.action, retain_graph=True)[0]
                # The generic controller exposes all three OCP inputs, including
                # virtual v_theta. The physical plant receives only the first two.
                physical_dudp = dudp[mask_status.cpu().numpy(), :2, :]
                jac = torch.as_tensor(physical_dudp, dtype=dqdu.dtype)
                dqdm = torch.einsum('bi,bij->bj', dqdu.detach(), jac).reshape(-1)
                diagnostic = {
                    'physical_dudp_zero_fraction': float(np.isclose(np.linalg.matrix_norm(physical_dudp), 0).mean()),
                    'physical_dudp_norm_mean': float(np.linalg.matrix_norm(physical_dudp).mean()),
                    'dudp_zero_fraction': float(zero_grads.mean()),
                    'dudp_nonzero_fraction': float(1-zero_grads.mean()),
                    'dudp_norm_mean': float(np.mean(dudp_norm)),
                    'dudp_norm_median': float(np.median(dudp_norm)),
                    'dudp_norm_max': float(np.max(dudp_norm)),
                    'actor_q_grad_norm': float(gq.norm()),
                    'actor_entropy_grad_norm': float(ge.norm()),
                    'actor_grad_cosine': float(torch.dot(gq,ge)/(gq.norm()*ge.norm()+1e-20)),
                    'actor_q_mean_grad': float(gq[0]),
                    'actor_entropy_mean_grad': float(ge[0]),
                    'critic_dqdu_norm_mean': float(dqdu.detach().norm(dim=1).mean()),
                    'critic_dqdmu_mean': float(dqdm.mean()),
                    'critic_dqdmu_positive_fraction': float((dqdm>0).float().mean()),
                    'entropy_gap': float(-log_p.mean().detach())-self.target_entropy,
                    'mu_batch_mean': float(pi_o.param.detach().mean()),
                }
                self.report_stats('gradient', diagnostic, with_smoothing=False)
                self.pi_optim.zero_grad()
                pi_loss.backward()
                self.pi_optim.step()

                # soft updates
                if self.state.step % self.cfg.soft_update_freq == 0:
                    soft_target_update(self.q, self.q_target, self.cfg.tau)

                loss_stats = {
                    "q_loss": q_loss.item(),
                    "pi_loss": pi_loss.item(),
                    "alpha": alpha,
                    "q": q.mean().item(),
                    "q_target": target.mean().item(),
                    "masked_samples_perc": 1 - float(mask_status.float().mean().item()),
                    "zero_dudp_perc": 1 - float(zero_grads.mean().item()),
                    "entropy": -log_p.mean().item(),
                }
                self.report_stats("loss", loss_stats | diagnostic)
                self.report_stats("train_policy_update", pi_o_stats, verbose=True)

            yield 1, float(reward)
