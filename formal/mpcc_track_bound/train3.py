"""Phase 3 of PROTOCOL.md (Shuyan 2026-10-12): RL on the chosen platform from a poor initial mu.

    python -m formal.mpcc_track_bound.train3 --algo zop --actor state --seed 0
    python -m formal.mpcc_track_bound.train3 --algo fop --actor global --seed 3 --threads 4
    python -m formal.mpcc_track_bound.train3 --algo fop --actor state --seed 0 --threads 4 \
        --pair-weight 0 --steps 100000

Platform: phase 1's selection (MPC bound 0.10, slack weight 100, tau_min 1e-3). mu box
[0.08, 0.40], initial deterministic mu 0.10 everywhere (7.3 s laps). Training semantics: a
sub-step beyond 0.12 m ends the episode with -600; a fallback takes over a failed solve and does
NOT end the episode (rule track_012). Validation every 5 000 steps (and at step 0) on the 20
validation starts under both rules.

Algorithms (same actor, critic network, learning rates, discount and update schedule):

    fop   exp12's instrumented SAC-FOP (critic Q(s, u) on the MPC's control u, actor gradient
          through the MPC's sensitivity) with pair supervision from ``pairs3`` (weight 10)
    zop   leap-c's SAC-ZOP (critic Q(s, mu) on the parameter, no MPC derivative), following the
          official example ``external/leap-c/scripts/run_sac_zop.py``; this module adds the
          fallback, the value-terminal flag for violations and timeouts (the official loop
          stores ``is_terminated`` only, so an off-track truncation would bootstrap), the
          per-lap latch of the global actor, the delayed actor start and the formal validation,
          and gives the critic the full-observation scaling extractor that the SAC-FOP critic
          uses (the official trainer reuses the actor's extractor)

Actors: ``state`` (MLP 3 x 256 on n, alpha, v and the curvature preview) or ``global`` (one mu
per lap: two trainable scalars, drawn once per training episode and held).

Entropy coordinate (phase 3z, Shuyan 2026-10-13). SAC-FOP (exp12's trainer) measures the policy
entropy in the pre-squash coordinate z in [-1, 1] (log p_z = log p_mu + log(half-width)); its
normalised maximum is 2 ln 2 = 1.386 and the target -2 is reachable. leap-c's SAC-ZOP measures it
in mu itself; for the box [0.08, 0.40] the normalised maximum is 2 ln 0.32 = -2.279 < -2, so the
temperature can only grow. ``--entropy-coord z`` gives SAC-ZOP the SAC-FOP coordinate (alpha loss,
actor loss and the critic's soft target); the phase-3 SAC-ZOP runs (``p3_zop_*``) used
``physical`` and are kept unchanged, the corrected runs are named ``p3z_zop_*``.

SAC-FOP without pair supervision (Shuyan 2026-10-18). ``--pair-weight 0`` switches the pair loss
off and changes nothing else: the training pairs are still loaded but never sampled (exp12's
trainer samples them only for a positive weight, as in formal/mpcc_nominal_training's
``state_fixed_alpha_no_pair``), and the hold-out pairs are still scored at every validation, as
a measurement of the critic's mu direction only. Such runs are named ``p3_fop_nopair_*``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from formal.common import manifest
from formal.common import mpcc as P
from formal.common.paths import run_dir

import common as exp12
from pair_supervision import PairDataset, evaluate_pair_dataset, sha256_file
from smoke import SmokeTrainer

from leap_c.torch.nn.extractor import ScalingExtractor
from leap_c.torch.rl.sac import SacCritic
from leap_c.torch.rl.sac_zop import SacZopTrainer, SacZopTrainerConfig
from leap_c.torch.rl.utils import soft_target_update
from leap_c.torch.utils.seed import mk_seed
from leap_c.utils.gym import seed_env

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_nominal_training.train import build_trainer_cfg, install_episode_latch
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound import pairs3

ALGOS = ("fop", "zop")
ACTORS = ("state", "global")
MU_BOX = (0.08, 0.40)
MU_START = 0.10
STEPS = 50_000
VAL_FREQ = 5_000
TRAIN_START = 200
ACTOR_START = 700
CRITIC_MIN_UPDATES = 75
POLICY_DELAY = 2
LR_Q = 3e-4
LR_PI = {"state": 1e-4, "global": 1e-3}   # state: as every earlier state actor (3e-4 jumped to mu 0.31 within 62 actor updates in the smoke test)
LR_ALPHA = 3e-4
INIT_ALPHA = 0.05
TARGET_ENTROPY = -2.0
PAIR_WEIGHT = 10.0
PAIR_BATCH = 32
GAMMA = 0.995
TAU = 0.02
BATCH = 64
BUFFER = 40_000


ENTROPY_COORDS = ("physical", "z")


def run_name(algo: str, actor: str, seed: int, entropy_coord: str = "physical",
             pair_weight: float = PAIR_WEIGHT) -> str:
    if algo == "zop" and entropy_coord == "z":
        return f"p3z_{algo}_{actor}_seed{seed}"
    if algo == "fop" and pair_weight == 0:
        return f"p3_{algo}_nopair_{actor}_seed{seed}"
    return f"p3_{algo}_{actor}_seed{seed}"


# ------------------------------------------------------------------------ validation

def run_validation(trainer) -> float:
    """20 validation laps of the deterministic policy on a fresh controller; both rules."""
    step = int(trainer.state.step)
    kwargs = trainer.controller_kwargs
    controller = exp12.make_controller(**kwargs)
    fallback = exp12.Fallback(kwargs, exp12.make_env().unwrapped.cfg)
    train_controller = trainer.pi.controller
    trainer.pi.controller = controller
    laps = []
    try:
        for seed in B.VALIDATION_STARTS:
            t = time.monotonic()
            rec = B.drive(controller, fallback, seed, policy=trainer.pi)
            rec["wall_s"] = time.monotonic() - t
            laps.append(rec)
    finally:
        trainer.pi.controller = train_controller
    summary = {rule: B.summarise(laps, rule) for rule in B.RULES}
    holdouts = {}
    for name, ds in getattr(trainer, "pair_holdouts", {}).items():
        holdouts[name] = evaluate_pair_dataset(trainer.q, ds, "slope", trainer.pair_target_scale)
    exp12.save_json(trainer.output_path / f"validation_{step}.json",
                    dict(step=step, summary=summary, laps=laps, pair_holdout=holdouts))
    stats = {}
    for rule in B.RULES:
        stats |= {f"{rule}_{k}": float(v) for k, v in summary[rule].items()}
    for name, m in holdouts.items():
        stats |= {f"pair_{name}_{k}": float(v) for k, v in m.items()}
    trainer.report_stats("val", stats, with_smoothing=False)
    s = summary[B.PRIMARY_RULE]
    print(f"[validation {step}] track {s['pass_count']}/{s['n_laps']} lap {s['mean_lap_passed']:.3f} | "
          f"pass_012 {summary['pass_012']['pass_count']} | mu {s['mu_lap_mean']:.4f} "
          f"p90-p10 {s['mu_lap_p90_p10']:.4f} | exits {s['exit_laps']} fail-laps {s['solver_fail_laps']}"
          + "".join(f" | pair {n} bal {m['balanced_sign_accuracy_min']:.3f}" for n, m in holdouts.items()),
          flush=True)
    lap = s["mean_lap_passed"]
    return float(s["pass_count"] - (0.01 * lap if np.isfinite(lap) else 1.0))


# ------------------------------------------------------------------------ SAC-FOP

class FopTrainer3(SmokeTrainer):
    """exp12's instrumented SAC-FOP trainer with the phase-3 validation, no buffer on disk."""

    def singleton_ckpt_modules(self) -> list[str]:
        return []

    def _new_episode(self) -> None:
        super()._new_episode()
        self._latched = None

    def validate(self):
        return run_validation(self)


# ------------------------------------------------------------------------ SAC-ZOP

class ZopTrainer3(SacZopTrainer):
    """leap-c's SAC-ZOP with the additions listed in the module docstring."""

    fallback = None
    actor_start_step: int = 0
    critic_min_updates: int = 0
    policy_delay: int = 1
    entropy_z: bool = False      # True: entropy in z (as SAC-FOP); False: in mu (leap-c, phase 3)

    def log_shift(self) -> torch.Tensor | float:
        """log|d mu / d z| summed over the parameters: log p_z = log p_mu + log_shift."""
        if not self.entropy_z:
            return 0.0
        return torch.log(self.pi.param_distribution.scale).sum()

    def use_scaling_critic(self, obs_space) -> None:
        cfg = self.cfg
        param_space = self.pi.controller.param_space
        args = (ScalingExtractor, param_space, obs_space, cfg.critic_mlp, cfg.num_critics)
        self.q = SacCritic(*args).to(self.device)
        self.q_target = SacCritic(*args).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_optim = torch.optim.Adam(self.q.parameters(), lr=cfg.lr_q)

    def singleton_ckpt_modules(self) -> list[str]:
        return []

    def validate(self):
        return run_validation(self)

    def train_loop(self):
        is_terminated = is_truncated = True
        policy_ctx = None
        obs = None
        self.critic_updates = self.actor_updates = self.alpha_updates = 0
        while True:
            if is_terminated or is_truncated:
                obs, _ = seed_env(self.train_env, mk_seed(self.rng), {"mode": "train"})
                policy_ctx = None
                is_terminated = is_truncated = False
                if self.fallback is not None:
                    self.fallback.reset()
                self._latched = None

            obs_batched = self.buffer.collate([obs])
            with torch.no_grad():
                pi_output = self.pi(obs_batched, policy_ctx, deterministic=False)
            primary_action = pi_output.action.cpu().numpy()[0]
            param = pi_output.param.cpu().numpy()[0]
            status = int(np.asarray(pi_output.ctx.status).reshape(-1)[0])
            if self.fallback is not None:
                action, ctx_exec, fb = self.fallback.resolve(obs, status, primary_action, pi_output.ctx,
                                                             ctx_before=policy_ctx)
            else:
                action, ctx_exec, fb = primary_action, pi_output.ctx, dict(fallback_used=0)
            self.report_stats("train_trajectory", {"action": action, "param": param,
                                                   "fallback": float(fb["fallback_used"])}, verbose=True)
            self.report_stats("train_policy_rollout", pi_output.stats, verbose=True)

            obs_prime, reward, is_terminated, is_truncated, info = self.train_env.step(action)
            if "episode" in info or "task" in info:
                self.report_stats("train", info.get("episode", {}) | info.get("task", {}))
            if "train_episode" in info:
                self.report_stats("train_episode", info["train_episode"], with_smoothing=False)
            exp = info["exp"]
            done_for_value = float(bool(is_terminated or exp["violation"] or exp["timeout"]))
            self.buffer.put((obs, param, reward, obs_prime, done_for_value))
            obs = obs_prime
            policy_ctx = ctx_exec

            if (self.state.step >= self.cfg.train_start and len(self.buffer) >= self.cfg.batch_size
                    and self.state.step % self.cfg.update_freq == 0):
                o, a, r, o_prime, te = self.buffer.sample(self.cfg.batch_size)
                pi_o = self.pi(o, None, only_param=True)
                a_pi = pi_o.param
                shift = self.log_shift()
                log_p = (pi_o.log_prob + shift) / self.entropy_norm
                actor_on = (self.state.step >= self.actor_start_step
                            and self.critic_updates >= self.critic_min_updates
                            and self.critic_updates % self.policy_delay == 0)
                if self.alpha_optim is not None and actor_on:
                    alpha_loss = -torch.mean(self.log_alpha.exp() * (log_p + self.target_entropy).detach())
                    self.alpha_optim.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optim.step()
                    self.alpha_updates += 1
                alpha = self.log_alpha.exp().item()
                with torch.no_grad():
                    pi_o_prime = self.pi(o_prime, None, only_param=True)
                    q_target = torch.cat(self.q_target(o_prime, pi_o_prime.param), dim=1)
                    q_target = torch.min(q_target, dim=1, keepdim=True).values
                    factor = self.cfg.entropy_reward_bonus / self.entropy_norm
                    q_target = q_target - alpha * (pi_o_prime.log_prob + shift) * factor
                    target = r[:, None] + self.cfg.gamma * (1 - te[:, None]) * q_target
                q = torch.cat(self.q(o, a), dim=1)
                q_loss = (q - target).square().mean()
                self.q_optim.zero_grad()
                q_loss.backward()
                self.q_optim.step()
                self.critic_updates += 1
                pi_loss = torch.tensor(float("nan"))
                if actor_on:
                    q_pi = torch.cat(self.q(o, a_pi), dim=1)
                    min_q_pi = torch.min(q_pi, dim=1, keepdim=True).values
                    pi_loss = (alpha * log_p - min_q_pi).mean()
                    self.pi_optim.zero_grad()
                    pi_loss.backward()
                    self.pi_optim.step()
                    self.actor_updates += 1
                if self.state.step % self.cfg.soft_update_freq == 0:
                    soft_target_update(self.q, self.q_target, self.cfg.tau)
                self.report_stats("loss", {"q_loss": q_loss.item(), "pi_loss": float(pi_loss),
                                           "alpha": alpha, "q": q.mean().item(),
                                           "q_target": target.mean().item(),
                                           "entropy": -log_p.mean().item()},
                                  verbose=not self.entropy_z)   # phase 3z: always written
            yield 1, float(reward)


def zop_cfg(seed: int, steps: int, val_freq: int, actor: str) -> SacZopTrainerConfig:
    """The official example's structure with the values shared with the SAC-FOP runs."""
    cfg = SacZopTrainerConfig()
    cfg.seed, cfg.train_steps, cfg.train_start, cfg.val_freq = seed, steps, TRAIN_START, val_freq
    cfg.val_num_rollouts, cfg.val_num_render_rollouts, cfg.val_report_score = 1, 0, "final"
    cfg.val_deterministic = True
    cfg.ckpt_modus = "all"
    cfg.batch_size, cfg.buffer_size, cfg.gamma, cfg.tau = BATCH, BUFFER, GAMMA, TAU
    cfg.soft_update_freq, cfg.update_freq = 1, 4
    cfg.lr_q, cfg.lr_pi, cfg.lr_alpha = LR_Q, LR_PI[actor], LR_ALPHA
    cfg.init_alpha, cfg.target_entropy, cfg.entropy_reward_bonus = INIT_ALPHA, TARGET_ENTROPY, True
    cfg.num_critics = 2
    cfg.critic_mlp.hidden_dims = (256, 256, 256)
    cfg.critic_mlp.activation = "relu"
    cfg.critic_mlp.weight_init = "orthogonal"
    cfg.actor.noise = "param"
    cfg.actor.extractor_name = "race_car_actor"
    cfg.actor.distribution_name = "squashed_gaussian"
    cfg.actor.distribution_kwargs = {}
    cfg.actor.residual = True
    cfg.actor.entropy_correction = False
    cfg.actor.mlp.hidden_dims = exp12.ACTOR_HIDDEN_DIMS if actor == "state" else None
    cfg.actor.mlp.activation = exp12.ACTOR_ACTIVATION
    cfg.actor.mlp.weight_init = exp12.ACTOR_WEIGHT_INIT
    cfg.log.verbose, cfg.log.interval, cfg.log.window = False, 500, 500
    cfg.log.csv_logger, cfg.log.tensorboard_logger, cfg.log.wandb_logger = True, False, False
    return cfg


# ------------------------------------------------------------------------ main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--algo", required=True, choices=ALGOS)
    parser.add_argument("--actor", required=True, choices=ACTORS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--val-freq", type=int, default=VAL_FREQ)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--entropy-coord", choices=ENTROPY_COORDS, default=None,
                        help="SAC-ZOP only; default physical (phase 3). SAC-FOP always uses z")
    parser.add_argument("--pair-weight", type=float, default=PAIR_WEIGHT,
                        help="SAC-FOP only: weight of the pair loss (phase 3: 10; 0 = no pair supervision)")
    args = parser.parse_args()
    if args.algo == "zop" and args.pair_weight != PAIR_WEIGHT:
        raise SystemExit("--pair-weight applies to SAC-FOP only (SAC-ZOP has no pair loss)")
    if args.pair_weight < 0:
        raise SystemExit("--pair-weight must be >= 0")
    if args.algo == "fop" and args.entropy_coord == "physical":
        raise SystemExit("SAC-FOP measures the entropy in z (exp12's trainer); --entropy-coord physical is not available")
    coord = "z" if args.algo == "fop" else (args.entropy_coord or "physical")
    out = run_dir(B.EXPERIMENT, args.run_name or run_name(args.algo, args.actor, args.seed, coord,
                                                          args.pair_weight))
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")

    kwargs = pairs3.platform_kwargs(threads=args.threads, mu_bounds=MU_BOX, mu_default=MU_START)
    if args.algo == "fop":
        cfg = build_trainer_cfg(args.seed, args.steps, args.val_freq,
                                dict(actor=args.actor, alpha="auto", pair_weight=args.pair_weight))
        cfg.lr_q, cfg.lr_pi, cfg.lr_alpha = LR_Q, LR_PI[args.actor], LR_ALPHA
        cfg.init_alpha, cfg.target_entropy = INIT_ALPHA, TARGET_ENTROPY
        cfg.gamma, cfg.tau, cfg.batch_size, cfg.buffer_size = GAMMA, TAU, BATCH, BUFFER
    else:
        cfg = zop_cfg(args.seed, args.steps, args.val_freq, args.actor)
    record = manifest.start(out, B.EXPERIMENT, dict(phase=3, algo=args.algo, actor=args.actor,
                                                    entropy_coordinate=coord,
                                                    pair_weight=args.pair_weight if args.algo == "fop" else None,
                                                    trainer=asdict(cfg), controller=kwargs), seed=args.seed)
    status, trainer, t0 = "failed", None, time.monotonic()
    try:
        switches = B.configure_evaluation()
        train_env = M.make_train_env(args.seed)          # a sub-step beyond 0.12 m: -600, ends
        controller = exp12.make_controller(**kwargs)
        common = dict(cfg=cfg, val_env=exp12.make_env(), train_env=train_env, controller=controller,
                      output_path=out, device="cpu", dtype=torch.float32)
        if args.algo == "fop":
            trainer = FopTrainer3(**common)
        else:
            trainer = ZopTrainer3(**common)
            trainer.use_scaling_critic(train_env.observation_space)
            trainer.entropy_z = coord == "z"
        trainer.controller_kwargs = kwargs
        trainer.fallback = exp12.Fallback(kwargs, exp12.make_env().unwrapped.cfg)
        trainer.actor_start_step = ACTOR_START
        trainer.critic_min_updates = CRITIC_MIN_UPDATES
        trainer.policy_delay = POLICY_DELAY
        trainer._latched = None
        actor_init = exp12.align_actor_to_anchor(trainer.pi, MU_START)
        if args.actor == "global":
            install_episode_latch(trainer)
        pair_info = None
        if args.algo == "fop":
            trainer.fallback_is_failure = False
            trainer.fallback_penalty = 0.0
            trainer.mask_simultaneous_active = False
            trainer.kkt_mask_tol = 1.01 * float(kwargs["tol"])
            trainer.actor_terms = "all"
            trainer.episode_id_base = 100_000
            trainer.current_state_pi_kwargs = {}
            dev, dt = trainer.device, trainer.buffer.tensor_dtype
            d = pairs3.data_dir()
            train_pairs = PairDataset(d / "train.jsonl", dev, dt, seed=args.seed + 73, obs_dims=M.OBS_ENV)
            hold_pairs = PairDataset(d / "holdout.jsonl", dev, dt, seed=args.seed + 79, obs_dims=M.OBS_ENV)
            trainer.pair_buffer = train_pairs        # sampled only when the weight is positive
            trainer.pair_weight = args.pair_weight
            trainer.pair_batch_size = PAIR_BATCH
            trainer.pair_loss_mode = "slope"
            trainer.pair_target_scale = train_pairs.robust_target_scale("slope")
            trainer.pair_holdouts = {"p3": hold_pairs}
            trainer.cliff_pair_buffer = None
            trainer.cliff_pair_weight = 0.0
            pair_info = dict(weight=args.pair_weight, batch=PAIR_BATCH, target_scale=trainer.pair_target_scale,
                             files={k: dict(path=str(d / f"{k}.jsonl"), sha256=sha256_file(d / f"{k}.jsonl"))
                                    for k in ("train", "holdout")},
                             records=dict(train=len(train_pairs), holdout=len(hold_pairs)))
        exp12.save_json(out / "run_config.json", dict(
            experiment=B.EXPERIMENT, phase=3, algo=args.algo, actor=args.actor, seed=args.seed,
            steps=args.steps, trainer=asdict(cfg), controller=kwargs, switches=switches,
            reward=asdict(exp12.REWARD), timeout_penalty=exp12.TIMEOUT_PENALTY,
            training_violation=dict(substep_n_max=M.N_MAX_MARGIN, fallback_ends_episode=False,
                                    penalty=float(exp12.REWARD.w_violation)),
            mu_box=list(MU_BOX), mu_start=MU_START, actor_init=actor_init,
            train_start=TRAIN_START, actor_start_step=ACTOR_START, critic_min_updates=CRITIC_MIN_UPDATES,
            policy_delay=POLICY_DELAY, target_entropy=trainer.target_entropy,
            entropy_norm=getattr(trainer, "entropy_norm", None),
            entropy_coordinate=coord,
            log_scale=float(torch.log(trainer.pi.param_distribution.scale).sum()),
            normalised_entropy_max=float((np.log(2.0) if coord == "z" else
                                          np.log(2.0 * float(trainer.pi.param_distribution.scale[0])))
                                         / getattr(trainer, "entropy_norm", 1.0)),
            critic=("scaling extractor, Q(s, mu)" if args.algo == "zop" else "scaling extractor, Q(s, u)"),
            validation_starts=list(B.VALIDATION_STARTS), rules=list(B.RULES), primary_rule=B.PRIMARY_RULE,
            pair_supervision=pair_info))
        trainer.run()
        status = "finished"
    finally:
        wall = time.monotonic() - t0
        timing = dict(wall_time_s=wall, train_steps=int(trainer.state.step) if trainer is not None else 0,
                      critic_updates=getattr(trainer, "critic_updates", 0),
                      actor_updates=getattr(trainer, "actor_updates", 0))
        if trainer is not None:
            timing["seconds_per_step"] = wall / max(1, timing["train_steps"])
            exp12.save_json(out / "timing.json", timing)
        vals = sorted((json.loads(p.read_text()) for p in out.glob("validation_*.json")),
                      key=lambda v: v["step"])
        manifest.finish(out, record, status, **timing, validations=[
            dict(step=v["step"], mu_lap_mean=v["summary"][B.PRIMARY_RULE]["mu_lap_mean"],
                 **{f"{rule}_{k}": v["summary"][rule][k] for rule in B.RULES
                    for k in ("pass_count", "mean_lap_passed")}) for v in vals])


if __name__ == "__main__":
    main()
