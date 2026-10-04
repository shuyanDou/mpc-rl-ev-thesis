"""SAC-FOP on the MPCC progress weight mu, nominal car: the five configurations of the first batch.

Every configuration trains SAC-FOP with the MPCC as the actor's last layer and mu as the only
learnable MPC parameter, on the nominal car, from randomly jittered starts, for 100 000
environment steps (0.1 s each). They differ from the main method in exactly one respect:

    state_fixed_alpha          main method: full observation, alpha fixed at 0.0025, pair weight 10
    state_fixed_alpha_no_pair  pair supervision off (weight 0)
    state_alpha0               no entropy term (alpha = 0)
    state_auto_alpha           alpha tuned automatically towards the target entropy -2
    global_mu_per_lap          the actor sees nothing and draws one mu per lap

Shared settings (PROTOCOL.md has the full list): gamma 0.995, tau 0.02, batch 64, buffer 40 000,
lr_q 3e-4, lr_pi 1e-4, lr_alpha 3e-4 (auto only), two critics, 3 x 256 networks, an update every
4 steps, actor and alpha every 2nd critic update and only from step 700; reward 120 per metre,
-186 per second, +30 on completion, -600 on violation and on timeout, where a substep beyond
|n| = 0.17 m and any fallback also count as a violation and end the episode; same-state pair
loss (slope mode, batch 32) on exp13 task 1's pair data; cliff ranking loss, online pair
refresh and the risk model off.

Checkpoints and a validation every 5 000 steps: the deterministic policy drives one lap from
each of the 5 validation starts (and the un-jittered link start, which is not used to select).

    ALLOW_DIRTY=1 python -m formal.mpcc_nominal_training.train --config state_fixed_alpha \
        --seed 0 --steps 400 --val-freq 200 --run-name smoke
    bash formal/mpcc_nominal_training/launch_runs.sh 0 state_auto_alpha global_mu_per_lap
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from formal.common import manifest
from formal.common import mpcc as P
from formal.common.paths import run_dir

import common as exp12                                     # scripts/exp12 (path set by P)
from pair_supervision import PairDataset, evaluate_pair_dataset, sha256_file
from run_sac_fop import create_cfg
from smoke import SmokeTrainer

EXPERIMENT = "mpcc_nominal_training"

CONFIGS = {
    "state_fixed_alpha": dict(actor="state", alpha=0.0025, pair_weight=10.0),
    "state_fixed_alpha_no_pair": dict(actor="state", alpha=0.0025, pair_weight=0.0),
    "state_alpha0": dict(actor="state", alpha=0.0, pair_weight=10.0),
    "state_auto_alpha": dict(actor="state", alpha="auto", pair_weight=10.0),
    "global_mu_per_lap": dict(actor="global", alpha=0.0025, pair_weight=10.0),
}

STEPS = 100_000
VAL_FREQ = 5_000
TRAIN_START = 200          # first gradient update
ACTOR_START = 700          # actor and alpha frozen before this step ...
CRITIC_MIN_UPDATES = 75    # ... and before this many critic updates
POLICY_DELAY = 2
INIT_ALPHA_AUTO = 0.05
TARGET_ENTROPY = -2.0      # in the pre-squash coordinate z (exp12 "entropy_coordinate z")
PAIR_BATCH = 32
BATCH_SOLVER_THREADS = 4


class FormalMpccTrainer(SmokeTrainer):
    """exp12's instrumented SAC-FOP trainer with the formal validation and no buffer on disk."""

    validation_starts: tuple[int, ...] = P.VALIDATION_STARTS

    def singleton_ckpt_modules(self) -> list[str]:
        return []  # formal runs are never resumed, so the replay buffer is not saved

    def _new_episode(self) -> None:
        super()._new_episode()
        self._latched = None    # global_mu_per_lap: a new episode draws a new mu

    def validate(self):
        step = int(self.state.step)
        kwargs = self.controller_kwargs
        controller = exp12.make_controller(**kwargs)   # fresh solver, as in development
        fallback = exp12.Fallback(kwargs, exp12.make_env().unwrapped.cfg)
        train_controller = self.pi.controller
        self.pi.controller = controller
        laps = []
        val_dir = self.output_path / "validation"
        val_dir.mkdir(exist_ok=True)
        try:
            for seed in (P.LINK_START,) + tuple(self.validation_starts):
                env = P.make_start_env(seed)
                result, rows = exp12.rollout(controller, policy=self.pi, fallback=fallback,
                                             env=env, seed=seed)
                laps.append(P.lap_record(result, rows, seed))
                exp12.save_csv(val_dir / f"{step}_seed{seed}.csv", rows)
        finally:
            self.pi.controller = train_controller
        link, val = laps[0], laps[1:]
        summary = P.summarise(val)
        pair = evaluate_pair_dataset(self.q, self.pair_holdout, self.pair_loss_mode,
                                     self.pair_target_scale)
        cliff = evaluate_pair_dataset(self.q, self.cliff_pair_holdout, "rank",
                                      self.cliff_pair_target_scale)
        exp12.save_json(self.output_path / f"validation_{step}.json", dict(
            step=step, summary=summary, link_lap=link, laps=val,
            pair_holdout=pair, cliff_pair_holdout=cliff))
        # The CSV logger freezes its header on the first call, so this key set never changes.
        stats = {k: float(v) for k, v in summary.items()}
        stats |= dict(link_passed=float(link["passed"]),
                      link_lap=float(link["lap_time_interp_s"] or np.nan),
                      link_mu=float(link["mu_lap_mean"]))
        stats |= {f"pair_holdout_{k}": float(v) for k, v in pair.items()}
        stats |= {f"cliff_pair_holdout_{k}": float(v) for k, v in cliff.items()}
        self.report_stats("val", stats, with_smoothing=False)
        print(f"[validation {step}] pass {summary['pass_count']}/{summary['n_laps']} "
              f"lap {summary['mean_lap_passed']:.3f} mu {summary['mu_lap_mean']:.4f} "
              f"p90-p10 {summary['mu_lap_p90_p10']:.4f} link {link['lap_time_interp_s']} "
              f"pair sign {pair['sign_agreement_min']:.3f}", flush=True)
        # leap-c keeps the "best" score; every checkpoint is saved anyway (ckpt_modus "all").
        lap = summary["mean_lap_passed"]
        return float(summary["pass_count"] - (0.01 * lap if np.isfinite(lap) else 1.0))


def install_episode_latch(trainer: FormalMpccTrainer) -> None:
    """Make the exploring actor draw one mu per episode and hold it for the whole lap.

    Only the rollout's call is latched: it is the only non-deterministic call with a batch of
    one (gradient updates use batches of 64, validation is deterministic). The global actor's
    distribution does not depend on the state, so the update itself is unchanged.
    """
    dist = trainer.pi.param_distribution
    inner = dist.forward

    def forward(*args, deterministic=False, anchor=None, **kwargs):
        out = inner(*args, deterministic=deterministic, anchor=anchor, **kwargs)
        if deterministic or out[0].shape[0] != 1:
            return out
        if trainer._latched is None:
            trainer._latched = out
        return trainer._latched

    dist.forward = forward  # instance attribute: the module and its state_dict are unchanged


def build_trainer_cfg(seed: int, steps: int, val_freq: int, spec: dict):
    cfg = create_cfg("race_car_mpcc_v2_mu", seed, variant="fop", ckpt_modus="all").trainer
    cfg.seed = seed
    cfg.train_steps = steps
    cfg.train_start = TRAIN_START
    cfg.val_freq = val_freq
    cfg.val_num_rollouts = 1
    cfg.val_num_render_rollouts = 0
    cfg.val_report_score = "final"
    cfg.batch_size = 64
    cfg.buffer_size = 40_000
    cfg.update_freq = 4
    cfg.gamma = 0.995
    cfg.tau = 0.02
    cfg.soft_update_freq = 1
    cfg.lr_q = 3e-4
    cfg.lr_pi = 1e-4
    if spec["alpha"] == "auto":
        cfg.init_alpha = INIT_ALPHA_AUTO
        cfg.lr_alpha = 3e-4
        cfg.target_entropy = TARGET_ENTROPY
    else:
        cfg.init_alpha = float(spec["alpha"])   # 0.0 gives log_alpha = -inf, i.e. alpha = 0
        cfg.lr_alpha = None                     # no temperature optimiser, alpha stays fixed
        cfg.target_entropy = None
    cfg.entropy_reward_bonus = True
    cfg.num_critics = 2
    cfg.critic_extractor_name = "scaling"
    cfg.critic_mlp.hidden_dims = (256, 256, 256)
    cfg.critic_mlp.activation = "relu"
    cfg.critic_mlp.weight_init = "orthogonal"
    cfg.actor.noise = "param"
    cfg.actor.extractor_name = "race_car_actor"
    cfg.actor.mlp.hidden_dims = exp12.ACTOR_HIDDEN_DIMS if spec["actor"] == "state" else None
    cfg.actor.mlp.activation = exp12.ACTOR_ACTIVATION
    cfg.actor.mlp.weight_init = exp12.ACTOR_WEIGHT_INIT
    cfg.actor.distribution_name = "squashed_gaussian"
    cfg.actor.distribution_kwargs = {}
    cfg.actor.residual = True
    cfg.actor.entropy_correction = False
    cfg.log.verbose = False
    cfg.log.interval = 500
    cfg.log.window = 500
    cfg.log.csv_logger = True
    cfg.log.tensorboard_logger = False
    cfg.log.wandb_logger = False
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--val-freq", type=int, default=VAL_FREQ)
    parser.add_argument("--threads", type=int, default=BATCH_SOLVER_THREADS,
                        help="batch-solver threads; they do not change any result (exp12 docs/07)")
    parser.add_argument("--run-name", default=None, help="default: <config>_seed<seed>")
    args = parser.parse_args()
    spec = CONFIGS[args.config]

    out = run_dir(EXPERIMENT, args.run_name or f"{args.config}_seed{args.seed}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")

    kwargs = P.controller_kwargs(threads=args.threads)
    cfg = build_trainer_cfg(args.seed, args.steps, args.val_freq, spec)
    record = manifest.start(out, EXPERIMENT, dict(
        config=args.config, spec=spec, trainer=asdict(cfg), controller=kwargs), seed=args.seed)
    status, trainer, t0 = "failed", None, time.monotonic()
    try:
        switches = P.configure(log_file=out / "notes.md")
        exp12.HARD_SUBSTEP_FAILURE = True    # a substep beyond 0.17 m ends the episode, -600
        torch.set_num_threads(1)

        train_env = P.make_perturbed_env(P.NOMINAL, P.INIT_JITTER, seed=args.seed)
        trainer = FormalMpccTrainer(cfg=cfg, val_env=exp12.make_env(), train_env=train_env,
                                    controller=exp12.make_controller(**kwargs),
                                    output_path=out, device="cpu", dtype=torch.float32)
        trainer.controller_kwargs = kwargs
        trainer.fallback = exp12.Fallback(kwargs, exp12.make_env().unwrapped.cfg)
        trainer.fallback_is_failure = True                 # a fallback step ends the episode
        trainer.fallback_penalty = float(exp12.REWARD.w_violation)
        trainer.actor_start_step = ACTOR_START
        trainer.critic_min_updates = CRITIC_MIN_UPDATES
        trainer.policy_delay = POLICY_DELAY
        trainer.mask_simultaneous_active = False
        trainer.kkt_mask_tol = 1.01 * float(kwargs["tol"])
        trainer.actor_terms = "all"
        trainer.episode_id_base = 100_000

        dev, dt = trainer.device, trainer.buffer.tensor_dtype
        pair_train = PairDataset(P.PAIR_TRAIN, dev, dt, seed=args.seed + 71, h=None)
        pair_holdout = PairDataset(P.PAIR_HOLDOUT, dev, dt, seed=args.seed + 73,
                                   h=P.PAIR_HOLDOUT_H)
        cliff_holdout = PairDataset(P.CLIFF_HOLDOUT, dev, dt, seed=args.seed + 83)
        trainer.pair_buffer = pair_train          # sampled only when the weight is positive
        trainer.pair_holdout = pair_holdout       # measured at every validation, never trained on
        trainer.pair_weight = float(spec["pair_weight"])
        trainer.pair_batch_size = PAIR_BATCH
        trainer.pair_loss_mode = "slope"
        trainer.pair_target_scale = pair_train.robust_target_scale("slope")
        trainer.cliff_pair_buffer = None          # cliff ranking loss off
        trainer.cliff_pair_holdout = cliff_holdout
        trainer.cliff_pair_weight = 0.0
        trainer.cliff_pair_batch_size = PAIR_BATCH
        trainer.cliff_pair_target_scale = cliff_holdout.robust_target_scale("rank")

        actor_init = exp12.align_actor_to_anchor(trainer.pi, P.MU_INIT)
        if spec["actor"] == "global":
            install_episode_latch(trainer)

        exp12.save_json(out / "run_config.json", dict(
            experiment=EXPERIMENT, config=args.config, spec=spec, seed=args.seed,
            steps=args.steps, trainer=asdict(cfg), controller=kwargs, switches=switches,
            reward=asdict(exp12.REWARD), timeout_penalty=exp12.TIMEOUT_PENALTY,
            aligned_reward=dict(substep_violation_ends_episode=True,
                                fallback_ends_episode=True,
                                penalty=float(exp12.REWARD.w_violation)),
            dt=exp12.DT, plant_substeps=exp12.PLANT_SUBSTEPS, saturation=exp12.SATURATION,
            max_steps=exp12.MAX_STEPS, hard_n_max=exp12.HARD_N_MAX,
            curvature_preview=list(exp12.CURVATURE_PREVIEW),
            mu_box_used=list(P.MU_BOX), mu_start=P.MU_INIT,
            fallback_default_mu=float(trainer.fallback.default_mu),
            train_start=TRAIN_START, actor_start_step=ACTOR_START,
            critic_min_updates=CRITIC_MIN_UPDATES, policy_delay=POLICY_DELAY,
            target_entropy=trainer.target_entropy, entropy_norm=trainer.entropy_norm,
            alpha_initial=float(trainer.log_alpha.exp()),
            alpha_trained=trainer.alpha_optim is not None,
            train_start_jitter=list(P.INIT_JITTER),
            validation_starts=list(P.VALIDATION_STARTS), link_start=P.LINK_START,
            actor=dict(kind=spec["actor"], init=actor_init,
                       latch_one_mu_per_episode=spec["actor"] == "global",
                       observation_dim=int(train_env.observation_space.shape[0]),
                       actor_input_dim=int(trainer.pi.extractor.output_size),
                       n_parameters=int(sum(q.numel() for q in trainer.pi.mlp.parameters()))),
            pair_supervision=dict(
                weight=float(spec["pair_weight"]), mode="slope", batch_size=PAIR_BATCH,
                target_scale=trainer.pair_target_scale,
                train=dict(path=str(P.PAIR_TRAIN), sha256=sha256_file(P.PAIR_TRAIN),
                           records=len(pair_train)),
                holdout=dict(path=str(P.PAIR_HOLDOUT), sha256=sha256_file(P.PAIR_HOLDOUT),
                             h=P.PAIR_HOLDOUT_H, records=len(pair_holdout)),
                cliff_holdout=dict(path=str(P.CLIFF_HOLDOUT),
                                   sha256=sha256_file(P.CLIFF_HOLDOUT),
                                   records=len(cliff_holdout))),
            off=["cliff ranking loss", "online pair refresh", "risk model",
                 "stratified replay", "active-set mask"]))

        trainer.run()
        status = "finished"
    finally:
        wall = time.monotonic() - t0
        timing = dict(wall_time_s=wall,
                      train_steps=int(trainer.state.step) if trainer is not None else 0,
                      critic_updates=getattr(trainer, "critic_updates", 0),
                      actor_updates=getattr(trainer, "actor_updates", 0),
                      alpha_updates=getattr(trainer, "alpha_updates", 0))
        if trainer is not None:
            timing["seconds_per_step"] = wall / max(1, timing["train_steps"])
            exp12.save_json(out / "timing.json", timing)
        vals = sorted((json.loads(p.read_text()) for p in out.glob("validation_*.json")),
                      key=lambda v: v["step"])
        best = min(vals, key=lambda v: (P.selection_key(v["summary"]), v["step"])) if vals else None
        manifest.finish(out, record, status, **timing,
                        validations=[dict(step=v["step"], **{k: v["summary"][k] for k in (
                            "pass_count", "mean_lap_passed", "mu_lap_mean", "mu_lap_p90_p10")})
                            for v in vals],
                        selected_step=best["step"] if best else None)


if __name__ == "__main__":
    main()
