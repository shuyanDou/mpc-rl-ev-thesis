"""E5a, E5b and E6 of PROTOCOL.md: SAC-FOP under the 0.12 m training rule, nominal car.

    e5a   schedule backbone + network residual, pair supervision (E4a + E4b, 32 + 32 per update)
    e5b   the same without pair supervision
    e6    the network actor of the nominal training (8 inputs), box [0.11, 0.14], initial
          mu 0.125, automatic alpha, pair supervision on E4b

Shared with the nominal training (formal/mpcc_nominal_training): the exp12 instrumented
SAC-FOP trainer, gamma 0.995, tau 0.02, batch 64, buffer 40 000, lr_q 3e-4, two critics
3 x 256 on the 11 (e6) or 14 (e5) observations, an update every 4 steps from step 200, actor and
alpha every 2nd critic update from step 700; reward 120 per metre, -186 per second, +30 on
completion, -600 on violation and timeout. Changed by the protocol: a sub-step beyond 0.12 m is
a violation, every fallback ends the episode with -600, alpha automatic (initial 0.05),
validation on 20 starts under both pass rules, selection under pass_012.

    ALLOW_DIRTY=1 python -m formal.mpcc_margin_schedule.train --config e5a --seed 0 \
        --steps 1200 --val-freq 600 --run-name smoke_e5a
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
from pair_supervision import PairBatch, PairDataset, evaluate_pair_dataset, sha256_file
from smoke import SmokeTrainer

from formal.mpcc_nominal_training.train import build_trainer_cfg
from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.actor import BACKBONE_BOX, RESIDUAL_BOUND, ScheduleResidualActor

CONFIGS = {
    "e5a": dict(actor="schedule_residual", pair_weight=10.0),
    "e5b": dict(actor="schedule_residual", pair_weight=0.0),
    "e6": dict(actor="state", pair_weight=10.0),
}
STEPS = 100_000
VAL_FREQ = 5_000
TRAIN_START = 200
ACTOR_START = 700
CRITIC_MIN_UPDATES = 75
POLICY_DELAY = 2
INIT_ALPHA = 0.05
LR_ALPHA = 3e-4
TARGET_ENTROPY_PER_DIM = -2.0
LR_BACKBONE = 3e-4
LR_RESIDUAL = 1e-4
LR_PI_E6 = 1e-4
E6_BOX = (0.11, 0.14)
MU_START = 0.125
PAIR_BATCH_E5 = 64        # 32 from E4a + 32 from E4b
PAIR_BATCH_E6 = 32
BATCH_SOLVER_THREADS = 4


class TwoSourcePairs:
    """E4a and E4b as one pair replay: every sample is half from each (PROTOCOL.md E5a)."""

    def __init__(self, a: PairDataset, b: PairDataset) -> None:
        self.a, self.b = a, b

    def __len__(self) -> int:
        return len(self.a) + len(self.b)

    @staticmethod
    def _cat(x: PairBatch, y: PairBatch) -> PairBatch:
        hi = lambda p: p.obs if p.obs_hi is None else p.obs_hi  # noqa: E731
        return PairBatch(*(torch.cat([getattr(x, f), getattr(y, f)]) for f in
                           ("obs", "u_lo", "u_hi", "dmu", "dG", "weight")),
                         obs_hi=torch.cat([hi(x), hi(y)]))

    def sample(self, n: int) -> PairBatch:
        return self._cat(self.a.sample(n // 2), self.b.sample(n - n // 2))

    def robust_target_scale(self, mode) -> float:
        t = torch.cat([self.a.target(mode), self.b.target(mode)]).abs().cpu().numpy()
        scale = float(np.median(t))
        return scale if np.isfinite(scale) and scale >= 1e-6 else 1.0


class MarginTrainer(SmokeTrainer):
    """exp12's instrumented SAC-FOP trainer with this protocol's validation, no buffer on disk."""

    is_schedule_actor = False

    def singleton_ckpt_modules(self) -> list[str]:
        return []

    def actor_critic_obs(self, o: torch.Tensor) -> torch.Tensor:
        if not self.is_schedule_actor or self.pi.last_backbone is None:
            return o
        o = o.clone()
        o[:, M.COL_MU_S:M.COL_PREV] = self.pi.last_backbone
        return o

    def validate(self):
        step = int(self.state.step)
        controller = exp12.make_controller(**self.controller_kwargs)    # fresh solver
        fallback = exp12.Fallback(self.controller_kwargs, exp12.make_env().unwrapped.cfg)
        train_controller = self.pi.controller
        self.pi.controller = controller
        backbone = self.pi.backbone_mean() if self.is_schedule_actor else None
        laps = []
        val_dir = self.output_path / "validation"
        val_dir.mkdir(exist_ok=True)
        try:
            for seed in M.VALIDATION_STARTS:
                rec, rows = M.drive(controller, fallback, seed, policy=self.pi, backbone=backbone,
                                    save_rows=True)
                laps.append(rec)
                exp12.save_csv(val_dir / f"{step}_seed{seed}.csv", rows)
        finally:
            self.pi.controller = train_controller
        summary = {rule: M.summarise(laps, rule) for rule in M.RULES}
        holdouts = {name: evaluate_pair_dataset(self.q, ds, "slope", self.pair_target_scale)
                    for name, ds in self.pair_holdouts.items()}
        exp12.save_json(self.output_path / f"validation_{step}.json", dict(
            step=step, summary=summary, laps=laps, backbone=backbone, pair_holdout=holdouts))
        stats = {}
        for rule in M.RULES:
            stats |= {f"{rule}_{k}": float(v) for k, v in summary[rule].items()}
        if backbone is not None:
            stats |= dict(backbone_mu_s=backbone[0], backbone_mu_c=backbone[1])
        for name, m in holdouts.items():
            stats |= {f"pair_{name}_{k}": float(v) for k, v in m.items()}
        self.report_stats("val", stats, with_smoothing=False)
        s = summary[M.PRIMARY_RULE]
        print(f"[validation {step}] pass_012 {s['pass_count']}/{s['n_laps']} "
              f"lap {s['mean_lap_passed']:.3f} | pass_017 {summary['pass_017']['pass_count']} | "
              f"mu {s['mu_lap_mean']:.4f} p90-p10 {s['mu_lap_p90_p10']:.4f} backbone {backbone} | "
              + " ".join(f"{n} bal {m['balanced_sign_accuracy_min']:.3f}"
                         for n, m in holdouts.items()), flush=True)
        lap = s["mean_lap_passed"]
        return float(s["pass_count"] - (0.01 * lap if np.isfinite(lap) else 1.0))


def pair_data_dirs():
    root = run_dir(M.EXPERIMENT, "x").parent
    return root / "pairs_a_data", root / "pairs_b_data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--val-freq", type=int, default=VAL_FREQ)
    parser.add_argument("--threads", type=int, default=BATCH_SOLVER_THREADS)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    spec = CONFIGS[args.config]
    schedule = spec["actor"] == "schedule_residual"

    out = run_dir(M.EXPERIMENT, args.run_name or f"{args.config}_seed{args.seed}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")

    if schedule:
        kwargs = P.controller_kwargs(threads=args.threads,
                                     mu_bounds=(BACKBONE_BOX[0] - RESIDUAL_BOUND,
                                                BACKBONE_BOX[1] + RESIDUAL_BOUND),
                                     mu_default=MU_START)
    else:
        kwargs = P.controller_kwargs(threads=args.threads, mu_bounds=E6_BOX, mu_default=MU_START)
    nominal_spec = dict(actor="state" if not schedule else "global", alpha="auto",
                        pair_weight=spec["pair_weight"])
    cfg = build_trainer_cfg(args.seed, args.steps, args.val_freq, nominal_spec)
    cfg.actor.mlp.hidden_dims = exp12.ACTOR_HIDDEN_DIMS     # replaced below for e5
    cfg.init_alpha = INIT_ALPHA
    cfg.lr_alpha = LR_ALPHA
    n_dims = 3 if schedule else 1
    cfg.target_entropy = TARGET_ENTROPY_PER_DIM * n_dims
    cfg.lr_pi = LR_BACKBONE if schedule else LR_PI_E6
    record = manifest.start(out, M.EXPERIMENT, dict(
        config=args.config, spec=spec, trainer=asdict(cfg), controller=kwargs), seed=args.seed)
    status, trainer, t0 = "failed", None, time.monotonic()
    try:
        switches = P.configure(log_file=out / "notes.md")
        exp12.HARD_SUBSTEP_FAILURE = True       # evaluation envs: a sub-step beyond 0.17 m ends a lap
        torch.set_num_threads(1)

        base_env = M.make_train_env(args.seed)                  # 0.12 m violation
        holder = {}
        train_env = (M.ScheduleObsWrapper(base_env, lambda: holder["actor"].sample_backbone())
                     if schedule else base_env)
        controller = exp12.make_controller(**kwargs)
        trainer = MarginTrainer(cfg=cfg, val_env=exp12.make_env(), train_env=train_env,
                                controller=controller, output_path=out, device="cpu",
                                dtype=torch.float32)
        trainer.controller_kwargs = kwargs
        trainer.fallback = exp12.Fallback(kwargs, exp12.make_env().unwrapped.cfg)
        trainer.fallback_is_failure = True
        trainer.fallback_penalty = float(exp12.REWARD.w_violation)
        trainer.actor_start_step = ACTOR_START
        trainer.critic_min_updates = CRITIC_MIN_UPDATES
        trainer.policy_delay = POLICY_DELAY
        trainer.mask_simultaneous_active = False
        trainer.kkt_mask_tol = 1.01 * float(kwargs["tol"])
        trainer.actor_terms = "all"
        trainer.episode_id_base = 100_000

        if schedule:
            actor = ScheduleResidualActor(controller, train_env.observation_space).to("cpu")
            holder["actor"] = actor
            trainer.pi = actor
            trainer.pi_optim = torch.optim.Adam([
                dict(params=list(actor.backbone.parameters()), lr=LR_BACKBONE),
                dict(params=list(actor.residual.parameters()), lr=LR_RESIDUAL)])
            trainer.is_schedule_actor = True
            trainer.current_state_pi_kwargs = dict(resample_backbone=True)
            actor_init = dict(mode="backbone_box_centre_residual_zero",
                              backbone_mean=actor.backbone_mean(), backbone_box=list(BACKBONE_BOX),
                              residual_bound=RESIDUAL_BOUND, log_std_init=0.0)
        else:
            actor_init = exp12.align_actor_to_anchor(trainer.pi, MU_START)
            trainer.current_state_pi_kwargs = {}

        dev, dt = trainer.device, trainer.buffer.tensor_dtype
        dir_a, dir_b = pair_data_dirs()
        obs_dims = M.OBS_AUG if schedule else M.OBS_ENV
        pb_train = PairDataset(dir_b / "train.jsonl", dev, dt, seed=args.seed + 73, obs_dims=obs_dims)
        pb_hold = PairDataset(dir_b / "holdout.jsonl", dev, dt, seed=args.seed + 79, obs_dims=obs_dims)
        holdouts = {"b": pb_hold}
        files = {"b_train": dir_b / "train.jsonl", "b_holdout": dir_b / "holdout.jsonl"}
        if schedule:
            pa_train = PairDataset(dir_a / "train.jsonl", dev, dt, seed=args.seed + 71)
            pa_hold = PairDataset(dir_a / "holdout.jsonl", dev, dt, seed=args.seed + 77)
            holdouts = {"a": pa_hold, "b": pb_hold}
            files |= {"a_train": dir_a / "train.jsonl", "a_holdout": dir_a / "holdout.jsonl"}
            pairs = TwoSourcePairs(pa_train, pb_train)
            trainer.pair_batch_size = PAIR_BATCH_E5
        else:
            pairs = pb_train
            trainer.pair_batch_size = PAIR_BATCH_E6
        trainer.pair_buffer = pairs
        trainer.pair_weight = float(spec["pair_weight"])
        trainer.pair_loss_mode = "slope"
        trainer.pair_target_scale = pairs.robust_target_scale("slope")
        trainer.pair_holdouts = holdouts
        trainer.cliff_pair_buffer = None
        trainer.cliff_pair_weight = 0.0

        exp12.save_json(out / "run_config.json", dict(
            experiment=M.EXPERIMENT, config=args.config, spec=spec, seed=args.seed,
            steps=args.steps, trainer=asdict(cfg), controller=kwargs, switches=switches,
            reward=asdict(exp12.REWARD), timeout_penalty=exp12.TIMEOUT_PENALTY,
            training_violation=dict(substep_n_max=M.N_MAX_MARGIN, fallback_ends_episode=True,
                                    penalty=float(exp12.REWARD.w_violation)),
            dt=exp12.DT, plant_substeps=exp12.PLANT_SUBSTEPS, saturation=exp12.SATURATION,
            max_steps=exp12.MAX_STEPS, curvature_preview=list(exp12.CURVATURE_PREVIEW),
            mu_start=MU_START, fallback_default_mu=float(trainer.fallback.default_mu),
            train_start=TRAIN_START, actor_start_step=ACTOR_START,
            critic_min_updates=CRITIC_MIN_UPDATES, policy_delay=POLICY_DELAY,
            target_entropy=trainer.target_entropy, entropy_norm=trainer.entropy_norm,
            alpha_initial=float(trainer.log_alpha.exp()), alpha_trained=trainer.alpha_optim is not None,
            learning_rates=dict(q=cfg.lr_q, alpha=LR_ALPHA,
                                **(dict(backbone=LR_BACKBONE, residual=LR_RESIDUAL) if schedule
                                   else dict(pi=LR_PI_E6))),
            validation_starts=list(M.VALIDATION_STARTS), rules=list(M.RULES),
            primary_rule=M.PRIMARY_RULE,
            actor=dict(kind=spec["actor"], init=actor_init,
                       observation_dim=int(train_env.observation_space.shape[0]),
                       n_parameters=int(sum(q.numel() for q in trainer.pi.mlp.parameters()))),
            pair_supervision=dict(
                weight=float(spec["pair_weight"]), mode="slope",
                batch_size=trainer.pair_batch_size, target_scale=trainer.pair_target_scale,
                obs_dims=obs_dims,
                files={k: dict(path=str(p), sha256=sha256_file(p)) for k, p in files.items()},
                records=dict(b_train=len(pb_train), b_holdout=len(pb_hold),
                             **(dict(a_train=len(pa_train), a_holdout=len(pa_hold))
                                if schedule else {})))))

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
        best = (min(vals, key=lambda v: (M.selection_key(v["summary"][M.PRIMARY_RULE]), v["step"]))
                if vals else None)
        manifest.finish(out, record, status, **timing,
                        validations=[dict(step=v["step"], backbone=v.get("backbone"), **{
                            f"{rule}_{k}": v["summary"][rule][k] for rule in M.RULES
                            for k in ("pass_count", "mean_lap_passed")},
                            mu_lap_mean=v["summary"][M.PRIMARY_RULE]["mu_lap_mean"])
                            for v in vals],
                        selected_step=best["step"] if best else None)


if __name__ == "__main__":
    main()
