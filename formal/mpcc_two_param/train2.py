"""PROTOCOL.md: SAC-FOP and SAC-ZOP learning (ln mu, ln q_c) on the all-100 slack platform,
nominal car, from (mu 0.10, q_c 10).

    python -m formal.mpcc_two_param.train2 --algo zop --actor state --seed 0
    python -m formal.mpcc_two_param.train2 --algo fop --actor state --seed 0 --threads 3

The trainers are formal/mpcc_track_bound/train3.py's (SAC-FOP: exp12's instrumented trainer, here
without pair supervision; SAC-ZOP: leap-c's trainer with phase 3's additions and the entropy in
z), with this protocol's controller (ctrl2.py), fallback, actor alignment, training starts
(n ~ U[-0.02, 0.02] only) and validation (20 n-only starts 7000-7019, rule track_012, per-lap
parameter profiles kept for the position-dependence test).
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

import common as exp12                                            # scripts/exp12
from prefill_boundary import make_perturbed_env                   # scripts/exp12

from formal.mpcc_mu_qc_map import map as MAP
from formal.mpcc_nominal_training.train import build_trainer_cfg, install_episode_latch
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound import train3 as T3
from formal.mpcc_two_param import ctrl2 as C

EXPERIMENT = "mpcc_two_param"
ALGOS, ACTORS = ("fop", "zop"), ("state", "global")
VAL_STARTS = MAP.VAL_SEEDS                                         # 7000-7019, n only
N_ONLY_JITTER = MAP.N_ONLY_JITTER                                  # (0, 0.02, 0)
S_GRID = np.arange(0.0, 8.70, 0.05)                                # common arc-length grid for profiles
SPREAD_MIN, CORR_MIN = 0.20, 0.80                                  # position-dependence test (PROTOCOL.md)


def make_train_env(seed: int):
    """Nominal car, n-only jittered starts, a sub-step beyond 0.12 m ends the episode with -600."""
    env = make_perturbed_env(P.NOMINAL, N_ONLY_JITTER, seed=seed)
    env.hard_substep_failure = True
    env.hard_n_max = 0.12
    return env


# ------------------------------------------------------------------------ validation

def profile_stats(laps: list[dict]) -> dict:
    """Within-lap spread and start-to-start repeatability of the deterministic parameter profiles."""
    out = {}
    for key in ("ln_mu", "ln_q_c"):
        curves, spreads = [], []
        for r in laps:
            s = np.asarray(r["profile"]["s"])
            v = np.asarray(r["profile"][key])
            m = s > 0.0
            if m.sum() < 5:
                continue
            spreads.append(float(np.percentile(v[m], 90) - np.percentile(v[m], 10)))
            curves.append(np.interp(S_GRID, s[m], v[m]))
        corr = []
        for i in range(len(curves)):
            for j in range(i + 1, len(curves)):
                a, b = curves[i], curves[j]
                if a.std() > 1e-6 and b.std() > 1e-6:
                    corr.append(float(np.corrcoef(a, b)[0, 1]))
        out[key] = dict(spread_median=float(np.median(spreads)) if spreads else float("nan"),
                        repeat_corr_median=float(np.median(corr)) if corr else float("nan"),
                        mean_profile=[round(float(x), 4) for x in np.mean(curves, axis=0)] if curves else [])
        out[key]["position_dependent"] = bool(out[key]["spread_median"] >= SPREAD_MIN
                                              and out[key]["repeat_corr_median"] >= CORR_MIN)
    return out


def summarise(laps: list[dict], rule: str) -> dict:
    ok = [r for r in laps if r[rule]]
    mean = lambda xs: float(np.mean(xs)) if xs else float("nan")  # noqa: E731
    return dict(n_laps=len(laps), pass_count=len(ok),
                mean_lap_passed=mean([r["lap_time_interp_s"] for r in ok]),
                exit_laps=int(sum(r["exit_012"] for r in laps)),
                solver_fail_laps=int(sum(r["solver_fail"] for r in laps)),
                timeout_laps=int(sum(r["timeout"] for r in laps)),
                ln_mu_mean=mean([r["ln_mu_mean"] for r in laps]),
                ln_qc_mean=mean([r["ln_qc_mean"] for r in laps]),
                ln_mu_spread=mean([r["ln_mu_spread"] for r in laps]),
                ln_qc_spread=mean([r["ln_qc_spread"] for r in laps]))


def run_validation2(trainer) -> float:
    """20 laps of the deterministic policy on a fresh controller and fallback."""
    step = int(trainer.state.step)
    controller = C.make_controller(threads=1)
    fallback = C.Fallback2()
    train_controller = trainer.pi.controller
    trainer.pi.controller = controller
    laps = []
    try:
        for seed in VAL_STARTS:
            t = time.monotonic()
            rec = C.drive(controller, fallback, seed, pi=trainer.pi)
            rec["wall_s"] = time.monotonic() - t
            laps.append(rec)
    finally:
        trainer.pi.controller = train_controller
    summary = {rule: summarise(laps, rule) for rule in B.RULES}
    prof = profile_stats(laps)
    exp12.save_json(trainer.output_path / f"validation_{step}.json",
                    dict(step=step, summary=summary, profile=prof, laps=laps))
    stats = {}
    for rule in B.RULES:
        stats |= {f"{rule}_{k}": float(v) for k, v in summary[rule].items()}
    for key in ("ln_mu", "ln_q_c"):
        stats |= {f"{key}_spread_median": prof[key]["spread_median"],
                  f"{key}_repeat_corr_median": prof[key]["repeat_corr_median"]}
    trainer.report_stats("val", stats, with_smoothing=False)
    s = summary[B.PRIMARY_RULE]
    print(f"[validation {step}] track {s['pass_count']}/{s['n_laps']} lap {s['mean_lap_passed']:.3f} | "
          f"mu {np.exp(s['ln_mu_mean']):.3f} q_c {np.exp(s['ln_qc_mean']):.2f} | spread ln_mu "
          f"{prof['ln_mu']['spread_median']:.3f} (corr {prof['ln_mu']['repeat_corr_median']:.2f}) ln_qc "
          f"{prof['ln_q_c']['spread_median']:.3f} (corr {prof['ln_q_c']['repeat_corr_median']:.2f}) | "
          f"exits {s['exit_laps']} fail-laps {s['solver_fail_laps']}", flush=True)
    lap = s["mean_lap_passed"]
    return float(s["pass_count"] - (0.01 * lap if np.isfinite(lap) else 1.0))


class FopTrainer2(T3.FopTrainer3):
    def validate(self):
        return run_validation2(self)


class ZopTrainer2(T3.ZopTrainer3):
    def validate(self):
        return run_validation2(self)


# ------------------------------------------------------------------------ main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--algo", required=True, choices=ALGOS)
    parser.add_argument("--actor", required=True, choices=ACTORS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=T3.STEPS)
    parser.add_argument("--val-freq", type=int, default=T3.VAL_FREQ)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    out = run_dir(EXPERIMENT, args.run_name or f"{args.algo}_{args.actor}_seed{args.seed}")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")

    controller_info = dict(controller="formal/mpcc_two_param/ctrl2.py TwoPlanner", threads=args.threads,
                           ln_mu_box=list(C.LN_MU_BOX), ln_qc_box=list(C.LN_QC_BOX),
                           mu_range=list(C.MU_RANGE), qc_range=list(C.QC_RANGE), default=list(C.DEFAULT),
                           slack_l1_all=C.SLACK_L1, n_bound=0.10, solver_profile="smooth",
                           sqp_max_iter=200, q_l=1.0, terminal="2 q_c n_N^2 + 2 (s_N - theta_N)^2")
    if args.algo == "fop":
        cfg = build_trainer_cfg(args.seed, args.steps, args.val_freq,
                                dict(actor=args.actor, alpha="auto", pair_weight=0.0))
        cfg.lr_q, cfg.lr_pi, cfg.lr_alpha = T3.LR_Q, T3.LR_PI[args.actor], T3.LR_ALPHA
        cfg.init_alpha, cfg.target_entropy = T3.INIT_ALPHA, T3.TARGET_ENTROPY
        cfg.gamma, cfg.tau, cfg.batch_size, cfg.buffer_size = T3.GAMMA, T3.TAU, T3.BATCH, T3.BUFFER
    else:
        cfg = T3.zop_cfg(args.seed, args.steps, args.val_freq, args.actor)
    record = manifest.start(out, EXPERIMENT, dict(algo=args.algo, actor=args.actor, entropy_coordinate="z",
                                                  pair_weight=0.0 if args.algo == "fop" else None,
                                                  trainer=asdict(cfg), controller=controller_info),
                            seed=args.seed)
    status, trainer, t0 = "failed", None, time.monotonic()
    try:
        switches = B.configure_evaluation()
        train_env = make_train_env(args.seed)
        controller = C.make_controller(threads=args.threads)
        common = dict(cfg=cfg, val_env=exp12.make_env(), train_env=train_env, controller=controller,
                      output_path=out, device="cpu", dtype=torch.float32)
        if args.algo == "fop":
            trainer = FopTrainer2(**common)
        else:
            trainer = ZopTrainer2(**common)
            trainer.use_scaling_critic(train_env.observation_space)
            trainer.entropy_z = True
        trainer.controller_kwargs = controller_info
        trainer.fallback = C.Fallback2()
        trainer.actor_start_step = T3.ACTOR_START
        trainer.critic_min_updates = T3.CRITIC_MIN_UPDATES
        trainer.policy_delay = T3.POLICY_DELAY
        trainer._latched = None
        actor_init = C.align_actor(trainer.pi, C.DEFAULT)
        if args.actor == "global":
            install_episode_latch(trainer)
        if args.algo == "fop":
            trainer.fallback_is_failure = False
            trainer.fallback_penalty = 0.0
            trainer.mask_simultaneous_active = False
            trainer.kkt_mask_tol = 1.01 * float(exp12.SOLVER_PROFILES["smooth"]["tol_stat"])
            trainer.actor_terms = "all"
            trainer.episode_id_base = 100_000
            trainer.current_state_pi_kwargs = {}
            trainer.pair_buffer = None
            trainer.pair_weight = 0.0
            trainer.pair_batch_size = 0
            trainer.pair_loss_mode = "slope"
            trainer.pair_target_scale = 1.0
            trainer.pair_holdouts = {}
            trainer.cliff_pair_buffer = None
            trainer.cliff_pair_weight = 0.0
        exp12.save_json(out / "run_config.json", dict(
            experiment=EXPERIMENT, algo=args.algo, actor=args.actor, seed=args.seed, steps=args.steps,
            trainer=asdict(cfg), controller=controller_info, switches=switches,
            reward=asdict(exp12.REWARD), timeout_penalty=exp12.TIMEOUT_PENALTY,
            training_violation=dict(substep_n_max=0.12, fallback_ends_episode=False,
                                    penalty=float(exp12.REWARD.w_violation)),
            training_start_jitter=list(N_ONLY_JITTER), actor_init=actor_init,
            train_start=T3.TRAIN_START, actor_start_step=T3.ACTOR_START,
            critic_min_updates=T3.CRITIC_MIN_UPDATES, policy_delay=T3.POLICY_DELAY,
            target_entropy=trainer.target_entropy, entropy_norm=getattr(trainer, "entropy_norm", None),
            entropy_coordinate="z",
            log_scale=float(torch.log(trainer.pi.param_distribution.scale).sum()),
            normalised_entropy_max=float(2 * np.log(2.0) / getattr(trainer, "entropy_norm", 1.0)),
            critic=("scaling extractor, Q(s, p)" if args.algo == "zop" else "scaling extractor, Q(s, u)"),
            pair_supervision=None, validation_starts=list(VAL_STARTS), rules=list(B.RULES),
            primary_rule=B.PRIMARY_RULE,
            position_dependence_test=dict(s_grid_step=0.05, spread_min=SPREAD_MIN, corr_min=CORR_MIN)))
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
            dict(step=v["step"], **{f"{rule}_{k}": v["summary"][rule][k] for rule in B.RULES
                                    for k in ("pass_count", "mean_lap_passed")},
                 ln_mu_mean=v["summary"][B.PRIMARY_RULE]["ln_mu_mean"],
                 ln_qc_mean=v["summary"][B.PRIMARY_RULE]["ln_qc_mean"],
                 position_dependent={k: v["profile"][k]["position_dependent"] for k in ("ln_mu", "ln_q_c")})
            for v in vals])


if __name__ == "__main__":
    main()
