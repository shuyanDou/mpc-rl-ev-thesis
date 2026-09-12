"""exp08 — MPC+RL (SAC-FOP) on the real-EV Frenet track.

The reinforcement-learning twin of exp07. exp07 runs a *fixed*-cost Frenet
progress-MPC; exp08 makes the MPC cost weights **learnable** and trains a
SAC-FOP policy (leap-c ``SacFopTrainer``) that picks the cost weights per
observation. The vehicle params and the track are identical to exp07
(``FrenetKinematicParams.from_default_vehicle`` + the LMS circuit), so the two
experiments are directly comparable.

Modeled on ``external/leap-c/scripts/run_sac_fop.py``: same trainer config, but
the env is :class:`ev_tv.envs.circle_env.CircleEnv` and the controller is the
differentiable :class:`ev_tv.controllers.sac_fop_planner.FrenetSacFopPlanner`
(wrapped via ``ControllerFromPlanner``) — no leap-c registry needed.

After training, a deterministic closed-loop rollout of the learned policy is
plotted with the same 4-panel summary exp07 uses, and the validation learning
curve is saved alongside it.

Run (source the acados env first):
    source activate.sh
    python experiments/exp08_sac_fop.py --train-steps 5000 --with-val
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import casadi as ca
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("ACADOS_SOURCE_DIR", str(_REPO / "external" / "acados"))
_acados_lib = str(_REPO / "external" / "acados" / "lib")
if _acados_lib not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = _acados_lib + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")

import torch  # noqa: E402

from leap_c.run import default_output_path, init_run  # noqa: E402
from leap_c.torch.rl.sac_fop import SacFopTrainer, SacFopTrainerConfig  # noqa: E402

from ev_tv.controllers.sac_fop_planner import (  # noqa: E402
    FrenetSacFopPlannerConfig,
    build_frenet_controller,
)
from ev_tv.envs.circle_env import CircleEnv  # noqa: E402
from ev_tv.metrics.kpi import centerline_rms, lap_time, max_speed  # noqa: E402
from ev_tv.reference.circle_track import CircleTrack  # noqa: E402
from ev_tv.reference.spline_track import load_lms_track  # noqa: E402
from ev_tv.utils.plotting import plot_frenet_run  # noqa: E402
from ev_tv.vehicle.frenet_kinematic import (  # noqa: E402
    I_DELTA,
    I_N,
    I_S,
    I_V,
    N_STATE,
    define_a_long_a_lat_exprs,
)
from ev_tv.vehicle.params import FrenetKinematicParams  # noqa: E402


def _a_lat_fn(params: FrenetKinematicParams) -> ca.Function:
    x = ca.SX.sym("x", N_STATE)
    _, a_lat = define_a_long_a_lat_exprs(x, params)
    return ca.Function("a_lat", [x], [a_lat])


def make_trainer_config(
    *,
    seed: int,
    train_steps: int,
    variant: str,
    with_val: bool,
    ckpt_modus: str,
) -> SacFopTrainerConfig:
    """SAC-FOP trainer config, mirroring run_sac_fop.create_cfg's trainer section."""
    cfg = SacFopTrainerConfig()

    cfg.seed = seed
    cfg.train_steps = train_steps
    cfg.train_start = 0
    # A few validations across the run when enabled; otherwise use val_freq only
    # to pace checkpoint saving.
    cfg.val_freq = max(train_steps // 5, 1)
    cfg.val_num_rollouts = 5
    cfg.val_deterministic = True
    cfg.val_num_render_rollouts = 0
    cfg.val_render_mode = "rgb_array"
    cfg.val_report_score = "cum"
    cfg.ckpt_modus = ckpt_modus

    cfg.batch_size = 64
    cfg.buffer_size = 1_000_000
    cfg.gamma = 0.99
    cfg.tau = 0.005
    cfg.soft_update_freq = 1
    cfg.lr_q = 1e-3
    cfg.lr_pi = 1e-3
    cfg.lr_alpha = 1e-3
    cfg.init_alpha = 0.02
    cfg.target_entropy = None
    cfg.entropy_reward_bonus = True
    cfg.num_critics = 2
    cfg.update_freq = 4

    cfg.log.verbose = True
    cfg.log.interval = 1_000
    cfg.log.window = 10_000
    cfg.log.csv_logger = True
    cfg.log.tensorboard_logger = True
    cfg.log.wandb_logger = False
    cfg.log.wandb_init_kwargs = {}

    cfg.critic_mlp.hidden_dims = (256, 256, 256)
    cfg.critic_mlp.activation = "relu"
    cfg.critic_mlp.weight_init = "orthogonal"

    # Variant: fop = param noise, no entropy correction; fopc = param noise +
    # entropy correction; foa = action noise (deterministic params).
    if variant == "foa":
        cfg.actor.noise = "action"
        cfg.actor.entropy_correction = False
    else:
        cfg.actor.noise = "param"
        cfg.actor.entropy_correction = variant == "fopc"
    cfg.actor.extractor_name = "identity"
    cfg.actor.distribution_name = "squashed_gaussian"
    cfg.actor.residual = False
    cfg.actor.mlp.hidden_dims = (256, 256, 256)
    cfg.actor.mlp.activation = "relu"
    cfg.actor.mlp.weight_init = "orthogonal"

    return cfg


def make_track(args):
    if args.track == "lms":
        track = load_lms_track(scale=args.scale, n_max=args.n_max)
        planner_cfg = FrenetSacFopPlannerConfig(
            N_horizon=50, T_horizon=2.0, sref_lookahead=40.0,
            mode=args.mode, param_range=args.param_range,
        )
        sim_time = args.sim_time or 150.0
    else:
        track = CircleTrack(radius=args.radius, n_max=args.n_max)
        planner_cfg = FrenetSacFopPlannerConfig(
            N_horizon=50, T_horizon=1.0, sref_lookahead=25.0,
            mode=args.mode, param_range=args.param_range,
        )
        sim_time = args.sim_time or 50.0
    return track, planner_cfg, sim_time


def final_rollout(trainer: SacFopTrainer, params, track, dt: float, max_steps: int) -> dict:
    """Run one deterministic closed-loop episode with the trained policy."""
    env = CircleEnv(params, track, dt=dt, num_substeps=3, max_steps=max_steps)
    obs, _ = env.reset()
    state = None
    history = [obs.copy()]
    n_fail = 0
    while True:
        action, state, stats = trainer.act(obs, deterministic=True, state=state)
        status = getattr(state, "status", None)
        if status is not None and np.any(np.asarray(status) != 0):
            n_fail += 1
        obs, _r, terminated, truncated, _info = env.step(action)
        history.append(obs.copy())
        if terminated or truncated:
            break
    hist = np.asarray(history)
    return {
        "hist": hist,
        "t": np.arange(hist.shape[0]) * dt,
        "a_lat": np.asarray(_a_lat_fn(params)(hist.T)).flatten(),
        "n_fail": n_fail,
        "kpi": {
            "v_max": max_speed(hist[:, I_V]),
            "rms": centerline_rms(hist[:, I_N]),
            "lap": lap_time(hist[:, I_S], dt, track.pathlength),
            "steps": hist.shape[0] - 1,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--track", choices=["lms", "circle"], default="lms")
    p.add_argument("--mode", choices=["fast", "centerline"], default="fast",
                   help="cost preset the learnable weights are centered on")
    p.add_argument("--variant", choices=["fop", "fopc", "foa"], default="fop")
    p.add_argument("--train-steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--with-val", action="store_true", help="enable validation env + scoring")
    p.add_argument("--scale", type=float, default=120.0, help="LMS geometric scale")
    p.add_argument("--radius", type=float, default=150.0, help="circle radius [m]")
    p.add_argument("--n-max", type=float, default=1.75, help="lane half-width [m]")
    p.add_argument("--param-range", type=float, default=0.1,
                   help="learnable cost-weight box half-width (fraction of default)")
    p.add_argument("--sim-time", type=float, default=None, help="episode cap [s]")
    p.add_argument("--output-path", type=Path, default=None)
    p.add_argument("--reuse-code-dir", type=Path, default=None,
                   help="reuse compiled acados code from here (else a temp dir)")
    args = p.parse_args()

    # leap-c's SacFopTrainer casts only the critic to the trainer dtype (not the
    # actor MLP), so float64 mixes dtypes and crashes -> stick to float32, which
    # is the standard RL precision (the acados diff-MPC stays double internally).
    dtype = torch.float32
    ckpt_modus = "best" if args.with_val else "last"

    params = FrenetKinematicParams.from_default_vehicle()
    track, planner_cfg, sim_time = make_track(args)
    planner_cfg.dtype = dtype
    dt = planner_cfg.T_horizon / planner_cfg.N_horizon
    max_steps = int(sim_time / dt)

    tags = [f"sac_{args.variant}", args.track, args.mode]
    output_path = args.output_path or default_output_path(seed=args.seed, tags=tags)

    print(f"exp08  track={args.track}  lap={track.pathlength:.0f} m  n_max=±{track.n_max} m")
    print(f"  horizon N={planner_cfg.N_horizon} T={planner_cfg.T_horizon}s dt={dt:.3f}s  "
          f"mode={args.mode} variant={args.variant} param_range=±{args.param_range:.0%}")
    print(f"  train_steps={args.train_steps}  device={args.device}  dtype=float32  "
          f"with_val={args.with_val}")
    print(f"  output -> {output_path}")

    controller = build_frenet_controller(
        params, track, cfg=planner_cfg, export_directory=args.reuse_code_dir
    )
    cfg = make_trainer_config(
        seed=args.seed, train_steps=args.train_steps, variant=args.variant,
        with_val=args.with_val, ckpt_modus=ckpt_modus,
    )

    val_env = (
        CircleEnv(params, track, dt=dt, num_substeps=3, max_steps=max_steps,
                  render_mode="rgb_array")
        if args.with_val else None
    )
    trainer = SacFopTrainer(
        cfg=cfg,
        val_env=val_env,
        train_env=CircleEnv(params, track, dt=dt, num_substeps=3, max_steps=max_steps),
        controller=controller,
        output_path=output_path,
        device=args.device,
        dtype=dtype,
        extractor_cls="identity",
    )
    init_run(trainer, cfg, output_path)
    score = trainer.run()
    print(f"\nTraining done. reported score = {score:.2f}")

    # ---- deterministic rollout of the learned policy + figures ----
    trainer.eval()
    r = final_rollout(trainer, params, track, dt, max_steps)
    k = r["kpi"]
    lap = f"{k['lap']:.1f} s" if k["lap"] is not None else "not completed"
    print(f"  learned policy: v_max {k['v_max']:.1f} m/s | centerline RMS {k['rms']:.3f} m | "
          f"lap {lap} | steps {k['steps']} | solver fails {r['n_fail']}")

    h = r["hist"]
    fig, _ = plot_frenet_run(track, h[:, I_S], h[:, I_N], h[:, I_V],
                             h[:, I_DELTA], r["a_lat"], r["t"])
    fig.suptitle(f"exp08 SAC-FOP  {args.track}  mode={args.mode}  variant={args.variant}",
                 fontsize=13)
    rollout_png = Path(output_path) / f"exp08_{args.track}_{args.mode}_rollout.png"
    fig.savefig(rollout_png, dpi=120)
    print(f"  saved rollout plot -> {rollout_png}")

    scores = list(trainer.state.scores)
    if len(scores) > 1:
        import matplotlib.pyplot as plt

        steps = np.arange(len(scores)) * cfg.val_freq
        figc, ax = plt.subplots(figsize=(7, 4))
        ax.plot(steps, scores, "o-")
        ax.set_xlabel("training step")
        ax.set_ylabel("validation score" if args.with_val else "cumulative train score")
        ax.set_title(f"exp08 SAC-FOP learning curve ({args.track}, {args.variant})")
        ax.grid(True, alpha=0.3)
        figc.tight_layout()
        curve_png = Path(output_path) / "exp08_learning_curve.png"
        figc.savefig(curve_png, dpi=120)
        print(f"  saved learning curve -> {curve_png}")


if __name__ == "__main__":
    main()
