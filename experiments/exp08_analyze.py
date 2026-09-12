"""Analyze a finished exp08 SAC-FOP run: rollout figure + training diagnostics.

Loads the best policy checkpoint from an exp08 output dir, runs a deterministic
closed-loop lap, and renders:
  1. exp08_rollout.png            - 4-panel Frenet run of the learned policy
  2. exp08_learned_vs_default.png - learned vs default cost weights + path overlay
  3. exp08_training_diagnostics.png - val score / losses / alpha / entropy / du0dp

Run:  source activate.sh && python experiments/exp08_analyze.py
"""
from __future__ import annotations

import os
from pathlib import Path

import casadi as ca
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("ACADOS_SOURCE_DIR", str(_REPO / "external" / "acados"))
_lib = str(_REPO / "external" / "acados" / "lib")
if _lib not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = _lib + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from leap_c.torch.rl.sac_fop import SacFopTrainer, SacFopTrainerConfig  # noqa: E402

from ev_tv.controllers.sac_fop_planner import (  # noqa: E402
    FrenetSacFopPlannerConfig,
    build_frenet_controller,
)
from ev_tv.envs.circle_env import CircleEnv  # noqa: E402
from ev_tv.metrics.kpi import centerline_rms, lap_time, max_speed  # noqa: E402
from ev_tv.reference.spline_track import load_lms_track  # noqa: E402
from ev_tv.utils.plotting import plot_frenet_run  # noqa: E402
from ev_tv.vehicle.frenet_kinematic import (  # noqa: E402
    I_DELTA, I_N, I_S, I_V, N_STATE, define_a_long_a_lat_exprs,
)
from ev_tv.vehicle.params import FrenetKinematicParams  # noqa: E402

OUT = _REPO / "output" / "exp08_lms_fast_50k_seed0"
PARAM_LABELS = ["Q_s", "Q_n", "Q_α", "Q_v", "Q_D", "Q_δ",
                "R_dD", "R_dδ", "Qe_s", "Qe_n", "Qe_α", "Qe_v", "Qe_D", "Qe_δ"]


def a_lat_fn(params):
    x = ca.SX.sym("x", N_STATE)
    _, a_lat = define_a_long_a_lat_exprs(x, params)
    return ca.Function("a_lat", [x], [a_lat])


def rollout(trainer, env, *, deterministic, fixed_param=None, max_steps=4000):
    """Closed-loop rollout. If fixed_param given, ignore the policy mean and use it."""
    obs, _ = env.reset()
    state = None
    hist = [obs.copy()]
    params_hist, n_fail = [], 0
    for _ in range(max_steps):
        obs_b = trainer.buffer.collate([obs])
        with torch.no_grad():
            out = trainer.pi(obs_b, state, deterministic=deterministic)
        if fixed_param is not None:
            # Re-solve the MPC with a fixed parameter vector (the default weights).
            pv = torch.as_tensor(fixed_param, dtype=obs_b.dtype).unsqueeze(0)
            ctx, action_t = trainer.pi.controller(obs_b, pv, ctx=state)
            action = action_t.cpu().numpy()[0]
            param = fixed_param
            state = ctx
            status = getattr(ctx, "status", None)
        else:
            action = out.action.cpu().numpy()[0]
            param = out.param.cpu().numpy()[0]
            state = out.ctx
            status = getattr(out.ctx, "status", None)
        params_hist.append(param)
        if status is not None and np.any(np.asarray(status) != 0):
            n_fail += 1
        obs, _r, term, trunc, _info = env.step(action)
        hist.append(obs.copy())
        if term or trunc:
            break
    return np.asarray(hist), np.asarray(params_hist), n_fail


def kpis(hist, dt, track):
    return {
        "v_max": max_speed(hist[:, I_V]),
        "rms": centerline_rms(hist[:, I_N]),
        "lap": lap_time(hist[:, I_S], dt, track.pathlength),
        "steps": hist.shape[0] - 1,
    }


def main():
    params = FrenetKinematicParams.from_default_vehicle()
    track = load_lms_track(scale=120.0, n_max=1.75)
    pcfg = FrenetSacFopPlannerConfig(
        N_horizon=50, T_horizon=2.0, sref_lookahead=40.0, mode="fast",
        param_range=0.1, dtype=torch.float32,
    )
    dt = pcfg.T_horizon / pcfg.N_horizon
    max_steps = int(150.0 / dt)

    controller = build_frenet_controller(params, track, cfg=pcfg)
    cfg = SacFopTrainerConfig()
    cfg.actor.extractor_name = "identity"
    trainer = SacFopTrainer(
        cfg=cfg, val_env=None,
        train_env=CircleEnv(params, track, dt=dt, num_substeps=3, max_steps=max_steps),
        controller=controller, output_path=str(OUT / "_analyze_tmp"),
        device="cpu", dtype=torch.float32, extractor_cls="identity",
    )
    trainer.pi.load_state_dict(torch.load(OUT / "ckpts" / "best_pi.ckpt", weights_only=False))
    trainer.eval()

    default_param = np.asarray(
        controller.default_param(np.zeros(N_STATE)), dtype=np.float32
    ).flatten()

    env = CircleEnv(params, track, dt=dt, num_substeps=3, max_steps=max_steps)
    h_learned, p_learned, fail_learned = rollout(trainer, env, deterministic=True)
    env2 = CircleEnv(params, track, dt=dt, num_substeps=3, max_steps=max_steps)
    h_base, _, fail_base = rollout(trainer, env2, deterministic=True, fixed_param=default_param)

    alat = a_lat_fn(params)
    t_learned = np.arange(h_learned.shape[0]) * dt
    k_learned = kpis(h_learned, dt, track)
    k_base = kpis(h_base, dt, track)

    print("\n==== exp08 closed-loop KPIs (LMS, fast preset) ====")
    for name, k, nf in [("learned (RL)", k_learned, fail_learned),
                        ("default MPC ", k_base, fail_base)]:
        lap = f"{k['lap']:.1f}s" if k["lap"] else "DNF"
        print(f"  {name}: v_max {k['v_max']:5.2f} m/s | RMS {k['rms']:.3f} m | "
              f"lap {lap:>7} | steps {k['steps']:4d} | solver fails {nf}")

    # ---- Figure 1: learned-policy rollout (4-panel) ----
    fig1, _ = plot_frenet_run(track, h_learned[:, I_S], h_learned[:, I_N],
                              h_learned[:, I_V], h_learned[:, I_DELTA],
                              np.asarray(alat(h_learned.T)).flatten(), t_learned)
    fig1.suptitle("exp08 SAC-FOP — learned policy, LMS lap (fast preset)", fontsize=13)
    fig1.savefig(OUT / "exp08_rollout.png", dpi=120)
    print(f"saved {OUT / 'exp08_rollout.png'}")

    # ---- Figure 2: learned vs default cost weights + path overlay ----
    fig2, axs = plt.subplots(1, 2, figsize=(14, 5))
    mean_learned = p_learned.mean(axis=0)
    rel = 100.0 * (mean_learned - default_param) / np.where(default_param != 0, default_param, 1)
    xpos = np.arange(len(PARAM_LABELS))
    axs[0].bar(xpos, rel, color=["#1f77b4"] * 8 + ["#ff7f0e"] * 6)
    axs[0].axhline(10, color="r", ls="--", lw=0.8, label="±10% box edge")
    axs[0].axhline(-10, color="r", ls="--", lw=0.8)
    axs[0].set_xticks(xpos); axs[0].set_xticklabels(PARAM_LABELS, rotation=45, ha="right")
    axs[0].set_ylabel("learned − default  [% of default]")
    axs[0].set_title("Mean learned cost weights vs default (per lap)")
    axs[0].legend(); axs[0].grid(True, axis="y", alpha=0.3)

    cx, cy = track.centerline_xy()
    (ix, iy), (ox, oy) = track.boundary_xy()
    axs[1].plot(cx, cy, "k--", lw=0.8, label="centerline")
    axs[1].plot(ix, iy, color="0.6", lw=0.6); axs[1].plot(ox, oy, color="0.6", lw=0.6)
    bx, by, _ = track.frenet_to_cartesian(h_base[:, I_S], h_base[:, I_N])
    lx, ly, _ = track.frenet_to_cartesian(h_learned[:, I_S], h_learned[:, I_N])
    axs[1].plot(bx, by, "g-", lw=1.2, label="default MPC")
    axs[1].plot(lx, ly, "b-", lw=1.2, label="learned RL")
    axs[1].set_aspect("equal"); axs[1].set_xlabel("X [m]"); axs[1].set_ylabel("Y [m]")
    axs[1].set_title("Driven path: learned vs default"); axs[1].legend(); axs[1].grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT / "exp08_learned_vs_default.png", dpi=120)
    print(f"saved {OUT / 'exp08_learned_vs_default.png'}")

    # ---- Figure 3: training diagnostics from CSV logs ----
    val = np.genfromtxt(OUT / "val_log.csv", delimiter=",", names=True)
    loss = np.genfromtxt(OUT / "loss_log.csv", delimiter=",", names=True)
    fig3, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax[0, 0].plot(val["timestamp"], val["score"], "o-")
    ax[0, 0].set_title("Validation score (cumulative ds = lap length)")
    ax[0, 0].set_xlabel("step"); ax[0, 0].set_ylabel("score [m]"); ax[0, 0].grid(True, alpha=0.3)

    ax[0, 1].plot(val["timestamp"], val["length"], "o-", color="purple")
    ax[0, 1].set_title("Validation episode length (lap time = length·dt)")
    ax[0, 1].set_xlabel("step"); ax[0, 1].set_ylabel("steps"); ax[0, 1].grid(True, alpha=0.3)

    ax[0, 2].semilogy(loss["timestamp"], np.abs(loss["q_loss"]), label="|q_loss|")
    ax[0, 2].semilogy(loss["timestamp"], np.abs(loss["pi_loss"]), label="|pi_loss|")
    ax[0, 2].set_title("Critic / actor loss (log scale) — DIVERGING")
    ax[0, 2].set_xlabel("step"); ax[0, 2].legend(); ax[0, 2].grid(True, alpha=0.3)

    ax[1, 0].semilogy(loss["timestamp"], loss["alpha"], color="red")
    ax[1, 0].set_title("Entropy temperature α — RUNAWAY")
    ax[1, 0].set_xlabel("step"); ax[1, 0].set_ylabel("α"); ax[1, 0].grid(True, alpha=0.3)

    ax[1, 1].plot(loss["timestamp"], loss["entropy"], color="teal")
    ax[1, 1].set_title("Policy entropy (−E[log p])")
    ax[1, 1].set_xlabel("step"); ax[1, 1].set_ylabel("entropy"); ax[1, 1].grid(True, alpha=0.3)

    ax[1, 2].plot(loss["timestamp"], 100 * loss["zero_dudp_perc"], label="zero du0/dp [%]")
    ax[1, 2].plot(loss["timestamp"], 100 * loss["masked_samples_perc"],
                  label="masked (solver fail) [%]")
    ax[1, 2].set_title("Gradient health"); ax[1, 2].set_xlabel("step")
    ax[1, 2].set_ylabel("%"); ax[1, 2].set_ylim(-5, 105)
    ax[1, 2].legend(); ax[1, 2].grid(True, alpha=0.3)
    fig3.suptitle("exp08 SAC-FOP training diagnostics (LMS, 50k steps)", fontsize=14)
    fig3.tight_layout()
    fig3.savefig(OUT / "exp08_training_diagnostics.png", dpi=120)
    print(f"saved {OUT / 'exp08_training_diagnostics.png'}")


if __name__ == "__main__":
    main()
