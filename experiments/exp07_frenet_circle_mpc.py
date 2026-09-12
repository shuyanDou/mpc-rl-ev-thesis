"""exp07 — pure Frenet progress-MPC on a race track (real EV params).

Mirrors the leap-c race_car example (PR #295) with real-EV coefficients from
data_from_group/DefaultVehicle.m. Two things are configurable:

  --track {lms,circle}
      lms    : the race_car LMS circuit scaled up to passenger-EV size
               (straights + bends -> braking/accel/preview actually matter).
      circle : a single constant-radius circle (steady-state cornering; the
               minimal bring-up case).

  --mode {fast,centerline,both}
      The "go fast" and "stay near the centerline" objectives are SEPARATE
      cost presets (they conflict: fast wants the racing line, centerline
      sacrifices speed). Each mode is plotted to its OWN figure.

Run (acados env vars; `source activate.sh` at the repo root first):
    python experiments/exp07_frenet_circle_mpc.py                 # lms, both modes
    python experiments/exp07_frenet_circle_mpc.py --track circle  # circle, both
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import casadi as ca
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("ACADOS_SOURCE_DIR", str(_REPO / "external" / "acados"))

from ev_tv.controllers.frenet_mpc import FrenetMPCController
from ev_tv.envs.circle_env import CircleEnv
from ev_tv.metrics.kpi import evaluate_run, print_report
from ev_tv.reference.circle_track import CircleTrack
from ev_tv.reference.spline_track import load_lms_track
from ev_tv.vehicle.frenet_kinematic import (
    I_DELTA, I_N, I_S, I_V, N_STATE, define_a_long_a_lat_exprs,
)
from ev_tv.vehicle.params import FrenetKinematicParams
from ev_tv.utils.plotting import plot_frenet_run


#def _a_lat_fn(params: FrenetKinematicParams) -> ca.Function:
#    x = ca.SX.sym("x", N_STATE)
#    _, a_lat = define_a_long_a_lat_exprs(x, params)
#    return ca.Function("a_lat", [x], [a_lat])

def _accel_fns(params):
    x = ca.SX.sym("x", N_STATE)
    a_long, a_lat = define_a_long_a_lat_exprs(x, params)
    return (ca.Function("a_long", [x], [a_long]),
            ca.Function("a_lat", [x], [a_lat]))



def run_mode(params, track, mode, *, N, T, lookahead, sim_time, name):
    """Run one closed-loop episode for a cost mode; return histories + KPIs."""
    ctrl = FrenetMPCController(params, track, N_horizon=N, T_horizon=T,
                             sref_lookahead=lookahead, mode=mode, name=name)
    env = CircleEnv(params, track, dt=ctrl.dt, num_substeps=3,
                    max_steps=int(sim_time / ctrl.dt))
    obs, _ = env.reset()
    ctrl.reset()
    history, results = [obs.copy()], []
    while True:
        res = ctrl.act(obs)
        obs, _r, terminated, truncated, _info = env.step(res.action)
        history.append(obs.copy())
        results.append(res)
        if terminated or truncated:
            break
    hist = np.asarray(history)

    f_along, f_alat = _accel_fns(params)
    a_long = np.asarray(f_along(hist.T)).flatten()
    a_lat = np.asarray(f_alat(hist.T)).flatten()
    return {
        "hist": hist,
        "t": np.arange(hist.shape[0]) * ctrl.dt,
        "a_long": a_long,
        "a_lat": a_lat,
        "kpi": evaluate_run(hist, results, ctrl.dt, track, params,
                            a_lat, a_long, warmup_s=3.0),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=["lms", "circle"], default="lms")
    p.add_argument("--mode", choices=["fast", "centerline", "both"], default="both")
    p.add_argument("--scale", type=float, default=120.0, help="LMS geometric scale")
    p.add_argument("--radius", type=float, default=150.0, help="circle radius [m]")
    p.add_argument("--n-max", type=float, default=1.75, help="lane half-width [m]")
    p.add_argument("--sim-time", type=float, default=None, help="max sim time [s]")
    args = p.parse_args()

    params = FrenetKinematicParams.from_default_vehicle()
    if args.track == "lms":
        track = load_lms_track(scale=args.scale, n_max=args.n_max)
        N, T, look = 80, 3.2, 90.0
        sim_time = args.sim_time or 150.0
    else:
        track = CircleTrack(radius=args.radius, n_max=args.n_max)
        N, T, look = 80, 3.2, 90.0
        sim_time = args.sim_time or 150.0

    modes = ["fast", "centerline"] if args.mode == "both" else [args.mode]
    print(f"track={args.track}  lap={track.pathlength:.0f} m  n_max=±{track.n_max} m  "
          f"horizon N={N} T={T}s  modes={modes}")

    for mode in modes:
        r = run_mode(params, track, mode, N=N, T=T, lookahead=look,
                     sim_time=sim_time, name=f"frenet_{args.track}_{mode}")
        k = r["kpi"]
        perf, con, rt = k["performance"], k["constraints"], k["realtime"]
        lap = f"{perf['lap_time_s']:.1f} s" if perf["lap_time_s"] is not None else "not completed"
        print(f"  [{mode:10s}] v_max {perf['v_max']:5.1f} m/s | RMS {perf['centerline_rms']:.3f} m | "
              f"lap {lap} (valid={perf['valid_lap']}) | max a_lat {con['a_lat_max_abs']:.2f} m/s^2 | "
              f"solve mean {rt['mean_ms']:.2f} ms, max {rt['max_frac_dt']*100:.0f}% of dt | "
              f"fail {rt['n_failed']}/{len(r['hist'])-1}")
        print_report(k, label=f"{args.track} {mode}")

        # One figure per mode (kept separate, not overlaid).
        h = r["hist"]
        fig, _ = plot_frenet_run(track, h[:, I_S], h[:, I_N], h[:, I_V],
                                 h[:, I_DELTA], r["a_lat"], r["t"])
        fig.suptitle(f"exp07  {args.track}  —  mode: {mode}", fontsize=13)
        out = str(Path(__file__).with_name(f"exp07_{args.track}_{mode}_result.png"))
        fig.savefig(out, dpi=120)
        print(f"             saved plot -> {out}")


if __name__ == "__main__":
    main()