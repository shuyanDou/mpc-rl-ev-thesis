"""Key performance indicators for the Frenet pure-MPC evaluation.

  - solver_time_stats : real-time feasibility audit
  - lap_time          : time to complete one lap
  - max_speed         : peak longitudinal speed
  - centerline_rms    : RMS lateral offset from the centerline
"""

from __future__ import annotations

import numpy as np

from ev_tv.controllers.base import ControlResult
from ev_tv.vehicle.frenet_kinematic import I_S, I_N, I_V


def solver_time_stats(results: list[ControlResult]) -> dict:
    """Summarise acados solver timing over a closed-loop run.

    Parameters
    ----------
    results : list[ControlResult]
        One ControlResult per timestep from a closed-loop experiment.

    Returns
    -------
    dict with keys:
        "mean_ms"   : float  – mean solve time [ms]
        "max_ms"    : float  – worst-case solve time [ms]
        "p99_ms"    : float  – 99th-percentile solve time [ms]
        "n_failed"  : int    – number of timesteps with solver_status != 0
    """
    if not results:
        return {"mean_ms": 0.0, "max_ms": 0.0, "p99_ms": 0.0, "n_failed": 0}
    times = np.array([r.solve_time_ms for r in results], dtype=float)
    n_failed = int(sum(1 for r in results if r.solver_status != 0))
    return {
        "mean_ms": float(times.mean()),
        "max_ms": float(times.max()),
        "p99_ms": float(np.percentile(times, 99)),
        "n_failed": n_failed,
    }


def lap_time(s: np.ndarray, dt: float, pathlength: float) -> float | None:
    """Time to complete one lap, or None if the lap is never finished.

    Parameters
    ----------
    s : np.ndarray, shape (T+1,)
        Arc-length history (column 0 of the Frenet state).
    dt : float
        Simulation timestep [s].
    pathlength : float
        Centerline length of one lap [m].
    """
    s = np.asarray(s, dtype=float).flatten()
    idx = np.argmax(s >= pathlength)
    if s[idx] < pathlength:  # argmax returned 0 because the condition is never true
        return None
    return float(idx * dt)


def max_speed(v: np.ndarray) -> float:
    """Peak longitudinal speed over the run [m/s]."""
    return float(np.max(np.asarray(v, dtype=float)))


def centerline_rms(n: np.ndarray) -> float:
    """Root-mean-square lateral offset from the centerline [m]."""
    n = np.asarray(n, dtype=float).flatten()
    return float(np.sqrt(np.mean(n**2)))


# ---------------------------------------------------------------------------
# Real-time feasibility (MPC 相对 RL 的"代价"，部署必须 solve_time < dt)
# ---------------------------------------------------------------------------

def realtime_report(results: list[ControlResult], dt: float) -> dict:
    """solver_time_stats 加上"占 dt 的比例"与实时可行判定。"""
    base = solver_time_stats(results)
    budget_ms = dt * 1e3
    base["mean_frac_dt"] = base["mean_ms"] / budget_ms if budget_ms > 0 else 0.0
    base["max_frac_dt"] = base["max_ms"] / budget_ms if budget_ms > 0 else 0.0
    base["realtime_ok"] = bool(base["max_ms"] < budget_ms)
    return base


# ---------------------------------------------------------------------------
# Constraint satisfaction (软约束 -> 可能越界, 必须量化)
# ---------------------------------------------------------------------------

def constraint_report(
    n: np.ndarray,
    a_lat: np.ndarray,
    a_long: np.ndarray,
    *,
    n_max: float,
    a_lat_max: float,
    a_long_max: float,
    off_track_margin: float = 0.5,
) -> dict:
    """所有软路径约束 [n, a_lat, a_long] 的越界峰值/时长/出界判定。"""
    def _stat(x, lim):
        x = np.abs(np.asarray(x, float).flatten())
        return float(x.max()), float(max(x.max() - lim, 0.0)), float(np.mean(x > lim))

    n_abs, n_over, n_frac = _stat(n, n_max)
    al_abs, al_over, al_frac = _stat(a_lat, a_lat_max)
    ax_abs, ax_over, ax_frac = _stat(a_long, a_long_max)
    return {
        "n_max_abs": n_abs, "n_viol_max": n_over, "n_viol_frac": n_frac,
        "off_track": bool(n_abs > n_max + off_track_margin),
        "a_lat_max_abs": al_abs, "a_lat_viol_max": al_over, "a_lat_viol_frac": al_frac,
        "a_long_max_abs": ax_abs, "a_long_viol_max": ax_over, "a_long_viol_frac": ax_frac,
    }


# ---------------------------------------------------------------------------
# Control effort / comfort (平顺度)
# ---------------------------------------------------------------------------

def jerk_rms(a: np.ndarray, dt: float) -> float:
    """加速度信号的 RMS jerk = RMS(da/dt) [m/s^3]。"""
    a = np.asarray(a, float).flatten()
    if a.size < 2 or dt <= 0:
        return 0.0
    return float(np.sqrt(np.mean((np.diff(a) / dt) ** 2)))


def control_smoothness(results: list[ControlResult], dt: float) -> dict:
    """从施加的 u=[derD, derDelta] 算控制量 RMS 与转向反转频率。"""
    if not results:
        return {"derD_rms": 0.0, "derDelta_rms": 0.0, "steer_reversals_per_s": 0.0}
    u = np.asarray([r.action for r in results], float)  # (T, 2)
    derD, derDelta = u[:, 0], u[:, 1]
    reversals = int(np.sum(np.diff(np.sign(derDelta)) != 0))
    duration = len(results) * dt
    return {
        "derD_rms": float(np.sqrt(np.mean(derD**2))),
        "derDelta_rms": float(np.sqrt(np.mean(derDelta**2))),
        "steer_reversals_per_s": reversals / duration if duration > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 一张完整的 KPI 表 (min-lap-time baseline)
# ---------------------------------------------------------------------------

def evaluate_run(
    hist: np.ndarray,
    results: list[ControlResult],
    dt: float,
    track,
    params,
    a_lat: np.ndarray,
    a_long: np.ndarray,
    *,
    warmup_s: float = 0.0,
) -> dict:
    """完整 KPI 表: performance / constraints / smoothness / realtime.

    warmup_s : 跳过起步前 warmup_s 秒再算 RMS/约束/平顺度 (排除 v≈0 的 delta
    抖动 transient)；lap_time 用全程 s 不受影响。
    """
    k = int(round(warmup_s / dt))
    s_full = hist[:, I_S]
    n, v = hist[k:, I_N], hist[k:, I_V]
    al, ax = np.asarray(a_lat)[k:], np.asarray(a_long)[k:]
    res_w = results[k:]

    lap = lap_time(s_full, dt, track.pathlength)
    con = constraint_report(
        n, al, ax,
        n_max=track.n_max, a_lat_max=params.a_lat_max, a_long_max=params.a_long_max,
    )
    return {
        "performance": {
            "lap_time_s": lap,
            "valid_lap": bool(lap is not None and not con["off_track"]),  # 主指标的门槛
            "v_max": max_speed(v),
            "v_mean": float(np.mean(v)),
            "centerline_rms": centerline_rms(n),
        },
        "constraints": con,
        "smoothness": {
            **control_smoothness(res_w, dt),
            "a_lat_jerk_rms": jerk_rms(al, dt),
            "a_long_jerk_rms": jerk_rms(ax, dt),
        },
        "realtime": realtime_report(results, dt),  # 用全程 results
    }


def print_report(summary: dict, label: str = "") -> None:
    """把 evaluate_run 的嵌套 dict 打印成对齐的表。"""
    print(f"===== KPI {label} =====")
    for section, kv in summary.items():
        print(f"[{section}]")
        for key, val in kv.items():
            if isinstance(val, float):
                print(f"    {key:22s} {val:10.4f}")
            else:
                print(f"    {key:22s} {val}")
