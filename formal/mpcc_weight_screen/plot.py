"""Summary figures of formal/mpcc_weight_screen (PNG, for reading the results; the thesis figures
are drawn by thesis-paper/figure/results/make_screen_figures.py from the same summary.json)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = dict(mu="#1f77b4", q_c="#d62728", q_l="#7f7f7f", k_D="#2ca02c", k_delta="#9467bd")
LABELS = dict(mu=r"$\mu$", q_c=r"$q_c$", q_l=r"$q_l$", k_D=r"$r_D$", k_delta=r"$r_\delta$")


def plot_slack(s: dict, path: Path) -> None:
    per = s["per_z"]
    zs = np.array([v["z"] for v in per.values()])
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].plot(zs, [v["pairs_20of20"] for v in per.values()], "o-")
    ax[0].set_ylabel("pairs inside on 20/20 starts (of 24)")
    ax[1].plot(zs, [v["max_a_lat_node"] for v in per.values()], "o-", label="control instants")
    ax[1].plot(zs, [v["max_a_lat_substep"] for v in per.values()], "s--", label="sub-steps")
    ax[1].axhline(4.0, color="k", lw=0.8)
    ax[1].set_ylabel("max |a_lat| on admissible laps [m/s²]")
    ax[1].legend(fontsize=8)
    ax[2].plot(zs, [v["lap_vs_zmax_ms"]["max_abs"] for v in per.values()], "o-", label="max |Δ|")
    ax[2].plot(zs, [abs(v["lap_vs_zmax_ms"]["median"]) if v["lap_vs_zmax_ms"]["median"] is not None else None
                    for v in per.values()], "s--", label="|median Δ|")
    ax[2].axhline(s["lap_tol_ms"], color="k", lw=0.8)
    ax[2].set_yscale("log")
    ax[2].set_ylabel("pair mean lap vs z = 1e4 [ms]")
    ax[2].legend(fontsize=8)
    ax[3].plot(zs, [v["sqp_iter_mean"] for v in per.values()], "o-", label="SQP iterations / step")
    ax3 = ax[3].twinx()
    ax3.plot(zs, [v["failed_solves_per_lap"] for v in per.values()], "s--", color="C3", label="failed solves / lap")
    ax[3].set_ylabel("SQP iterations per step")
    ax3.set_ylabel("failed solves per lap", color="C3")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("linear slack weight z")
        if s.get("z_star") is not None:
            a.axvline(s["z_star"], color="g", ls=":", lw=1)
        a.axvline(s["platform_z"], color="0.5", ls="--", lw=0.8)
    fig.suptitle(f"slack weight scan: z* = {s.get('z_star')} (green), platform z = {s['platform_z']:g} (grey)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cost(c: dict, path: Path) -> None:
    bases = list(c)
    fig, ax = plt.subplots(1, len(bases), figsize=(5.2 * len(bases), 4.2), sharey=False)
    for a, b in zip(np.atleast_1d(ax), bases):
        for name, d in c[b]["weights"].items():
            f = np.array([p["factor"] for p in d["curve"]])
            lap = np.array([p["lap"] if p["lap"] is not None else np.nan for p in d["curve"]])
            full = np.array([p["val_track"] == 20 for p in d["curve"]])
            a.plot(f, lap, "-", color=COLORS[name], label=f"{LABELS[name]} (span {d['lap_span_s'] or 0:.2f} s)")
            a.plot(f[full], lap[full], "o", ms=3.5, color=COLORS[name])
            a.plot(f[~full], lap[~full], "x", ms=6, color=COLORS[name])
        a.axhline(c[b]["base_lap"], color="k", lw=0.6)
        a.set_xscale("log")
        a.set_xlabel("factor on the base value")
        a.set_ylabel("mean validation lap [s] (x: < 20/20 inside)")
        a.set_title(f"base '{b}'")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_all(summary: dict, out: Path) -> None:
    if "slack" in summary:
        plot_slack(summary["slack"], out / "fig_slack_scan.png")
    if "cost" in summary:
        plot_cost(summary["cost"], out / "fig_cost_scan.png")
