"""Figure of the lag-weight sweep: one row per mu; lap time, largest |n| and planned lag against q_l."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = "#2a78d6"          # admissible laps
CRITICAL = "#d03b3b"        # laps failing the track rule (also a distinct marker)
RULE = "track_012"


def plot_sweep(recs: list[dict], path: Path) -> None:
    mus = sorted({r["mu"] for r in recs})
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(len(mus), 3, figsize=(14, 2.3 * len(mus) + 0.8), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    for row, mu in enumerate(mus):
        laps = sorted((r for r in recs if r["mu"] == mu), key=lambda r: r["q_l"])
        ok = [r for r in laps if r[RULE]]
        bad = [r for r in laps if not r[RULE]]
        ax_t, ax_n, ax_l = axes[row]
        for ax in (ax_t, ax_n, ax_l):
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.axvline(1.0, color=MUTED, linewidth=1.0, linestyle="--")
        # lap time: admissible laps as a line with markers; failing laps that completed as x
        ax_t.plot([r["q_l"] for r in ok], [r["lap_time_interp_s"] for r in ok], color=SERIES,
                  linewidth=1.2, marker="o", markersize=3, label=f"inside 0.12 m ({len(ok)})")
        done_bad = [r for r in bad if r["lap_time_interp_s"] is not None]
        if done_bad:
            ax_t.plot([r["q_l"] for r in done_bad], [r["lap_time_interp_s"] for r in done_bad],
                      linestyle="none", marker="x", markersize=6, color=CRITICAL,
                      label=f"left 0.12 m ({len(bad)})")
        ax_t.set_ylabel("lap time [s]")
        ax_t.set_title(f"mu = {mu:g}   (admissible {len(ok)}/{len(laps)})", loc="left",
                       fontsize=9, color=INK)
        ax_t.legend(loc="best", frameon=False, fontsize=8)
        # largest |n| over all plant sub-steps of the lap
        ax_n.plot([r["q_l"] for r in laps], [r["max_abs_n"] for r in laps], color=SERIES,
                  linewidth=1.2, marker="o", markersize=3, label="max |n| (sub-steps)")
        if bad:
            ax_n.plot([r["q_l"] for r in bad], [r["max_abs_n"] for r in bad], linestyle="none",
                      marker="x", markersize=6, color=CRITICAL, label="left 0.12 m")
        for y, txt in ((0.10, "MPC bound 0.10"), (0.12, "track 0.12")):
            ax_n.axhline(y, color=INK2, linewidth=0.8, linestyle=":")
            ax_n.text(10.0, y, txt, ha="right", va="bottom", fontsize=7, color=INK2)
        ax_n.set_ylabel("max |n| [m]")
        if row == 0:
            ax_n.legend(loc="lower left", frameon=False, fontsize=8)
        # how far the plan lets theta run ahead of s (largest |s - theta| over the horizon,
        # averaged over the lap's control steps)
        ax_l.plot([r["q_l"] for r in laps], [r["mean_plan_max_lag"] for r in laps], color=SERIES,
                  linewidth=1.2, marker="o", markersize=3)
        ax_l.set_ylabel("planned max |s - theta| [m]\n(lap mean)")
    for ax in axes[-1]:
        ax.set_xlabel("q_l (stage weight of (s-theta)^2; terminal 2 q_l)\ndashed: platform q_l = 1")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
