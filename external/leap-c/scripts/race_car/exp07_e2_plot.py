"""exp07_e2_plot.py -- does the MPC cost weight need 50 Hz?

Three stacked panels against the zero-order-hold length (log axis): score, lap time, and
peak track-limit usage. Separate panels rather than twin axes -- score and metres share no
scale, and overlaying them would invent a relationship between the two curves.

The dashed rule marks the 0.4 s prediction (shortest track segment / lap speed). The right-
hand point is a hold of the whole lap, which degenerates to a CONSTANT frozen at whatever
the schedule returns in the starting state -- worth reading as the "no bandwidth at all"
limit rather than as another hold length.

Crashes are not dropped and not plotted on the value axis: they are marked in the series
colour on a floor rule, because a crash has no score that belongs on a scale with +150.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_e1_common import flag_reverse_laps  # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"
N_LIMIT = 0.17
PREDICTED_S = 0.4
DEFAULT_ROOT = Path("output/exp07_curvature_actor")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    with open(args.root / f"exp07_e2_khold_stage{args.stage}.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["clean"] = str(r["clean"]).strip().lower() in ("true", "1")
        for k in ("lap_time", "score", "max_abs_n", "hold_s", "K", "frac_reverse"):
            r[k] = float(r[k])
    flag_reverse_laps(rows)
    valid = lambda r: r["clean"] and not r["is_reverse"]  # noqa: E731

    probes = list(dict.fromkeys(r["probe"] for r in rows))
    colors = {probes[0]: BLUE, probes[1]: ORANGE} if len(probes) > 1 else {probes[0]: BLUE}

    panels = [
        ("score", "score", None),
        ("lap_time", "lap time [s]", None),
        ("max_abs_n", "peak |n| [m]", N_LIMIT),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 9.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1, 1]},
                             constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)

    for ax, (key, ylabel, limit) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        vals = [r[key] for r in rows if valid(r)]
        lo, hi = min(vals), max(vals)
        pad = 0.12 * (hi - lo or 1.0)
        floor = lo - 2.1 * pad
        for si, probe in enumerate(probes):
            blk = sorted((r for r in rows if r["probe"] == probe), key=lambda r: r["hold_s"])
            good = [r for r in blk if valid(r)]
            bad = [r for r in blk if not valid(r)]
            # Break the line wherever the policy crashed: a continuous segment across a
            # crashed hold length would draw performance through a point measured to fail.
            xs = [r["hold_s"] for r in blk]
            ys = [r[key] if valid(r) else np.nan for r in blk]
            ax.plot(xs, ys, marker="o", markersize=7, linewidth=2, color=colors[probe],
                    zorder=3, label=probe)
            ax.scatter([r["hold_s"] for r in bad], [floor + 0.55 * pad * si] * len(bad),
                       s=52, marker="x", color=colors[probe], linewidths=2.0, zorder=3)
        ax.axvline(PREDICTED_S, color=MUTED, linewidth=1.2, linestyle=(0, (5, 4)), zorder=1)
        if limit is not None:
            ax.axhline(limit, color=MUTED, linewidth=1.2, linestyle=(0, (2, 3)), zorder=1)
            ax.text(0.021, limit, " track limit", fontsize=7.5, color=MUTED, va="bottom")
        ax.axhline(floor + 1.3 * pad, color=GRID, linewidth=1.0, zorder=1)
        ax.text(0.021, floor + 1.5 * pad, "crashed", fontsize=7.5, color=MUTED, va="bottom")
        ax.set_ylim(floor - 0.4 * pad, hi + pad)
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK_2)
        ax.set_xscale("log")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    axes[0].text(PREDICTED_S, axes[0].get_ylim()[1], " predicted knee 0.4 s",
                 fontsize=8, color=MUTED, va="top", ha="left")
    fig.suptitle("The cost weight does not need the 50 Hz loop",
                 fontsize=12.5, color=INK, x=0.012, ha="left", y=1.055)
    fig.text(0.012, 1.018,
             "zero-order hold on Q[0]: every hold from 0.02 s to 2 s scores within a few "
             "steps of the 50 Hz reference",
             fontsize=8.8, color=INK_2, ha="left")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none", marker="x", color=MUTED,
                          markersize=8, markeredgewidth=2, label="crashed (line breaks)"))
    labels.append("crashed (line breaks)")
    fig.legend(handles=handles, labels=labels, loc="lower center", ncol=3, frameon=False,
               fontsize=8.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.035))
    axes[-1].set_xlabel("zero-order hold length [s]   (right-most point = held for the "
                        "whole lap)", fontsize=9.5, color=INK_2)
    ticks = sorted({r["hold_s"] for r in rows})
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{t:g}" for t in ticks])
    axes[-1].xaxis.set_minor_formatter(plt.NullFormatter())

    out = args.root / f"exp07_e2_khold_stage{args.stage}.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
