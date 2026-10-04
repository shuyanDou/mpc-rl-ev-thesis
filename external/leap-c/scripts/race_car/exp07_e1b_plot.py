"""exp07_e1b_plot.py -- the figure that decides how E1 should be read.

One panel, two rows of evidence:

  top    -- lap time vs CONSTANT Q[0] on a fine grid. Every value that crashes is drawn on
            the floor as a marker rather than dropped, so the alternating pattern is visible
            as a pattern. This is the "sieve, not a ceiling" claim, plotted.
  bottom -- the +-1% / +-2% perturbation of the best schedule and of the best constant, on a
            shared score axis, so the two are judged by the same standard.

Design notes:
  - Feasible laps are points, not a line: joining them would draw a continuous curve through
    Q[0] values that were measured to CRASH, which is the exact misreading the figure exists
    to prevent.
  - Two series (schedule / constant) -> legend present AND both direct-labelled; colors are
    categorical slots 1 and 2, which validate at CVD dE 23.6 protan on this surface.
  - Crash and reverse markers are distinct shapes, so the failure modes stay separable in
    grayscale.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_e1_common import flag_reverse_laps  # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#d03b3b"
DEFAULT_ROOT = Path("output/exp07_curvature_actor")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    path = args.root / f"exp07_e1_robustness_stage{args.stage}.csv"
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["clean"] = str(r["clean"]).strip().lower() in ("true", "1")
        for k in ("q_straight", "lap_time", "score", "n_margin", "frac_reverse"):
            r[k] = float(r[k])
    flag_reverse_laps(rows)
    valid = lambda r: r["clean"] and not r["is_reverse"]  # noqa: E731

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 7.4),
                                   gridspec_kw={"height_ratios": [1.15, 1]},
                                   constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)

    # ---------------------------------------------------------------- top: the sieve
    fine = sorted((r for r in rows if r["block"] == "fine_const"),
                  key=lambda r: r["q_straight"])
    ok = [r for r in fine if valid(r)]
    bad = [r for r in fine if not valid(r) and not r["is_reverse"]]
    rev = [r for r in fine if r["is_reverse"]]
    ax1.set_facecolor(SURFACE)
    floor = 6.20
    ax1.scatter([r["q_straight"] for r in ok], [r["lap_time"] for r in ok],
                s=64, color=BLUE, zorder=3, label="completes a valid lap")
    ax1.scatter([r["q_straight"] for r in bad], [floor] * len(bad),
                s=58, marker="x", color=RED, linewidths=1.8, zorder=3,
                label="leaves the track")
    ax1.scatter([r["q_straight"] for r in rev], [floor] * len(rev),
                s=58, marker="s", facecolor="none", edgecolor=MUTED, linewidths=1.5,
                zorder=3, label="drives the lap backwards")
    ax1.axhline(floor, color=GRID, linewidth=1.0, zorder=1)
    ax1.text(fine[0]["q_straight"], floor + 0.006, "did not produce a lap",
             fontsize=7.5, color=MUTED, va="bottom")
    ax1.set_ylim(floor - 0.02, max(r["lap_time"] for r in ok) + 0.05)
    ax1.set_xlabel("constant $Q[0]$", fontsize=9.5, color=INK_2)
    ax1.set_ylabel("lap time [s]", fontsize=9.5, color=INK_2)
    flips = sum(1 for a, b in zip(fine, fine[1:]) if valid(a) != valid(b))
    ax1.set_title(f"A constant $Q[0]$ near the limit is a sieve, not a ceiling — "
                  f"{len(ok)}/{len(fine)} values survive, {flips} transitions",
                  fontsize=11.5, color=INK, loc="left", pad=8)
    leg = ax1.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK_2,
                     ncol=3, bbox_to_anchor=(0.0, 1.0))
    leg.set_zorder(5)

    # ------------------------------------------- bottom: perturbation, same standard
    ax2.set_facecolor(SURFACE)
    deltas = [-0.02, -0.01, 0.0, 0.01, 0.02]
    # The schedule is shown on its q_straight axis: E1b measured that as its BINDING knob
    # (q_corner survives all four perturbations). Showing the schedule's worst axis against
    # the constant's only axis is the comparison that cannot flatter the schedule.
    series = [
        ("best schedule (0.25 / 0.16), $q_\\mathrm{straight}$ axis",
         "sched_perturb", "straight", BLUE),
        ("best constant (0.1858)", "const_perturb", None, ORANGE),
    ]
    floor2 = -40.0
    for si, (label, block, knob, color) in enumerate(series):
        blk = [r for r in rows if r["block"] == block
               and (knob is None or knob in r["policy"])]
        xs, ys, bad_x = [], [], []
        for d in deltas:
            tag = f"{d:+.0%}"
            m = [r for r in blk if tag in r["policy"]]
            if not m:
                continue
            r = m[0]
            if valid(r):
                xs.append(d * 100)
                ys.append(r["score"])
            else:
                bad_x.append(d * 100)
        ax2.plot(xs, ys, marker="o", markersize=8, linewidth=2, color=color, zorder=3,
                 label=label)
        # crash markers wear the SERIES colour and sit on their own row: at +1% and +2%
        # both policies crash, and a shared marker row would hide one behind the other.
        ax2.scatter(bad_x, [floor2 - 14 * si] * len(bad_x), s=58, marker="x", color=color,
                    linewidths=2.0, zorder=3)
    ax2.axhline(floor2 + 7, color=GRID, linewidth=1.0, zorder=1)
    ax2.text(-2.5, floor2 + 10, "crashed", fontsize=7.5, color=MUTED, va="bottom")
    ax2.set_xticks([d * 100 for d in deltas])
    ax2.set_xticklabels([f"{d:+.0%}" for d in deltas])
    ax2.set_xlim(-2.6, 2.6)
    ax2.set_ylim(floor2 - 26, 178)
    ax2.set_xlabel("perturbation of the policy's own parameter", fontsize=9.5, color=INK_2)
    ax2.set_ylabel("score", fontsize=9.5, color=INK_2)
    ax2.set_title("Perturb each winner by ±1% / ±2%: the constant is a needle, "
                  "the schedule a small plateau",
                  fontsize=11.5, color=INK, loc="left", pad=8)
    ax2.legend(frameon=False, fontsize=8.5, loc="center left", labelcolor=INK_2, ncol=1)

    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    out = args.root / f"exp07_e1b_edge_stage{args.stage}.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
