"""exp02_vs_exp03_stages.py -- pure MPC vs MPC+RL, per stage, on identical code.

A 2x6 grid of line charts: one column per curriculum stage, two rows of metrics.

    row 1: lap time (s)      = val_log ``length`` x dt
    row 2: max |n| (m)       = per-checkpoint max lateral offset, from val_log_step*.npz

Each panel overlays two runs against environment steps:

    exp02_mpc_reshaped_reward -- pure MPC, learning OFF, fixed weights.
    exp03_sac_fop             -- MPC+RL (SAC-FOP), same weights at init.

Why THIS exp02 and not ``exp02_mpc_baseline``: the reshaped run was executed on
exp03's own code state -- ``_Q_DIAG_DEFAULT[0] = 3e-2`` and the +/-50% q_diag_sqrt
box, both confirmed in its ``stage1/git.txt`` -- with the same seed, schedule and
validation cadence. It is the like-for-like control: the only difference from
exp03 is that learning is switched off. ``exp02_mpc_baseline`` ran the ORIGINAL
Q0=1e-1 code and laps 6.54 s, a controller exp03's learnable box cannot reach,
so comparing against it would confound "RL did not help" with "the MPC was
detuned". It is drawn as a dotted reference line in row 1, clearly marked
as out of reach.

The MPC run is deterministic -- all six of its validations are byte-identical --
so its line is flat by construction. That flatness is the point: it is the
no-learning control, and every deviation of the RL line from it is the effect
of training.

Rows share a y-axis so stages are directly comparable to each other.

Usage
-----
    python scripts/race_car/exp02_vs_exp03_stages.py
    python scripts/race_car/exp02_vs_exp03_stages.py --out /path/fig.png
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DT = 0.02
N_MAX = 0.12   # track half-width
N_EDGE = 0.17  # n_max + violation margin -> off-track truncation

MPC_ROOT = Path("output/exp02_mpc_reshaped_reward")
RL_ROOT = Path("output/exp03_sac_fop")
HONEST_ROOT = Path("output/exp02_mpc_baseline")
STAGES = (1, 2, 3, 4, 5, 6)

STAGE_NAME = {
    1: "S1 progress", 2: "S2 hybrid", 3: "S3 lap-time",
    4: "S4 mismatch", 5: "S5 randomized", 6: "S6 + jitter",
}

# Two series -> validated pair (all-pairs CVD dE 21.6, normal 32.3, both >=3:1).
C_MPC, C_RL = "#e34948", "#2a78d6"
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def read_val(path: Path) -> dict[str, list[float]]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def max_abs_n(stage_dir: Path) -> tuple[list[int], list[float]]:
    """Per-checkpoint max |n| from the validation trajectory npz files."""
    steps, vals = [], []
    for f in sorted(
        glob.glob(str(stage_dir / "val_log_step*.npz")),
        key=lambda p: int(re.search(r"step(\d+)", p).group(1)),
    ):
        with np.load(f) as d:
            vals.append(float(np.max(np.abs(d["n"]))))
        steps.append(int(re.search(r"step(\d+)", f).group(1)))
    return steps, vals


def style_axes(ax, ylabel: str | None, xlabel: bool) -> None:
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK_MUTED)
    if xlabel:
        ax.set_xlabel("environment steps", fontsize=8.5, color=INK_MUTED)


def series(ax, x, y, color, marker, label=None):
    ax.plot(
        x, y, color=color, linestyle="-", linewidth=2.0,
        marker=marker, markersize=5.0,
        markeredgecolor=SURFACE, markeredgewidth=0.8,
        label=label, zorder=3,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("output/compare_exp02_vs_exp03_stages.png"))
    args = p.parse_args()

    fig, axes = plt.subplots(2, 6, figsize=(21.0, 8.0), facecolor=SURFACE,
                             sharex=True, sharey="row")
    for ax in axes.ravel():
        ax.set_facecolor(SURFACE)

    honest = None
    hp = HONEST_ROOT / "stage1" / "val_log.csv"
    if hp.is_file():
        honest = read_val(hp)["length"][0] * DT

    summary = []
    for col, st in enumerate(STAGES):
        mdir, rdir = MPC_ROOT / f"stage{st}", RL_ROOT / f"stage{st}"
        mv, rv = read_val(mdir / "val_log.csv"), read_val(rdir / "val_log.csv")

        # ---- row 1: lap time ------------------------------------------------
        ax = axes[0, col]
        series(ax, mv["timestamp"], [n * DT for n in mv["length"]], C_MPC, "o",
               "pure MPC (exp02, learning off)" if col == 0 else None)
        series(ax, rv["timestamp"], [n * DT for n in rv["length"]], C_RL, "D",
               "MPC + RL (exp03, SAC-FOP)" if col == 0 else None)
        if honest is not None:
            ax.axhline(honest, color=INK_MUTED, linestyle=":", linewidth=1.3, zorder=1,
                       label="original-code MPC 6.54 s (outside exp03's box)" if col == 0 else None)
        ax.set_title(STAGE_NAME[st], fontsize=10.5, color=INK, pad=7)
        style_axes(ax, "lap time (s)" if col == 0 else None, xlabel=False)

        m_lap, r_lap = mv["length"][0] * DT, rv["length"][-1] * DT
        ax.annotate(
            f"+{r_lap - m_lap:.2f} s",
            xy=(0.5, 0.06), xycoords="axes fraction", ha="center",
            fontsize=9.5, color=C_RL, fontweight="bold",
        )

        # ---- row 2: max |n| --------------------------------------------------
        ax = axes[1, col]
        ms, mn = max_abs_n(mdir)
        rs, rn = max_abs_n(rdir)
        # Scale to the data, not to N_EDGE: nothing ever gets within 0.035 m of
        # the 0.17 m off-track line, so plotting up to it would compress the
        # entire signal into a sliver. The 0.12 m edge stays as the anchor and
        # the header states that 0.17 was never approached.
        ax.axhline(N_MAX, color=INK_MUTED, linestyle="--", linewidth=1.1, zorder=1,
                   label=f"track edge {N_MAX} m" if col == 0 else None)
        series(ax, ms, mn, C_MPC, "o")
        series(ax, rs, rn, C_RL, "D")
        style_axes(ax, "max |n| (m)" if col == 0 else None, xlabel=True)
        ax.set_xticks([0, 10000, 20000])
        ax.set_xticklabels(["0", "10k", "20k"])
        if mn and rn:
            ax.annotate(
                f"{rn[-1] - mn[0]:+.3f} m",
                xy=(0.5, 0.06), xycoords="axes fraction", ha="center",
                fontsize=9.5, color=C_RL, fontweight="bold",
            )
            summary.append((st, m_lap, r_lap, mn[0], rn[-1]))

    # headroom so the in-panel deltas never sit on a mark
    for row in (0, 1):
        lo, hi = axes[row, 0].get_ylim()
        axes[row, 0].set_ylim(lo - (hi - lo) * 0.20, hi + (hi - lo) * 0.05)

    handles = [h for ax in (axes[0, 0], axes[1, 0]) for h in ax.get_legend_handles_labels()[0]]
    labels = [ln for ax in (axes[0, 0], axes[1, 0]) for ln in ax.get_legend_handles_labels()[1]]
    fig.legend(handles, labels, fontsize=9.5, frameon=False, ncol=4,
               loc="upper left", bbox_to_anchor=(0.006, 0.880))

    fig.suptitle(
        "Pure MPC vs MPC+RL on identical code — six curriculum stages",
        fontsize=15, color=INK, x=0.006, ha="left", y=0.990,
    )
    fig.text(
        0.006, 0.938,
        "exp02_mpc_reshaped_reward (learning off) vs exp03_sac_fop (SAC-FOP), both on "
        "$Q_0$=3e-2 with the ±50 % q-box, seed 0, 20 000 steps.  The MPC line is flat because the "
        "controller is deterministic — that is the no-learning control.",
        fontsize=9, color=INK_MUTED, ha="left",
    )
    fig.text(
        0.006, 0.912,
        "Row 2 is scaled to the data: off-track truncation sits at 0.17 m and neither run "
        "came within 0.035 m of it, so no episode was ever truncated.",
        fontsize=9, color=INK_MUTED, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.855))
    fig.savefig(args.out, dpi=170, facecolor=SURFACE)
    print(f"wrote {args.out}")

    hdr = f"{'stage':<6}{'MPC lap':>9}{'RL lap':>9}{'d lap':>8}{'MPC max|n|':>12}{'RL max|n|':>11}{'d |n|':>9}"
    print("\n" + hdr)
    for st, ml, rl, mnv, rnv in summary:
        print(f"S{st:<5}{ml:>9.3f}{rl:>9.3f}{rl - ml:>+8.3f}{mnv:>12.4f}{rnv:>11.4f}{rnv - mnv:>+9.4f}")


if __name__ == "__main__":
    main()
