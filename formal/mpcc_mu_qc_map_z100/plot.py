"""Figure of the (mu, q_c) map on the all-100 slack platform (copy of formal/mpcc_mu_qc_map/plot.py;
mu rows above 0.35 are not evenly spaced and are all labelled, a line marks the change)."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
UNSAFE = "#d9d8d1"            # neutral fill for pairs that are not 20/20 (or exits on seed 0)
RAMP = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
RAMP.set_bad(UNSAFE)


def _axes(ax, mus, qcs, title):
    ax.set_facecolor(SURFACE)
    ax.set_xticks(range(len(qcs)))
    last = len(qcs) - 1                       # label every second q_c and the end, not its neighbour
    ax.set_xticklabels([f"{q:.3g}" if (i % 2 == 0 and i < last - 1) or i == last else ""
                        for i, q in enumerate(qcs)], fontsize=7, color=INK2)
    ax.set_yticks(range(len(mus)))
    ax.set_yticklabels([f"{m:g}" if (i % 5 == 0 and m <= 0.35) or m > 0.35 else ""
                        for i, m in enumerate(mus)], fontsize=7, color=INK2)
    k = sum(m <= 0.35 + 1e-9 for m in mus)
    if k < len(mus):
        ax.axhline(k - 0.5, color=INK2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("q_c (log grid; terminal 2 q_c)", color=INK2, fontsize=8)
    ax.set_ylabel("mu (step 0.01 up to 0.35, then uneven)", color=INK2, fontsize=8)
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    for side in ax.spines.values():
        side.set_color(MUTED)


def plot_map(seed0: list[dict], rows: list[dict], ana: dict, path: Path) -> None:
    mus = sorted({r["job"]["mu"] for r in seed0})
    qcs = sorted({r["job"]["q_c"] for r in seed0})
    mi = {m: i for i, m in enumerate(mus)}
    qi = {q: j for j, q in enumerate(qcs)}
    panels = 3 if rows else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 6.8), facecolor=SURFACE, squeeze=False)
    axes = axes[0]

    # 1: seed-0 lap time; exits shown as the neutral fill with an x
    A = np.full((len(mus), len(qcs)), np.nan)
    exits = []
    for r in seed0:
        i, j = mi[r["job"]["mu"]], qi[r["job"]["q_c"]]
        if r["track_012"]:
            A[i, j] = r["lap_time_interp_s"]
        else:
            exits.append((j, i))
    im = axes[0].imshow(np.ma.masked_invalid(A), origin="lower", aspect="auto", cmap=RAMP)
    if exits:
        xs, ys = zip(*exits)
        axes[0].scatter(xs, ys, marker="x", s=14, color=INK2, linewidths=0.8)
    _axes(axes[0], mus, qcs, f"start s = -2 (n = 0): lap time\n{len(seed0) - len(exits)}/{len(seed0)} "
                             f"inside 0.12 m; grey with x = left 0.12 m")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    cb.set_label("lap time [s]", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)

    if rows:
        nval = max(r["val_track"] for r in rows) if rows else 20
        nval = 20
        # 2: validation pass count, numbers printed where below 20
        Cn = np.zeros((len(mus), len(qcs)))
        for r in rows:
            Cn[mi[r["mu"]], qi[r["q_c"]]] = r["val_track"]
        im2 = axes[1].imshow(Cn, origin="lower", aspect="auto", cmap=RAMP, vmin=0, vmax=nval)
        for r in rows:
            if r["val_track"] < nval:
                axes[1].text(qi[r["q_c"]], mi[r["mu"]], str(r["val_track"]), ha="center", va="center",
                             fontsize=5.5, color=INK if r["val_track"] < 12 else SURFACE)
        _axes(axes[1], mus, qcs, "20 validation starts (n perturbed only)\nlaps inside 0.12 m; number shown when < 20")
        cb2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.02)
        cb2.set_label("laps inside (of 20)", fontsize=8, color=INK2)
        cb2.ax.tick_params(labelsize=7, colors=INK2)

        # 3: validation mean lap of safe pairs (20/20), fastest pair ringed, contiguous ceiling line
        L = np.full((len(mus), len(qcs)), np.nan)
        for r in rows:
            if r["val_track"] == nval:
                L[mi[r["mu"]], qi[r["q_c"]]] = r["val_lap_mean"]
        im3 = axes[2].imshow(np.ma.masked_invalid(L), origin="lower", aspect="auto", cmap=RAMP)
        ceil = ana.get("ceiling_per_q_c", {})
        cx, cy = [], []
        for q in qcs:
            c = ceil.get(f"{q:g}", {}).get("contiguous_ceiling")
            if c is not None:
                cx.append(qi[q])
                cy.append(mi[c] + 0.5)
        if cx:
            axes[2].step(cx, cy, where="mid", color=INK, linewidth=1.2, label="contiguous safe ceiling")
        f = ana.get("fastest")
        if f:
            axes[2].scatter([qi[f["q_c"]]], [mi[f["mu"]]], s=90, facecolors="none", edgecolors=INK,
                            linewidths=1.5, label=f"fastest pair ({f['mu']:.2f}, {f['q_c']:g}) "
                                                   f"{f['val_lap_mean']:.3f} s")
        axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=7, frameon=False,
                       ncol=1)
        _axes(axes[2], mus, qcs, "safe pairs (20/20 inside): mean validation lap\ngrey = not safe")
        cb3 = fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.02)
        cb3.set_label("mean lap [s]", fontsize=8, color=INK2)
        cb3.ax.tick_params(labelsize=7, colors=INK2)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
