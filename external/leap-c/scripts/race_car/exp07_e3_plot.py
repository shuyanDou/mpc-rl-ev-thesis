"""exp07_e3_plot.py -- is per-vehicle Q[0] adaptation worth building?

Top row: each vehicle's own optimal Q[0] against each of the three plant scale factors,
as small multiples. If Q0* were driven by the vehicle, one of these panels would show a
trend; if the cloud is flat in all three, Q0* is not a function of the plant and there is
nothing for an adaptive scheme to learn.

Bottom: the prize itself. Every car's score curve in light grey, the fleet mean in colour,
the best single shared constant B marked on that mean, and the oracle A (each car on its own
best) as a rule above it. The gap A - B is the entire budget available to cross-lap
adaptation -- annotated in seconds, since that is the unit the decision thresholds are in.

Design notes:
  - Bubble area encodes each car's best score, per the experiment's spec, with a size key;
    area (not radius) is proportional to value, so the encoding reads honestly.
  - Individual car curves are drawn as a light grey pencil so the fleet mean stays legible
    over them -- 20 categorical colours would be meaningless and unvalidatable.
  - Crashed laps enter the mean at their real negative score (that is what a shared constant
    would actually cost) but are excluded from a car's own best.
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
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_e1_common import flag_reverse_laps  # noqa: E402

SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"
PENCIL = "#d8d7d0"
SCORE_PER_SECOND = 186.0  # the reward's w_time; converts score gaps into lap-time gaps
DEFAULT_ROOT = Path("output/exp07_curvature_actor")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    with open(args.root / "exp07_e3_plant_sweep.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["clean"] = str(r["clean"]).strip().lower() in ("true", "1")
        for k in ("plant_id", "cm1", "cr0", "cr2", "Q0", "lap_time", "score",
                  "frac_reverse", "max_abs_n"):
            r[k] = float(r[k])
    fit = flag_reverse_laps(rows)
    valid = lambda r: r["clean"] and not r["is_reverse"]  # noqa: E731
    print(f"{fit['n_reverse']} reverse lap(s) excluded "
          f"({fit['n_direct']} classified by direct v<0 measurement)")

    q_grid = sorted({r["Q0"] for r in rows})
    plants = sorted({r["plant_id"] for r in rows})
    best = {}
    for p in plants:
        cand = [r for r in rows if r["plant_id"] == p and valid(r)]
        if cand:
            best[p] = max(cand, key=lambda r: r["score"])

    # Crashes stay in the fleet mean at face value -- a shared constant that puts a car off
    # the track must pay for it. REVERSE laps do not: their score (-800 to -1200) is an
    # artefact of the env booking a backwards lap as a success, so averaging it in would let
    # one env quirk decide which constant looks best.
    def fleet_scores(q):
        return [r["score"] for r in rows if r["Q0"] == q and not r["is_reverse"]]

    mean_curve = np.array([np.mean(fleet_scores(q)) if fleet_scores(q) else np.nan
                           for q in q_grid])
    q_shared = q_grid[int(np.nanargmax(mean_curve))]
    B = float(np.nanmax(mean_curve))
    A = float(np.mean([b["score"] for b in best.values()]))
    gain_s = (A - B) / SCORE_PER_SECOND

    # A second, assumption-free reading in the user's own units: restrict to the Q[0] values
    # that give EVERY car a valid lap (a shared constant must at minimum not crash anyone),
    # then compare mean lap times. If no such Q[0] exists, that is the stronger finding.
    n_cars = len(plants)
    feasible_all = [q for q in q_grid
                    if sum(1 for r in rows if r["Q0"] == q and valid(r)) == n_cars]
    t_best = {p: b["lap_time"] for p, b in best.items()}
    A_t = float(np.mean(list(t_best.values()))) if t_best else float("nan")
    if feasible_all:
        means_t = {q: float(np.mean([r["lap_time"] for r in rows
                                     if r["Q0"] == q and valid(r)])) for q in feasible_all}
        q_shared_t = min(means_t, key=lambda q: means_t[q])
        B_t = means_t[q_shared_t]
    else:
        q_shared_t, B_t = float("nan"), float("nan")
    print(f"Q[0] values valid for ALL {n_cars} cars: "
          f"{[f'{q:.2f}' for q in feasible_all] or 'NONE'}")
    print(f"lap-time reading: A={A_t:.3f} s  B={B_t:.3f} s (Q0={q_shared_t})  "
          f"ceiling={B_t - A_t:.3f} s")

    fig = plt.figure(figsize=(10.4, 8.4), constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])

    # ---------------------------------------------------- top: Q0* vs plant parameters
    scores = np.array([b["score"] for b in best.values()])
    s_lo, s_hi = scores.min(), scores.max()
    area = lambda s: 30 + 220 * (s - s_lo) / max(s_hi - s_lo, 1e-9)  # noqa: E731
    axes_top = []
    for i, (key, label) in enumerate([("cm1", "$c_{m1}$ scale"),
                                      ("cr0", "$c_{r0}$ scale"),
                                      ("cr2", "$c_{r2}$ scale")]):
        ax = fig.add_subplot(gs[0, i])
        axes_top.append(ax)
        ax.set_facecolor(SURFACE)
        xs = [best[p][key] for p in best]
        ys = [best[p]["Q0"] for p in best]
        ax.scatter(xs, ys, s=[area(best[p]["score"]) for p in best], color=BLUE,
                   alpha=0.75, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        if len(xs) > 2 and len(set(ys)) > 1:
            r = float(np.corrcoef(xs, ys)[0, 1])
            ax.set_title(f"{label}   (r = {r:+.2f})", fontsize=9.5, color=INK_2, pad=6)
        else:
            ax.set_title(label, fontsize=9.5, color=INK_2, pad=6)
        ax.set_xlabel(label, fontsize=8.8, color=MUTED)
        if i == 0:
            ax.set_ylabel("that car's own best $Q[0]$", fontsize=9.5, color=INK_2)
        ax.set_ylim(min(q_grid) - 0.005, max(q_grid) + 0.005)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    key_handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=np.sqrt(area(s)) / 2.2,
               color=BLUE, alpha=0.75, label=f"best score {s:+.0f}")
        for s in (s_lo, s_hi)
    ]
    axes_top[-1].legend(handles=key_handles, frameon=False, fontsize=7.5,
                        labelcolor=INK_2, loc="upper right", labelspacing=1.1,
                        borderpad=0.8)

    # ------------------------------------------------------------- bottom: the prize
    ax = fig.add_subplot(gs[1, :])
    ax.set_facecolor(SURFACE)
    # Clip to the band where the decision lives. Crash scores run to -1200 and would
    # compress the entire +100..+150 structure -- the part the verdict is read from -- into
    # a few pixels. Curves leaving the band are drawn to the edge and the count is stated.
    y_lo, y_hi = -260.0, 190.0
    n_off = 0
    for p in plants:
        pts = sorted((r for r in rows if r["plant_id"] == p), key=lambda r: r["Q0"])
        ys = [r["score"] for r in pts]
        n_off += sum(1 for y in ys if y < y_lo)
        ax.plot([r["Q0"] for r in pts], np.clip(ys, y_lo, y_hi), color=PENCIL,
                linewidth=1.1, zorder=2)
    mean_clip = np.clip(mean_curve, y_lo, y_hi)
    ax.plot(q_grid, mean_clip, color=BLUE, linewidth=2.4, marker="o", markersize=6,
            zorder=4, label="fleet mean score (one shared $Q[0]$)")
    off = [(q, m) for q, m in zip(q_grid, mean_curve) if m < y_lo]
    if off:
        ax.annotate(f"mean falls to {min(m for _, m in off):+.0f} once a shared $Q[0]$ "
                    f"starts crashing cars",
                    (off[0][0], y_lo), textcoords="offset points", xytext=(-30, 18),
                    fontsize=8, color=INK_2, ha="right")
    ax.scatter([q_shared], [B], s=170, facecolor="none", edgecolor=INK, linewidth=2,
               zorder=5)
    ax.annotate(f"B = best shared constant\n$Q[0]$ = {q_shared:.3f},  {B:+.1f}",
                (q_shared, B), textcoords="offset points", xytext=(14, -34),
                fontsize=8.5, color=INK_2)
    ax.axhline(A, color=ORANGE, linewidth=2, linestyle=(0, (5, 3)), zorder=4)
    ax.annotate(f"A = every car on its OWN best  {A:+.1f}",
                (q_grid[0], A), textcoords="offset points", xytext=(2, 7),
                fontsize=8.5, color=ORANGE)
    ax.annotate("", xy=(q_shared, A), xytext=(q_shared, B),
                arrowprops=dict(arrowstyle="<->", color=INK, linewidth=1.5), zorder=6)
    ax.annotate(f"adaptation ceiling\nA − B = {A - B:.1f} score = {gain_s:.3f} s/lap",
                (q_shared, (A + B) / 2), textcoords="offset points", xytext=(-210, 24),
                fontsize=9, color=INK)
    ax.set_ylim(y_lo, y_hi)
    if n_off:
        ax.text(q_grid[0], y_lo + 8,
                f"{n_off} car-laps score below {y_lo:.0f} (crashes, one reverse lap) "
                f"and are drawn on the floor",
                fontsize=7.5, color=MUTED, va="bottom")
    ax.set_xlabel("constant $Q[0]$ applied to the whole fleet", fontsize=9.5, color=INK_2)
    ax.set_ylabel("score", fontsize=9.5, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=PENCIL, linewidth=1.1,
                          label=f"each of the {len(plants)} vehicles"))
    ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=INK_2,
              loc="center left", bbox_to_anchor=(0.01, 0.42))

    q_stars = np.array([best[p]["Q0"] for p in best])
    spread = f"{q_stars.min():.2f}–{q_stars.max():.2f}" if len(q_stars) else "n/a"
    fig.suptitle("What is the ceiling on per-vehicle adaptation of Q[0]?",
                 fontsize=13, color=INK, x=0.008, ha="left", y=1.045)
    fig.text(0.008, 1.008,
             f"{len(plants)} vehicles x {len(q_grid)} constant weights. Optimal Q[0] spans "
             f"{spread}; the whole prize for adapting per vehicle is {gain_s:.3f} s/lap.",
             fontsize=9, color=INK_2, ha="left")

    out = args.root / "exp07_e3_plant_sweep.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    print(f"A={A:+.1f}  B={B:+.1f} (Q0={q_shared:.3f})  ceiling={A - B:.1f} score "
          f"= {gain_s:.3f} s")


if __name__ == "__main__":
    main()
