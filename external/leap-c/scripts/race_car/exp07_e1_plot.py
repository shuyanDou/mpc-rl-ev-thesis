"""exp07_e1_plot.py -- figures for E1 (does WITHIN-LAP variation of Q[0] beat a constant?).

Reads output/exp07_curvature_actor/exp07_e1_schedule_sweep_stage{N}.csv and writes three
figures next to it. Each is a q_straight x q_corner grid, one panel per lookahead `lead`:

  exp07_e1_score.png     -- THE headline. score MINUS the best constant Q[0]. Diverging,
                            gray at the bar, so "beats the constant" is a color side and not
                            a number to be compared by hand. The ringed cells are the
                            measured winners -- the "constant optimum" line asked for, drawn
                            as a boundary between cells rather than a contour, because a
                            contour would interpolate through (q_straight, q_corner) pairs
                            that were never simulated.

  exp07_e1_lap_time.png  -- the same grid in lap time, sequential (lighter = faster); cells
                            faster than the best constant are ringed.

  exp07_e1_attribution.png -- the control. score MINUS the schedule's OWN time-average Q[0]
                            re-run as a constant. This is the figure that separates "the
                            variation helped" from "the mean was simply higher"; without it
                            a blue cell in figure 1 proves nothing about scheduling.

Design notes (deliberate, not defaults):
  - Diverging blue<->red with a NEUTRAL GRAY midpoint pinned to the baseline, symmetric
    limits. Both arms are stepped to matched OKLab lightness (blue 0.905/0.764/0.622/0.480/
    0.338, red within 0.001) so neither side reads as "louder"; the pole pair validates at
    CVD dE 23.6 protan / 31.9 normal on the light surface.
  - Lap time is MAGNITUDE, so it gets a single-hue ramp, never the diverging one.
  - Laps that are not laps are kept OFF the value scale and marked instead: DNF (left the
    track, scores about -130) and REV (drove the track backwards, scores about -700 -- the
    env terminates on s > pathlength without checking heading). Either one on the scale
    would compress the real +-20 point structure of every other cell into one shade.
  - Every cell carries its number, so the figure is its own table view and identity never
    rests on color alone. Cells that beat the bar are also ringed, so the "wins" survive
    grayscale printing.
  - The q_straight == q_corner cell is a CONSTANT, not a schedule (both grids contain 0.16).
    It is never ringed as a win: it is the thing being compared against.
  - A dagger marks solver-suspect cells (QP failure over 5%): above Q0 ~ 0.17 acados starts
    returning non-converged iterates, and a lap time built from those is not a lap time.

Usage:
    python scripts/race_car/exp07_e1_plot.py
    python scripts/race_car/exp07_e1_plot.py --stage 4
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp07_e1_common import flag_reverse_laps  # noqa: E402

DT = 0.02
QP_FAIL_TOL = 0.05
DEFAULT_ROOT = Path("output/exp07_curvature_actor")

# --- chrome & ink (light surface) ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
DNF_FILL = "#e8e7e2"

# --- diverging ramp: blue (better than baseline) <-> red (worse), gray midpoint ---
BLUE_ARM = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
RED_ARM = ["#f9d6d5", "#ec9897", "#e34948", "#a52928", "#641818"]
NEUTRAL = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list(
    "e1_div", [*RED_ARM[::-1], NEUTRAL, *BLUE_ARM]
)
DIVERGING.set_bad(DNF_FILL)
SEQUENTIAL = LinearSegmentedColormap.from_list("e1_seq", BLUE_ARM)
SEQUENTIAL.set_bad(DNF_FILL)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(v, default=float("nan")) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def as_bool(v) -> bool:
    return str(v).strip().lower() in ("true", "1")


def grids(sched: list[dict]) -> tuple[list[float], list[float], list[float]]:
    leads = sorted({as_float(r["lead"]) for r in sched})
    q_str = sorted({as_float(r["q_straight"]) for r in sched})
    q_cor = sorted({as_float(r["q_corner"]) for r in sched})
    return leads, q_str, q_cor


def field_grid(sched, leads, q_str, q_cor, key, clean_only=True):
    """(lead, q_straight, q_corner) cube of `key`, NaN where the lap is not a valid lap.

    Returns (values, valid, suspect, reverse). A REVERSE lap is invalid but its failure mode
    is not the DNF one, so it is tracked separately and labelled separately -- and kept off
    the value scale, since a -700 reverse score would compress the real +-20 structure of
    every other cell into a single shade.
    """
    out = np.full((len(leads), len(q_str), len(q_cor)), np.nan)
    ok = np.zeros_like(out, dtype=bool)
    susp = np.zeros_like(out, dtype=bool)
    rev = np.zeros_like(out, dtype=bool)
    for r in sched:
        i = leads.index(as_float(r["lead"]))
        j = q_str.index(as_float(r["q_straight"]))
        k = q_cor.index(as_float(r["q_corner"]))
        reverse = bool(r.get("is_reverse"))
        valid = as_bool(r["clean"]) and not reverse
        ok[i, j, k] = valid
        rev[i, j, k] = reverse
        susp[i, j, k] = as_float(r["qp_fail_rate"], 0.0) > QP_FAIL_TOL
        if valid or not clean_only:
            out[i, j, k] = as_float(r[key])
    return out, ok, susp, rev


def panel(ax, data, ok, susp, rev, q_str, q_cor, *, cmap, norm, fmt, wins=None):
    """One q_straight x q_corner heatmap. Rows ascend upward; cells carry their number."""
    masked = np.ma.masked_invalid(data)
    im = ax.imshow(masked, cmap=cmap, norm=norm, origin="lower", aspect="auto",
                   interpolation="nearest")
    # 2px surface gap between cells -- fills must not touch
    ax.set_xticks(np.arange(len(q_cor)))
    ax.set_yticks(np.arange(len(q_str)))
    ax.set_xticks(np.arange(-0.5, len(q_cor), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(q_str), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2.0)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0, colors=MUTED, labelsize=8)
    ax.set_xticklabels([f"{v:.2f}" for v in q_cor])
    ax.set_yticklabels([f"{v:.2f}" for v in q_str])
    for side in ax.spines.values():
        side.set_visible(False)

    rgba = cmap(norm(np.nan_to_num(data, nan=0.0)))
    for j in range(len(q_str)):
        for k in range(len(q_cor)):
            if not ok[j, k]:
                reverse = bool(rev[j, k])
                ax.add_patch(Rectangle((k - 0.5, j - 0.5), 1, 1, facecolor=DNF_FILL,
                                       edgecolor=MUTED,
                                       hatch="xxx" if reverse else "///", linewidth=0.0,
                                       alpha=0.9, zorder=2))
                ax.text(k, j, "REV" if reverse else "DNF", ha="center", va="center",
                        fontsize=7.5, color=INK_2, zorder=3)
                continue
            lum = 0.299 * rgba[j, k, 0] + 0.587 * rgba[j, k, 1] + 0.114 * rgba[j, k, 2]
            col = "#ffffff" if lum < 0.55 else INK
            dag = "†" if susp[j, k] else ""
            ax.text(k, j, f"{fmt(data[j, k])}{dag}", ha="center", va="center",
                    fontsize=8, color=col, zorder=3)
            if wins is not None and wins[j, k]:
                # Ring, not a contour line: the grid is 6x5 sample points, and a contour
                # would draw an interpolated boundary through space that was never
                # simulated. The ring marks exactly the cells that were measured to win.
                ax.add_patch(Rectangle((k - 0.42, j - 0.42), 0.84, 0.84, fill=False,
                                       edgecolor=INK, linewidth=1.8, zorder=4))
    return im


def figure(cube, ok_cube, susp_cube, rev_cube, leads, q_str, q_cor, *, cmap, norm, fmt,
           title, subtitle, cbar_label, wins_cube=None, win_label=None, out: Path):
    if not np.isfinite(cube).any():
        # Every lap in the cube crashed. Plotting it would draw a colorbar over an empty
        # value range and invite reading a scale that has no data behind it.
        print(f"skipped {out.name}: no clean lap anywhere in the grid")
        return
    fig, axes = plt.subplots(1, len(leads), figsize=(3.05 * len(leads) + 1.6, 4.5),
                             sharey=True, constrained_layout=True)
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes)
    im = None
    for i, (ax, lead) in enumerate(zip(axes, leads)):
        ax.set_facecolor(SURFACE)
        im = panel(ax, cube[i], ok_cube[i], susp_cube[i], rev_cube[i], q_str, q_cor,
                   cmap=cmap, norm=norm, fmt=fmt,
                   wins=None if wins_cube is None else wins_cube[i])
        ax.set_title(f"lead = {lead:.2f} m", fontsize=9.5, color=INK, pad=6)
        ax.set_xlabel("$q_\\mathrm{corner}$", fontsize=9, color=INK_2)
        if i == 0:
            ax.set_ylabel("$q_\\mathrm{straight}$", fontsize=9, color=INK_2)

    cb = fig.colorbar(im, ax=list(axes), fraction=0.032, pad=0.015)
    cb.set_label(cbar_label, fontsize=8.5, color=INK_2)
    cb.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    cb.outline.set_visible(False)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=DNF_FILL, edgecolor=MUTED, hatch="///",
                  label="did not finish / left the track"),
    ]
    if rev_cube.any():
        handles.append(Rectangle((0, 0), 1, 1, facecolor=DNF_FILL, edgecolor=MUTED,
                                 hatch="xxx",
                                 label="drove the track in REVERSE (not a lap)"))
    if wins_cube is not None:
        handles.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, linewidth=1.8,
                                 label=win_label or "beats the reference"))
    handles.append(Line2D([], [], linestyle="none", marker="$\\dagger$", color=INK_2,
                          markersize=7, label=f"QP failure > {100 * QP_FAIL_TOL:.0f}% "
                                              f"(iterate not converged)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.045))

    fig.suptitle(title, fontsize=12, color=INK, x=0.012, ha="left", y=1.10)
    fig.text(0.012, 1.035, subtitle, fontsize=8.8, color=INK_2, ha="left")
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, default=2, choices=[2, 4])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    csv_path = args.root / f"exp07_e1_schedule_sweep_stage{args.stage}.csv"
    rows = read_rows(csv_path)
    for r in rows:
        r["clean"] = as_bool(r["clean"])
        r["lap_time"], r["score"] = as_float(r["lap_time"]), as_float(r["score"])
    fit = flag_reverse_laps(rows)
    if fit["n_reverse"]:
        print(f"lap validity: score = {fit['slope']:.1f}*T + {fit['intercept']:.1f} over "
              f"{fit['n_inlier']} forward laps (residual sd {fit['resid_std']:.2f}); "
              f"{fit['n_reverse']} reverse lap(s) excluded from the value scale")
    sched = [r for r in rows if r["kind"] == "sched"]
    # Every constant-Q[0] policy measured, not just the coarse FIXED grid: the matched
    # constants sample Q[0] far more finely and contain the true optimum.
    fixed_clean = [r for r in rows if r["kind"] in ("fixed", "const_match") and r["clean"]
                   and not r["is_reverse"]]
    if not sched:
        raise SystemExit(f"no schedule rows in {csv_path}")
    if not fixed_clean:
        raise SystemExit("no clean FIXED baseline row -- cannot place the reference line")

    best_fixed = max(fixed_clean, key=lambda r: as_float(r["score"]))
    bar_score = as_float(best_fixed["score"])
    bar_lap = as_float(best_fixed["lap_time"])
    bar_q0 = as_float(best_fixed["q_straight"])
    print(f"reference: best constant Q0={bar_q0:.4f} -> {bar_lap:.2f} s, "
          f"score {bar_score:+.1f}  [{best_fixed['kind']}]")

    leads, q_str, q_cor = grids(sched)
    score, ok, susp, rev = field_grid(sched, leads, q_str, q_cor, "score")
    lap, _, _, _ = field_grid(sched, leads, q_str, q_cor, "lap_time")

    # q_straight == q_corner is a CONSTANT, not a schedule -- the two grids share 0.16.
    # It must never be ringed as "variation beat the constant": it IS the constant.
    varies = np.ones_like(score, dtype=bool)
    for jj, a in enumerate(q_str):
        for kk, b in enumerate(q_cor):
            if abs(a - b) < 1e-12:
                varies[:, jj, kk] = False

    # ---------------- figure 1: score vs the best constant ----------------
    if not np.isfinite(score).any():
        print("WARNING: every schedule in the sweep crashed -- no value scale to draw. "
              "The verdict still stands (see the sweep's own printout); there is simply "
              "nothing to shade.")
    d_score = score - bar_score
    lim = float(np.nanmax(np.abs(d_score))) if np.isfinite(d_score).any() else 1.0
    lim = max(lim, 1.0)
    figure(
        d_score, ok, susp, rev, leads, q_str, q_cor,
        cmap=DIVERGING, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim),
        fmt=lambda v: f"{v:+.1f}",
        wins_cube=np.where(np.isfinite(d_score), (d_score > 0) & varies, False),
        win_label=f"beats the best constant (Q0={bar_q0:.4f}, score {bar_score:+.1f})",
        title="Does within-lap variation of Q[0] beat the best constant?",
        subtitle=(f"score minus the best constant, stage {args.stage} nominal plant, "
                  f"reward 120/186/30/150. Blue = the schedule wins."),
        cbar_label="score − best constant",
        out=args.root / f"exp07_e1_score_stage{args.stage}.png",
    )

    # ---------------- figure 2: lap time ----------------
    lo, hi = ((np.nanmin(lap), np.nanmax(lap)) if np.isfinite(lap).any()
              else (bar_lap, bar_lap + DT))
    figure(
        lap, ok, susp, rev, leads, q_str, q_cor,
        cmap=SEQUENTIAL, norm=plt.Normalize(vmin=min(lo, bar_lap), vmax=max(hi, bar_lap)),
        fmt=lambda v: f"{v:.2f}",
        wins_cube=np.where(np.isfinite(lap), (lap < bar_lap - 1e-9) & varies, False),
        win_label=f"faster than the best constant ({bar_lap:.2f} s)",
        title="Lap time of the hand curvature schedule",
        subtitle=(f"lighter = faster; quantum is one step = {DT:.2f} s, so anything under "
                  f"two steps is not a result."),
        cbar_label="lap time [s]",
        out=args.root / f"exp07_e1_lap_time_stage{args.stage}.png",
    )

    # ---------------- figure 3: attribution vs the schedule's own mean ----------------
    if any(r.get("match_score") not in ("", None) for r in sched):
        gain, _, _, _ = field_grid(sched, leads, q_str, q_cor, "gain_vs_match")
        if np.isfinite(gain).any():
            lim = max(float(np.nanmax(np.abs(gain))), 1.0)
            figure(
                gain, ok, susp, rev, leads, q_str, q_cor,
                cmap=DIVERGING, norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim),
                fmt=lambda v: f"{v:+.1f}",
                wins_cube=np.where(np.isfinite(gain), (gain > 0) & varies, False),
                win_label="beats its own time-average Q[0] run as a constant",
                title="Is the gain from the VARIATION, or just from a higher mean Q[0]?",
                subtitle=("score minus the same schedule's time-average Q[0] re-run as a "
                          "constant. Blue = the variation itself is doing the work."),
                cbar_label="score − matched constant",
                out=args.root / f"exp07_e1_attribution_stage{args.stage}.png",
            )
    else:
        print("no matched-constant column in the CSV -- skipping the attribution figure "
              "(re-run the sweep without --no-matched-const)")


if __name__ == "__main__":
    main()
