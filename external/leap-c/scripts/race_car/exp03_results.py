"""exp03_results.py -- the four exp03 training-result curves, six stages on shared axes.

A 2x2 figure, all six curriculum stages overlaid in every panel, solid lines
throughout, one colour per stage:

    (a) Validation score            (b) Validation lap time
    (c) Training episode return     (d) Validation episode length

Reads only the CSV logs (no torch/acados import), so it runs in ~1 s.

Two things about the panels that are deliberate, not oversights:

* (a) and (c) plot the **change from each stage's first logged value**, not the
  raw number. The six stages run three different reward presets -- progress
  (score ~ +10.7), reshaped hybrid (~ -25) and lap_time (~ +93) -- so the
  between-stage spread is ~118 units while the within-stage learning signal is
  ~1 unit. On one raw axis every curve is a flat line. Each stage's absolute
  baseline is printed in the legend, so nothing is hidden.
* (b) and (d) are the same measurement in two units: lap time = episode length
  x dt, dt = 0.02 s. Both are drawn because the thesis quotes both.

Usage
-----
    python scripts/race_car/exp03_results.py
    python scripts/race_car/exp03_results.py --out /path/fig.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DT = 0.02
EXP03_ROOT = Path("output/exp03_sac_fop")
STAGES = (1, 2, 3, 4, 5, 6)

# Validated categorical subset: passes the all-pairs CVD and normal-vision
# gates on the light surface (worst CVD dE 6.9 -> in the 6-8 floor band, so
# every series also carries a distinct marker and a direct end label).
STAGE_COLOR = {
    1: "#2a78d6", 2: "#008300", 3: "#eda100",
    4: "#1baf7a", 5: "#4a3aa7", 6: "#e34948",
}
STAGE_MARKER = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v", 6: "P"}
STAGE_NAME = {
    1: "S1 progress",
    2: "S2 hybrid",
    3: "S3 lap-time",
    4: "S4 mismatch",
    5: "S5 randomized",
    6: "S6 + jitter",
}

INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def read_csv(path: Path) -> dict[str, list[float]]:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: [float(r[k]) for r in rows] for k in rows[0]} if rows else {}


def style_axes(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
    ax.set_xlabel("environment steps", fontsize=9.5, color=INK_MUTED)
    ax.set_ylabel(ylabel, fontsize=9.5, color=INK_MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def line(ax, x, y, st, label=None, end_label=True, dy=0.0):
    ax.plot(
        x, y,
        color=STAGE_COLOR[st], linestyle="-", linewidth=2.0,
        marker=STAGE_MARKER[st], markersize=5.0,
        markeredgecolor=SURFACE, markeredgewidth=0.8,
        label=label, zorder=3,
    )
    if end_label and len(x):
        ax.annotate(
            f"S{st}", xy=(x[-1], y[-1]), xytext=(5, dy),
            textcoords="offset points", fontsize=8,
            color=STAGE_COLOR[st], va="center", fontweight="bold", zorder=4,
        )


def make_room(ax, where: str, frac: float = 0.34) -> None:
    """Grow one end of the y-range so the legend sits on empty surface.

    Cheaper and more honest than a translucent legend box floating over the
    marks -- the data keeps its full extent, the label just stops overlapping.
    """
    lo, hi = ax.get_ylim()
    pad = (hi - lo) * frac
    ax.set_ylim(lo - pad, hi) if where == "lower" else ax.set_ylim(lo, hi + pad)


def stagger(vals: list[float]) -> list[float]:
    """Vertical offsets so identical end values don't overprint their labels."""
    seen: dict[float, int] = {}
    out = []
    for v in vals:
        k = round(v, 3)
        out.append(6.0 * seen.get(k, 0))
        seen[k] = seen.get(k, 0) + 1
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=EXP03_ROOT)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    val, tr = {}, {}
    for st in STAGES:
        d = args.root / f"stage{st}"
        if (d / "val_log.csv").is_file():
            val[st] = read_csv(d / "val_log.csv")
        if (d / "train_log.csv").is_file():
            tr[st] = read_csv(d / "train_log.csv")
    if not val:
        raise SystemExit(f"no stage data under {args.root}")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5), facecolor=SURFACE)
    for ax in axes.ravel():
        ax.set_facecolor(SURFACE)

    sts = sorted(val)
    xpad = (-900, 22400)

    # ---- (a) validation score ------------------------------------------------
    ax = axes[0, 0]
    dys = stagger([val[s]["score"][-1] - val[s]["score"][0] for s in sts])
    for st, dy in zip(sts, dys):
        v = val[st]
        line(ax, v["timestamp"], [x - v["score"][0] for x in v["score"]], st,
             label=f"{STAGE_NAME[st]}  (step 0: {v['score'][0]:+.1f})", dy=dy)
    ax.axhline(0.0, color="#c3c2b7", linewidth=1.2, zorder=1)
    ax.set_xlim(*xpad)
    style_axes(ax, "(a) Validation score — change from step 0", "Δ score")
    make_room(ax, "lower")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower left")

    # ---- (b) validation lap time ---------------------------------------------
    ax = axes[0, 1]
    dys = stagger([val[s]["length"][-1] * DT for s in sts])
    for st, dy in zip(sts, dys):
        v = val[st]
        line(ax, v["timestamp"], [n * DT for n in v["length"]], st,
             label=STAGE_NAME[st], dy=dy)
    ax.set_xlim(*xpad)
    style_axes(ax, "(b) Validation lap time — rises in every stage", "lap time (s)")
    make_room(ax, "upper")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")

    # ---- (c) training episode return -----------------------------------------
    ax = axes[1, 0]
    for st in sts:
        t = tr.get(st)
        if not t:
            continue
        line(ax, t["timestamp"], [x - t["r"][0] for x in t["r"]], st,
             label=f"{STAGE_NAME[st]}  (first: {t['r'][0]:+.1f})", end_label=False)
    ax.axhline(0.0, color="#c3c2b7", linewidth=1.2, zorder=1)
    ax.set_xlim(*xpad)
    style_axes(ax, "(c) Training episode return — change from first log",
               "Δ episode return")
    make_room(ax, "lower")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower left")

    # ---- (d) validation episode length ---------------------------------------
    ax = axes[1, 1]
    dys = stagger([float(val[s]["length"][-1]) for s in sts])
    for st, dy in zip(sts, dys):
        v = val[st]
        line(ax, v["timestamp"], v["length"], st, label=STAGE_NAME[st], dy=dy)
    ax.set_xlim(*xpad)
    style_axes(ax, "(d) Validation episode length  (= panel b ÷ dt, dt = 0.02 s)",
               "episode length (steps)")
    make_room(ax, "upper")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")

    fig.suptitle(
        "exp03 SAC-FOP on race_car — training results, six curriculum stages",
        fontsize=14.5, color=INK, x=0.008, ha="left", y=0.985,
    )
    fig.text(
        0.008, 0.951,
        "20 000 steps/stage · batch 64 · update_freq 16 · val every 4 000 steps "
        "(1 deterministic rollout) · seed 0.  Panels (a)/(c) show Δ because the three "
        "reward presets differ by ~118 units in absolute score; baselines are in the legend.",
        fontsize=8.5, color=INK_MUTED, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    out = args.out or (args.root / "exp03_results.png")
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
