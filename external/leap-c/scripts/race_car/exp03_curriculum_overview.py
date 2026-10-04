"""exp03_curriculum_overview.py -- one figure for the whole exp03 curriculum.

Where ``exp03_analyze.py`` renders a per-stage deep dive (trajectories, npz
reconstruction), this script answers the cross-stage question: *what changed
over training steps, in all six stages at once?* It reads only the CSV logs
leap_c already writes, so it needs no acados/torch import and runs in ~1 s.

Panels (2x3), x-axis = environment steps in every one:

  (a) Validation lap time   -- val_log ``length`` x dt. THE headline metric.
      Reference lines: exp02 pure-MPC 6.54 s (honest Q0=1e-1 baseline) and
      exp03's own step-0 MPC, which is *detuned* (Q0=3e-2) and therefore slower.
  (b) Validation score, plotted as a DELTA from each stage's step-0 value --
      absolute scores are NOT comparable across stages (three different reward
      presets: progress ~ +10.7, hybrid ~ -25, lap_time ~ +93), so only the
      change with training steps is meaningful on shared axes.
  (c) Training episode return, same delta convention (train_log ``r``).
  (d) Training episode length (train_log ``l``), in steps.
  (e) Critic value estimate ``q`` (loss_log) -- the diagnostic: q sinking
      monotonically means the critic learned the entropy cost, not the reward.
  (f) exp01 vs exp03 end-of-run lap time per stage -- isolates the effect of
      the three exp03 parameter changes.

Colour: the six stages use validated categorical slots (all-pairs CVD checked).
Because the worst pair sits in the 6-8 dE floor band, every series also carries
secondary encoding -- a distinct marker, a line style keyed to plant mismatch
(solid = nominal plant, dashed = mismatched), and a direct end label.

Usage
-----
    python scripts/race_car/exp03_curriculum_overview.py
    python scripts/race_car/exp03_curriculum_overview.py --out /path/fig.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DT = 0.02  # env step, seconds -- episode length x DT = lap time

EXP03_ROOT = Path("output/exp03_sac_fop")
EXP01_ROOT = Path("output/exp01_sac_fop")
# Two pure-MPC baselines, and the difference matters:
#   exp02_mpc_baseline        -- ORIGINAL weights (Q0=1e-1). The honest 6.54 s bar,
#                                but a controller exp03's learnable box cannot reach.
#   exp02_mpc_reshaped_reward -- rerun with exp03's OWN code state (Q0=3e-2, +/-50%
#                                box; verified in its stage1/git.txt). This is the
#                                apples-to-apples baseline for exp03: same plant,
#                                same seed, same weights, learning switched off.
EXP02_ROOT = Path("output/exp02_mpc_baseline")
EXP02_RESHAPED_ROOT = Path("output/exp02_mpc_reshaped_reward")

STAGES = (1, 2, 3, 4, 5, 6)

# Validated 6-slot categorical subset (all-pairs, light surface): blue, green,
# yellow, aqua, violet, red. Worst all-pairs CVD dE 6.9 -> secondary encoding
# is mandatory, not optional; see module docstring.
STAGE_COLOR = {
    1: "#2a78d6",
    2: "#008300",
    3: "#eda100",
    4: "#1baf7a",
    5: "#4a3aa7",
    6: "#e34948",
}
STAGE_MARKER = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v", 6: "P"}
# Stages 4-6 run a mismatched plant; the line style carries that grouping.
STAGE_STYLE = {1: "-", 2: "-", 3: "-", 4: "--", 5: "--", 6: "--"}
STAGE_LABEL = {
    1: "S1 progress",
    2: "S2 hybrid",
    3: "S3 lap-time",
    4: "S4 mismatch",
    5: "S5 randomized",
    6: "S6 + jitter",
}

INK = "#0b0b0b"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def read_csv(path: Path) -> dict[str, list[float]]:
    """Read a leap_c log CSV into column-name -> list-of-float."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def load_runs(root: Path) -> dict[int, dict[str, dict[str, list[float]]]]:
    """Load val/train/loss logs for every stage directory under ``root``."""
    runs: dict[int, dict[str, dict[str, list[float]]]] = {}
    for st in STAGES:
        d = root / f"stage{st}"
        if not d.is_dir():
            continue
        logs = {}
        for name in ("val_log", "train_log", "loss_log"):
            f = d / f"{name}.csv"
            if f.is_file():
                logs[name] = read_csv(f)
        if logs:
            runs[st] = logs
    return runs


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=9, color=INK_MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_MUTED)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=INK_MUTED, labelsize=8.5)


def plot_series(ax, x, y, st: int, label_end: bool = True, label_dy: float = 0.0) -> None:
    """One stage's line, with the mandated secondary encoding."""
    ax.plot(
        x,
        y,
        color=STAGE_COLOR[st],
        linestyle=STAGE_STYLE[st],
        marker=STAGE_MARKER[st],
        markersize=4.5,
        linewidth=2.0,
        markeredgecolor=SURFACE,
        markeredgewidth=0.8,
        label=STAGE_LABEL[st],
        zorder=3,
    )
    if label_end and len(x):
        ax.annotate(
            f"S{st}",
            xy=(x[-1], y[-1]),
            xytext=(4, label_dy),
            textcoords="offset points",
            fontsize=7.5,
            color=STAGE_COLOR[st],
            va="center",
            fontweight="bold",
            zorder=4,
        )


def delta_from_first(vals: list[float]) -> list[float]:
    return [v - vals[0] for v in vals]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=EXP03_ROOT)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    exp03 = load_runs(args.root)
    if not exp03:
        raise SystemExit(f"no stage data under {args.root}")
    exp01 = load_runs(EXP01_ROOT)
    exp02 = load_runs(EXP02_ROOT)
    exp02r = load_runs(EXP02_RESHAPED_ROOT)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), facecolor=SURFACE)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.ravel():
        ax.set_facecolor(SURFACE)

    # ---- (a) validation lap time ------------------------------------------
    ax = axes[0, 0]
    # Several stages finish on the identical lap time (S1/S2 both 6.96, S4/S6
    # both 7.30); stagger those end labels so they do not overprint.
    seen: dict[float, int] = {}
    for st, logs in exp03.items():
        v = logs.get("val_log")
        if not v:
            continue
        laps = [n * DT for n in v["length"]]
        k = round(laps[-1], 3)
        dy = 6.0 * seen.get(k, 0)
        seen[k] = seen.get(k, 0) + 1
        plot_series(ax, v["timestamp"], laps, st, label_dy=dy)
    if 1 in exp02:
        base = exp02[1]["val_log"]["length"][0] * DT
        ax.axhline(base, color=INK_MUTED, linestyle=":", linewidth=1.6, zorder=1)
        ax.annotate(
            f"exp02 pure MPC (honest $Q_0$=0.1): {base:.2f} s",
            xy=(0.015, base),
            xycoords=("axes fraction", "data"),
            xytext=(0, 6),
            textcoords="offset points",
            fontsize=7.5,
            color=INK_MUTED,
        )
        ax.set_ylim(base - 0.10, None)
    style_axes(
        ax,
        "(a) Validation lap time — every stage ends SLOWER than it started",
        "environment steps",
        "lap time (s)",
    )
    ax.set_xlim(-900, 22600)  # room for the direct end labels before the right spine
    sec = ax.secondary_yaxis("right", functions=(lambda s: s / DT, lambda n: n * DT))
    sec.set_ylabel("episode length (steps)", fontsize=9, color=INK_MUTED)
    sec.tick_params(colors=INK_MUTED, labelsize=8.5)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")

    # ---- (b) validation score (delta) --------------------------------------
    ax = axes[0, 1]
    for st, logs in exp03.items():
        v = logs.get("val_log")
        if not v:
            continue
        plot_series(ax, v["timestamp"], delta_from_first(v["score"]), st)
    ax.axhline(0.0, color="#c3c2b7", linewidth=1.2, zorder=1)
    ax.set_xlim(-900, 22600)
    style_axes(
        ax,
        "(b) Validation score, Δ from step 0\n(absolute scores differ per reward preset — see note)",
        "environment steps",
        "Δ score vs. step 0",
    )

    # ---- (c) training episode return (delta) -------------------------------
    ax = axes[0, 2]
    for st, logs in exp03.items():
        t = logs.get("train_log")
        if not t:
            continue
        plot_series(ax, t["timestamp"], delta_from_first(t["r"]), st, label_end=False)
    ax.axhline(0.0, color="#c3c2b7", linewidth=1.2, zorder=1)
    style_axes(
        ax,
        "(c) Training episode return, Δ from first log",
        "environment steps",
        "Δ episode return",
    )

    # ---- (d) training episode length ---------------------------------------
    ax = axes[1, 0]
    for st, logs in exp03.items():
        t = logs.get("train_log")
        if not t:
            continue
        plot_series(ax, t["timestamp"], t["l"], st, label_end=False)
    style_axes(
        ax,
        "(d) Training episode length (rollout, with exploration noise)",
        "environment steps",
        "episode length (steps)",
    )

    # ---- (e) critic value ---------------------------------------------------
    ax = axes[1, 1]
    for st, logs in exp03.items():
        ll = logs.get("loss_log")
        if not ll:
            continue
        plot_series(ax, ll["timestamp"], ll["q"], st, label_end=False)
    ax.axhline(0.0, color="#c3c2b7", linewidth=1.2, zorder=1)
    style_axes(
        ax,
        "(e) Critic value $q$ — falls in every stage\n(entropy cost dominates the reward)",
        "environment steps",
        "critic $q$",
    )

    # ---- (f) exp01 vs exp03 end lap time ------------------------------------
    ax = axes[1, 2]
    sts = [s for s in STAGES if s in exp03]
    width = 0.38
    xs = list(range(len(sts)))
    e01 = [
        exp01[s]["val_log"]["length"][-1] * DT if s in exp01 else float("nan") for s in sts
    ]
    e03 = [exp03[s]["val_log"]["length"][-1] * DT for s in sts]
    # exp02 rerun on exp03's own code state -- the fair "learning off" control.
    e02r = [
        exp02r[s]["val_log"]["length"][0] * DT if s in exp02r else float("nan") for s in sts
    ]
    # Dumbbell, not bars: the effect is ~0.2 s on a ~7 s value, which a
    # zero-baseline bar pair renders invisible. Position encoding legitimises
    # the truncated axis that makes the gap readable. The stem spans the
    # like-for-like pair (same-code MPC -> RL); exp01 rides along as context.
    for x, m, b in zip(xs, e02r, e03):
        ax.plot([x, x], [m, b], color="#c3c2b7", linewidth=2.4, zorder=2, solid_capstyle="round")
        ax.annotate(
            f"+{b - m:.2f}",
            xy=(x, (m + b) / 2),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=8,
            color="#e34948",
            va="center",
            fontweight="bold",
        )
    ax.scatter(xs, e01, s=55, color="#c3c2b7", zorder=3, edgecolor=SURFACE, linewidth=1.2,
               marker="s", label="exp01 RL (original $Q_0$=0.1 code)")
    ax.scatter(xs, e02r, s=70, color="#898781", zorder=3, edgecolor=SURFACE, linewidth=1.2,
               label="exp02-reshaped: pure MPC on exp03's code")
    ax.scatter(xs, e03, s=70, color="#2a78d6", zorder=3, edgecolor=SURFACE, linewidth=1.2,
               marker="D", label="exp03 MPC+RL @20k")
    for x, m, b in zip(xs, e02r, e03):
        ax.annotate(f"{m:.2f}", xy=(x, m), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK_MUTED)
        ax.annotate(f"{b:.2f}", xy=(x, b), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=7.5, color="#2a78d6", fontweight="bold")
    if 1 in exp02:
        base = exp02[1]["val_log"]["length"][0] * DT
        ax.axhline(base, color=INK_MUTED, linestyle=":", linewidth=1.4, zorder=1)
        ax.annotate(
            f"honest MPC {base:.2f} s — outside exp03's box",
            xy=(0.02, base), xycoords=("axes fraction", "data"),
            xytext=(0, -12), textcoords="offset points", fontsize=7.5, color=INK_MUTED,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([f"S{s}" for s in sts])
    finite = [v for v in e01 + e02r + e03 if v == v]
    ax.set_ylim(min(finite) - 0.26, max(finite) + 0.42)
    ax.set_xlim(-0.5, len(sts) - 0.4)
    style_axes(
        ax,
        "(f) Like-for-like: pure MPC vs MPC+RL on identical code\n(RL loses in all six; gap grows with stage difficulty)",
        "curriculum stage",
        "lap time (s)",
    )
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", scatterpoints=1)

    fig.suptitle(
        "exp03 SAC-FOP curriculum on race_car — 20 000 steps/stage, six stages",
        fontsize=14,
        color=INK,
        x=0.008,
        ha="left",
        y=0.985,
    )
    fig.text(
        0.008,
        0.955,
        "Solid = nominal plant (S1-S3) · dashed = plant/model mismatch (S4-S6).  "
        "Panels (b)/(c) show Δ because S1 uses the progress reward (~+10.7), "
        "S2/S4/S5/S6 the reshaped hybrid (~-25) and S3 lap-time (~+93) — "
        "absolute values are not comparable across stages.",
        fontsize=8.5,
        color=INK_MUTED,
        ha="left",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = args.out or (args.root / "exp03_curriculum_overview.png")
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(f"wrote {out}")

    # ---- companion numbers --------------------------------------------------
    lines = ["===== exp03 curriculum overview =====", ""]
    lines.append(
        f"{'stage':<6}{'lap@0':>9}{'lap@20k':>10}{'delta':>9}{'best':>9}"
        f"{'MPC(same)':>11}{'RL-MPC':>9}{'exp01@20k':>11}"
    )
    for s in sts:
        v = exp03[s]["val_log"]
        laps = [n * DT for n in v["length"]]
        e1 = exp01[s]["val_log"]["length"][-1] * DT if s in exp01 else float("nan")
        m = exp02r[s]["val_log"]["length"][0] * DT if s in exp02r else float("nan")
        lines.append(
            f"S{s:<5}{laps[0]:>9.3f}{laps[-1]:>10.3f}{laps[-1] - laps[0]:>+9.3f}"
            f"{min(laps):>9.3f}{m:>11.3f}{laps[-1] - m:>+9.3f}{e1:>11.3f}"
        )
    lines += [
        "",
        "MPC(same) = output/exp02_mpc_reshaped_reward -- pure MPC rerun on exp03's",
        "  own code state (Q0=3e-2, +/-50% box), deterministic, learning off.",
        "  This is the fair control. The ORIGINAL-code MPC (exp02_mpc_baseline)",
        "  laps 6.540 s, but sits outside exp03's learnable box -- unreachable.",
    ]
    lines += ["", "critic q (first -> last logged):"]
    for s in sts:
        q = exp03[s]["loss_log"]["q"]
        lines.append(f"  S{s}: {q[0]:+.3f} -> {q[-1]:+.3f}   ({q[-1] - q[0]:+.3f})")
    txt = args.root / "exp03_curriculum_overview.txt"
    txt.write_text("\n".join(lines) + "\n")
    print(f"wrote {txt}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
