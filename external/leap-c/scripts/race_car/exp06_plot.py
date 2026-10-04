"""exp06_plot.py -- figures for the exp06 MPC+RL vs pure-MPC comparison.

Two figures, written next to the run directories:

  exp06_lap_time.png   -- THE headline. Lap time vs training step, one panel per stage
                          (small multiples, single y-axis each), both runs overlaid, with
                          each stage's pure-MPC baseline as a reference line. This is the
                          figure that does or does not support "MPC+RL beats MPC".

  exp06_diagnostics.png -- why. Critic q and alpha per stage. exp05's model says the
                          critic's effective horizon is (gradient updates) * tau; run 1
                          (0.03 of the horizon gamma needs) and run 2 (1.0) are a
                          controlled test of it, so q's trajectory is the thing to read.

Design notes (deliberate, not defaults):
  - Small multiples rather than one crowded axes, and NEVER a second y-axis: lap time and
    critic q have unrelated scales, so they get separate figures instead of twin axes.
  - Only CLEAN laps are plotted (terminated & no violation & no reversing). Dropped
    validations are marked with a tick along the bottom rule so they stay visible rather
    than silently vanishing -- exp05's top-scoring lap was a reverse-driven one.
  - Step 0 is drawn hollow: it is the UNTRAINED actor's random Q[0] draw, not an RL result.
  - Series colors are CVD-validated (blue/orange, worst-adjacent dE 24.7 protan). Text stays
    in ink colors so identity never rests on color alone; each run is also direct-labeled.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DT = 0.02
DEFAULT_ROOT = Path("output/exp06_sac_fop_less_learnable_param")
EXP02_ROOT = Path("output/exp02_mpc_baseline")
MPC_BEST_FIXED_S = 6.44  # exp04 best FIXED Q[0]=0.134, nominal plant only

# CVD-validated categorical pair (validate_palette.js, light surface: all checks PASS).
C_RUN = {"run20k_g0.995_tau0.005": "#2a78d6", "run40k_g0.98_tau0.02": "#eb6834"}
C_FALLBACK = ["#2a78d6", "#eb6834", "#008300", "#e87ba4"]
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8880"
GRID = "#e3e2dd"

STAGE_NOTE = {
    1: "wiring only: speed-invariant reward",
    2: "claim stage",
    3: "control: expected to fail",
    4: "claim stage (plant mismatch)",
}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def mpc_baseline(stage: int) -> float | None:
    rows = read_csv(EXP02_ROOT / f"stage{stage}" / "val_log.csv")
    clean = [r for r in rows if float(r["terminated"]) == 1.0 and float(r["violation"]) == 0.0]
    return float(clean[-1]["length"]) * DT if clean else None


def split_laps(rows: list[dict]) -> tuple[list[tuple[int, float]], list[int]]:
    """Return (clean (step, lap_s), steps_of_dropped_validations)."""
    clean, dropped = [], []
    for r in rows:
        step = int(float(r["timestamp"]))
        ok = (
            float(r["terminated"]) == 1.0
            and float(r["violation"]) == 0.0
            and float(r.get("reversing") or 0.0) == 0.0
        )
        (clean if ok else dropped).append((step, float(r["length"]) * DT) if ok else step)
    return clean, dropped


def series(root: Path, run: str, stage: int, name: str) -> tuple[list[int], list[float]]:
    rows = read_csv(root / run / f"stage{stage}" / "loss_log.csv")
    xs = [int(float(r["timestamp"])) for r in rows if r.get(name)]
    ys = [float(r[name]) for r in rows if r.get(name)]
    return xs, ys


def converged_q(root: Path, run: str, stage: int) -> float | None:
    """Estimate the critic's converged value: (per-step reward) / (1 - gamma).

    gamma is read from the run's own directory name so the estimate always matches the
    config that produced the log, rather than a constant that silently goes stale.
    """
    rows = read_csv(root / run / f"stage{stage}" / "train_log.csv")
    if not rows:
        return None
    tail = rows[-10:]
    rps = sum(float(r["r"]) / float(r["l"]) for r in tail) / len(tail)
    try:
        gamma = float(run.split("_g")[1].split("_")[0])
    except (IndexError, ValueError):
        return None
    return rps / (1.0 - gamma)


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)


def color_for(run: str, i: int) -> str:
    return C_RUN.get(run, C_FALLBACK[i % len(C_FALLBACK)])


def grid_for(n: int) -> tuple[int, int]:
    """Rows/cols sized to the stages that actually ran, so no blank axes are drawn."""
    if n <= 3:
        return 1, n
    return 2, (n + 1) // 2


def plot_lap_time(root: Path, runs: list[str], stages: list[int], out: Path) -> None:
    nrow, ncol = grid_for(len(stages))
    # Floor the width: at one panel the natural 5.5in is narrower than the title, which
    # then renders clipped at both ends.
    width = max(5.5 * ncol, 9.0)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(width, 4.2 * nrow), sharex=False, squeeze=False
    )
    fig.patch.set_facecolor("#fcfcfb")
    for extra in axes.ravel()[len(stages):]:
        extra.set_visible(False)

    for ax, stage in zip(axes.ravel(), stages):
        ax.set_facecolor("#fcfcfb")
        style(ax)
        base = mpc_baseline(stage)

        if base is not None:
            ax.axhline(base, color=INK, linewidth=1.6, linestyle="--", zorder=3)
            ax.annotate(
                f"pure MPC  {base:.2f} s",
                xy=(0.985, base),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="bottom",
                fontsize=8,
                color=INK,
                weight="bold",
            )
        # exp04's best FIXED Q[0] applies to the nominal plant only (stages 1-3).
        if stage != 4:
            ax.axhline(MPC_BEST_FIXED_S, color=INK_MUTED, linewidth=1.2, linestyle=":", zorder=3)
            ax.annotate(
                f"best fixed Q[0]  {MPC_BEST_FIXED_S:.2f} s",
                xy=(0.985, MPC_BEST_FIXED_S),
                xycoords=("axes fraction", "data"),
                ha="right",
                va="top",
                fontsize=7.5,
                color=INK_MUTED,
            )

        any_data = False
        for i, run in enumerate(runs):
            rows = read_csv(root / run / f"stage{stage}" / "val_log.csv")
            if not rows:
                continue
            any_data = True
            c = color_for(run, i)
            clean, dropped = split_laps(rows)
            if clean:
                xs = [s for s, _ in clean]
                ys = [t for _, t in clean]
                ax.plot(xs, ys, color=c, linewidth=2.0, zorder=5, solid_capstyle="round")
                # Trained points filled; step 0 hollow (untrained -> not an RL result).
                tr = [(s, t) for s, t in clean if s > 0]
                if tr:
                    ax.scatter(
                        [s for s, _ in tr], [t for _, t in tr], s=26, color=c, zorder=6,
                        edgecolors="#fcfcfb", linewidths=1.2,
                    )
                z = [(s, t) for s, t in clean if s == 0]
                if z:
                    ax.scatter(
                        [s for s, _ in z], [t for _, t in z], s=34, facecolors="#fcfcfb",
                        edgecolors=c, linewidths=1.8, zorder=6,
                    )
                    # Offset upward: step 0 is often the fastest lap of a run, so it sits at
                    # the bottom of the y-range where a downward label collides with the ticks.
                    ax.annotate(
                        "step 0 = untrained",
                        xy=(z[0][0], z[0][1]),
                        xytext=(8, 7),
                        textcoords="offset points",
                        fontsize=7,
                        color=INK_MUTED,
                    )
                if tr:
                    bs, bl = min(tr, key=lambda t: t[1])
                    ax.annotate(
                        f"{bl:.3f} s",
                        xy=(bs, bl),
                        xytext=(0, 9),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color=INK,
                        weight="bold",
                    )
            for s in dropped:
                ax.annotate(
                    "",
                    xy=(s, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, 12),
                    textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=c, linewidth=2.2),
                )
                ax.annotate(
                    "DNF",
                    xy=(s, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, 15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=c,
                    weight="bold",
                )
            # The axis autoscales to the CLEAN laps only, so a dropped validation at the
            # end of the run falls outside the view and its marker silently vanishes --
            # i.e. the plot would hide exactly the failure it is meant to show.
            all_steps = [s for s, _ in clean] + list(dropped)
            if all_steps:
                lo, hi = min(all_steps), max(all_steps)
                pad = max((hi - lo) * 0.06, 250)
                cur = ax.get_xlim()
                ax.set_xlim(min(cur[0], lo - pad), max(cur[1], hi + pad))

        note = STAGE_NOTE.get(stage, "")
        ax.set_title(f"Stage {stage}", fontsize=11, color=INK, weight="bold", loc="left", pad=14)
        ax.annotate(
            note, xy=(0, 1.015), xycoords="axes fraction", fontsize=8, color=INK_MUTED, va="bottom"
        )
        ax.set_xlabel("training step", fontsize=9, color=INK_2)
        ax.set_ylabel("lap time [s]", fontsize=9, color=INK_2)
        if not any_data:
            # Bottom-left with an opaque box: centring it collided with the baseline labels,
            # which sit mid-axes on their own data values.
            ax.annotate(
                "not run yet",
                xy=(0.03, 0.06),
                xycoords="axes fraction",
                ha="left",
                fontsize=9,
                color=INK_MUTED,
                bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=2),
            )
        else:
            # A stage with a single validation (step 0 only) gives matplotlib a zero-width
            # x-range and a nonsense axis like -0.04..0.04. Pin it to the planned schedule.
            xmin, xmax = ax.get_xlim()
            if xmax - xmin < 1.0:
                ax.set_xlim(-500, 2000)

    handles = [
        plt.Line2D([], [], color=color_for(r, i), linewidth=2.0, label=r)
        for i, r in enumerate(runs)
    ]
    handles += [
        plt.Line2D([], [], color=INK, linewidth=1.6, linestyle="--", label="pure MPC (exp02)"),
        plt.Line2D([], [], color=INK_MUTED, linewidth=1.2, linestyle=":", label="best fixed Q[0] (exp04)"),
        plt.Line2D([], [], color=INK_MUTED, linewidth=1.8, label="| = dropped (DNF/off-track/reverse)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
        labelcolor=INK_2, bbox_to_anchor=(0.5, -0.005),
    )
    # Title and subtitle as ONE suptitle: laying them out at fixed figure fractions made
    # them overlap whenever the grid was a single short row.
    fig.suptitle(
        "exp06 — lap time vs pure MPC, with Q[0] as the only learnable weight\n"
        "below the dashed line = MPC+RL faster than MPC",
        fontsize=12.5, color=INK, weight="bold", x=0.5, y=0.995, va="top", linespacing=1.7,
    )
    top = 0.86 if nrow == 1 else 0.90
    fig.tight_layout(rect=[0, 0.09 if nrow == 1 else 0.05, 1, top])
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def plot_diagnostics(root: Path, runs: list[str], stages: list[int], out: Path) -> None:
    fig, axes = plt.subplots(2, len(stages), figsize=(3.1 * len(stages), 6.2), squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")

    for col, stage in enumerate(stages):
        for row, (field, label) in enumerate([("q", "critic q"), ("alpha", "alpha")]):
            ax = axes[row][col]
            ax.set_facecolor("#fcfcfb")
            style(ax)
            for i, run in enumerate(runs):
                xs, ys = series(root, run, stage, field)
                if xs:
                    ax.plot(xs, ys, color=color_for(run, i), linewidth=1.8)
                if field == "q" and ys:
                    # The estimated converged value is ~50x the plotted range, so drawing it
                    # as a reference line would flatten the curve to nothing. State it instead.
                    qc = converged_q(root, run, stage)
                    if qc:
                        ax.annotate(
                            f"{100 * ys[-1] / qc:.1f}% of est. converged ({qc:.0f})",
                            xy=(0.04, 0.93),
                            xycoords="axes fraction",
                            fontsize=7.5,
                            color=color_for(run, i),
                            weight="bold",
                            va="top",
                        )
            if field == "alpha":
                # exp05: alpha climbing past ~0.3 means the entropy cost is eating the reward.
                ax.axhline(0.3, color="#eb6834", linewidth=1.0, linestyle=":")
                ax.annotate(
                    "0.3 = entropy-runaway watch line",
                    xy=(0.03, 0.3), xycoords=("axes fraction", "data"),
                    fontsize=6.5, color=INK_MUTED, va="bottom",
                )
            if row == 0:
                ax.set_title(f"Stage {stage}", fontsize=10, color=INK, weight="bold")
            ax.set_ylabel(label, fontsize=9, color=INK_2)
            ax.set_xlabel("training step", fontsize=8, color=INK_2)

    handles = [
        plt.Line2D([], [], color=color_for(r, i), linewidth=1.8, label=r)
        for i, r in enumerate(runs)
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False,
        fontsize=8.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "exp06 diagnostics — critic convergence and entropy weight",
        fontsize=12, color=INK, weight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Figures for exp06.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4])
    args = p.parse_args()

    runs = sorted(d.name for d in args.root.iterdir() if d.is_dir() and d.name.startswith("run"))
    if not runs:
        print(f"No run directories under {args.root}")
        return

    plot_lap_time(args.root, runs, args.stages, args.root / "exp06_lap_time.png")
    plot_diagnostics(args.root, runs, args.stages, args.root / "exp06_diagnostics.png")


if __name__ == "__main__":
    main()
