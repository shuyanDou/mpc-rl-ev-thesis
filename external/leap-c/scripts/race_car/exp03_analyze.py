"""exp03_analyze.py -- per-stage (and cross-stage) analysis for exp03 SAC-FOP runs.

Reads a stage output directory (``output/exp03_sac_fop/stage{N}/``) and writes:
  * ``stage{N}_analysis.png``  -- 2x2 diagnostic figure
  * ``stage{N}_summary.txt``   -- text summary (also printed to stdout)

Figure panels:
  1. Lap time (= episode length * dt) vs training step; completed laps vs DNF.
  2. Lateral offset |n| (max & mean) vs step, with track-edge reference lines.
  3. Speed v (max & mean) vs step.
  4. Training losses q_loss / pi_loss vs step.

``--summary`` builds ``summary_exp03.png`` comparing start-vs-end lap time,
end |n|max and end mean-v across all completed stages.

The per-stage validation data comes from the ``--with-val`` channels that
``exp03_sac_fop.py`` writes by default (val_log.csv + val_log_step*.npz).

Usage
-----
    python scripts/race_car/exp03_analyze.py --stage 1
    python scripts/race_car/exp03_analyze.py --summary
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless; no display / no LaTeX needed for these figures
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

N_MAX = 0.12   # track half-width (m)
N_EDGE = 0.17  # off-track truncation threshold (n_max + violation margin)

DEFAULT_ROOT = Path("output/exp03_sac_fop")


# --------------------------------------------------------------------------- IO
def _read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _load_val_summary(stage_dir: Path) -> list[dict]:
    p = stage_dir / "val_log.csv"
    if not p.exists():
        return []
    out = []
    for r in _read_csv(p):
        out.append(
            dict(
                step=int(float(r["timestamp"])),
                score=float(r["score"]),
                length=float(r["length"]),
                terminated=float(r["terminated"]),
                truncated=float(r["truncated"]),
                violation=float(r.get("violation", 0.0) or 0.0),
            )
        )
    out.sort(key=lambda d: d["step"])
    return out


def _load_traj_metrics(stage_dir: Path) -> tuple[dict[int, dict], float]:
    """Per-checkpoint trajectory metrics from val_log_step*.npz. Returns (metrics, dt)."""
    metrics: dict[int, dict] = {}
    dt = 0.02
    files = sorted(
        glob.glob(str(stage_dir / "val_log_step*.npz")),
        key=lambda s: int(re.search(r"step(\d+)", s).group(1)),
    )
    for f in files:
        step = int(re.search(r"step(\d+)", f).group(1))
        z = np.load(f, allow_pickle=True)
        n = np.asarray(z["n"], dtype=float)
        v = np.asarray(z["v"], dtype=float)
        s = np.asarray(z["s"], dtype=float)
        metrics[step] = dict(
            max_abs_n=float(np.max(np.abs(n))),
            mean_abs_n=float(np.mean(np.abs(n))),
            max_v=float(np.max(v)),
            mean_v=float(np.mean(v)),
            steps=int(n.shape[0]),
            final_s=float(s[-1]),
        )
        j = Path(f.replace(".npz", ".json"))
        if j.exists():
            try:
                dt = float(json.load(open(j))["header"]["delta_t_s"])
            except Exception:
                pass
    return metrics, dt


def _load_losses(stage_dir: Path) -> dict[str, np.ndarray]:
    p = stage_dir / "loss_log.csv"
    if not p.exists():
        return {}
    rows = _read_csv(p)

    def col(name):
        return np.array([float(r[name]) for r in rows if r.get(name) not in (None, "")])

    return dict(
        step=col("timestamp"),
        q_loss=col("q_loss"),
        pi_loss=col("pi_loss"),
    )


# ---------------------------------------------------------------------- helpers
def _completed(v: dict) -> bool:
    """A validation lap is complete iff it terminated (lap done) and did not truncate."""
    return v["terminated"] >= 0.5 and v["truncated"] < 0.5


# ------------------------------------------------------------------- per-stage
def analyze_stage(stage: int, root: Path, outdir: Path | None = None) -> dict | None:
    stage_dir = root / f"stage{stage}"
    if not stage_dir.exists():
        print(f"[analyze] stage {stage}: {stage_dir} does not exist, skipping.")
        return None
    outdir = outdir or stage_dir

    vs = _load_val_summary(stage_dir)
    traj, dt = _load_traj_metrics(stage_dir)
    losses = _load_losses(stage_dir)

    if not vs:
        print(f"[analyze] stage {stage}: no val_log.csv yet, skipping.")
        return None

    steps = np.array([v["step"] for v in vs])
    lap_time = np.array([v["length"] * dt for v in vs])
    done = np.array([_completed(v) for v in vs])

    tsteps = np.array(sorted(traj))
    max_n = np.array([traj[s]["max_abs_n"] for s in tsteps]) if len(tsteps) else np.array([])
    mean_n = np.array([traj[s]["mean_abs_n"] for s in tsteps]) if len(tsteps) else np.array([])
    max_v = np.array([traj[s]["max_v"] for s in tsteps]) if len(tsteps) else np.array([])
    mean_v = np.array([traj[s]["mean_v"] for s in tsteps]) if len(tsteps) else np.array([])

    # ---- figure ----
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"exp03 stage {stage} -- SAC-FOP validation diagnostics", fontweight="bold")

    a = ax[0, 0]
    a.plot(steps, lap_time, "-", color="#4C72B0", zorder=1)
    if done.any():
        a.scatter(steps[done], lap_time[done], color="#2A9D3A", s=45, zorder=3, label="completed lap")
    if (~done).any():
        a.scatter(steps[~done], lap_time[~done], color="#C44E52", marker="x", s=60, zorder=3, label="DNF (truncated)")
    a.set(xlabel="training step", ylabel="lap time = length x dt  (s)", title="Lap time vs training")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)

    a = ax[0, 1]
    if len(tsteps):
        a.plot(tsteps, max_n, "o-", color="#C44E52", label="max |n|")
        a.plot(tsteps, mean_n, "o-", color="#DD8452", label="mean |n|")
    a.axhline(N_MAX, ls="--", color="gray", lw=1, label=f"track edge n_max={N_MAX}")
    a.axhline(N_EDGE, ls=":", color="black", lw=1, label=f"off-track {N_EDGE}")
    a.set(xlabel="training step", ylabel="|n|  (m)", title="Lateral offset vs training")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)

    a = ax[1, 0]
    if len(tsteps):
        a.plot(tsteps, max_v, "o-", color="#4C72B0", label="max v")
        a.plot(tsteps, mean_v, "o-", color="#55A868", label="mean v")
    a.set(xlabel="training step", ylabel="v  (m/s)", title="Speed vs training")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)

    a = ax[1, 1]
    if losses:
        a.plot(losses["step"], losses["q_loss"], color="#8172B3", lw=1, label="q_loss")
        a.set(xlabel="training step", ylabel="q_loss", title="Training losses")
        a.grid(alpha=0.3)
        a2 = a.twinx()
        a2.plot(losses["step"], losses["pi_loss"], color="#CCB974", lw=1, label="pi_loss")
        a2.set_ylabel("pi_loss")
        l1, lab1 = a.get_legend_handles_labels()
        l2, lab2 = a2.get_legend_handles_labels()
        a.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="upper right")
    else:
        a.text(0.5, 0.5, "no loss_log.csv", ha="center", va="center")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    png = outdir / f"stage{stage}_analysis.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    # ---- text summary ----
    first, last = vs[0], vs[-1]
    lt0, ltN = first["length"] * dt, last["length"] * dt
    completed_mask = done
    best_lt = float(np.min(lap_time[completed_mask])) if completed_mask.any() else float("nan")
    lines = []
    lines.append(f"===== exp03 stage {stage} summary =====")
    lines.append(f"validations logged: {len(vs)}  (steps {steps.min()}..{steps.max()}), dt={dt}")
    lines.append(f"start lap (step {first['step']}): {lt0:.3f} s  {'DONE' if _completed(first) else 'DNF'}")
    lines.append(f"end   lap (step {last['step']}): {ltN:.3f} s  {'DONE' if _completed(last) else 'DNF'}")
    lines.append(f"delta lap time (end - start): {ltN - lt0:+.3f} s   ({'faster' if ltN < lt0 else 'slower/equal'})")
    lines.append(f"best completed lap: {best_lt:.3f} s" if completed_mask.any() else "best completed lap: -- (none completed)")
    n_dnf = int((~done).sum())
    lines.append(f"DNF validations: {n_dnf}/{len(vs)}")
    if len(tsteps):
        lines.append(f"end max|n|={max_n[-1]:.4f} m (edge {N_EDGE}), end mean v={mean_v[-1]:.3f} m/s, end max v={max_v[-1]:.3f} m/s")
    lines.append("per-checkpoint:")
    for v in vs:
        m = traj.get(v["step"], {})
        extra = f"  max|n|={m.get('max_abs_n', float('nan')):.4f}  meanV={m.get('mean_v', float('nan')):.3f}" if m else ""
        lines.append(f"  step {v['step']:>6}: lap={v['length'] * dt:.3f}s  {'DONE' if _completed(v) else 'DNF '}{extra}")
    text = "\n".join(lines)
    (outdir / f"stage{stage}_summary.txt").write_text(text + "\n")
    print(text)
    print(f"[analyze] stage {stage}: wrote {png} and stage{stage}_summary.txt")

    return dict(stage=stage, lt0=lt0, ltN=ltN, best_lt=best_lt,
                end_max_n=float(max_n[-1]) if len(tsteps) else float("nan"),
                end_mean_v=float(mean_v[-1]) if len(tsteps) else float("nan"),
                completed_end=_completed(last))


# ---------------------------------------------------------------- cross-stage
def make_summary(root: Path, stages=range(1, 7)) -> None:
    rows = []
    for s in stages:
        r = analyze_stage(s, root)  # regenerates per-stage figs too; cheap
        if r:
            rows.append(r)
    if not rows:
        print("[analyze] no stages to summarize.")
        return

    st = [r["stage"] for r in rows]
    lt0 = [r["lt0"] for r in rows]
    ltN = [r["ltN"] for r in rows]
    endn = [r["end_max_n"] for r in rows]
    endv = [r["end_mean_v"] for r in rows]
    x = np.arange(len(st))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("exp03 -- cross-stage summary (start vs end)", fontweight="bold")

    w = 0.38
    ax[0].bar(x - w / 2, lt0, w, label="start (step 0)", color="#B0B0B0")
    ax[0].bar(x + w / 2, ltN, w, label="end (final)", color="#4C72B0")
    ax[0].set(xticks=x, xlabel="stage", ylabel="lap time (s)", title="Lap time: start vs end")
    ax[0].set_xticklabels(st)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    ax[1].bar(x, endn, color="#C44E52")
    ax[1].axhline(N_EDGE, ls=":", color="black", lw=1, label=f"off-track {N_EDGE}")
    ax[1].axhline(N_MAX, ls="--", color="gray", lw=1, label=f"n_max {N_MAX}")
    ax[1].set(xticks=x, xlabel="stage", ylabel="end max|n| (m)", title="End lateral offset")
    ax[1].set_xticklabels(st)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis="y")

    ax[2].bar(x, endv, color="#55A868")
    ax[2].set(xticks=x, xlabel="stage", ylabel="end mean v (m/s)", title="End mean speed")
    ax[2].set_xticklabels(st)
    ax[2].grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    png = root / "summary_exp03.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)
    print(f"[analyze] wrote cross-stage {png}")


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze exp03 SAC-FOP stage results.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage", type=int, help="Analyze a single stage.")
    g.add_argument("--summary", action="store_true", help="Cross-stage summary (all stages).")
    p.add_argument("--outdir", type=Path, default=None, help="Override output dir for the figure/text.")
    args = p.parse_args()

    if args.summary:
        make_summary(args.root)
    else:
        analyze_stage(args.stage, args.root, args.outdir)


if __name__ == "__main__":
    main()
