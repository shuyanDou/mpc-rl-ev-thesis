"""exp05_analyze.py -- per-stage analysis for exp05 SAC-FOP runs, centred on the
critic-horizon question.

Reads a stage output directory (``output/exp05_sac_fop/stage{N}/``) and writes:
  * ``stage{N}_analysis.png``  -- 2x3 diagnostic figure
  * ``stage{N}_summary.txt``   -- text summary (also printed to stdout)

Unlike ``exp03_analyze.py`` this focuses on WHY the actor does or does not learn,
not just on what the lap time did. The extra panels exist because exp05's whole
premise is the ``horizon ~= (gradient updates) * tau`` diagnosis (see
``exp05_sac_fop.py`` docstring, change 3):

  1. Lap time vs step, against the two reference lines that decide the thesis
     claim: exp02 pure MPC (6.54 s) and exp04's best fixed Q[0] (6.44 s).
  2. Critic q vs step, against the predicted converged value and the k*tau model.
     THE headline panel: if q is still <20% of converged, nothing else matters.
  3. alpha and entropy vs step -- the term the reward has to out-muscle.
  4. Lateral offset |n| vs the track edge (0.12) and off-track line (0.17).
  5. Speed v vs step.
  6. q_loss / pi_loss vs step.

``--vs-control`` overlays the archived interrupted run
(``stage1_interrupted_g0.995_tau0.005/``), which shares reward/box/seed and
differs ONLY in gamma/tau -- i.e. a controlled test of the horizon fix. It writes
``stage{N}_vs_control.png``.

CAVEAT baked into the summary: for the stage-1 ``progress`` reward the score is
speed-INVARIANT (fixed 10.71 m track => score ~= 40*10.71 ~= 430 for any completed
lap; measured corr(lap, score) = +0.26 = noise). Lap time is the only honest metric
there, and ``ckpt_modus="best"`` is selecting on overshoot noise. Stages 2/4/5/6
have ``w_time=20`` so their score IS speed-sensitive.

Usage
-----
    python scripts/race_car/exp05_analyze.py --stage 1
    python scripts/race_car/exp05_analyze.py --stage 1 --vs-control
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_ROOT = Path("output/exp05_sac_fop")
CONTROL_DIR = "stage1_interrupted_g0.995_tau0.005"

# Reference lap times (see project memory / exp02 + exp04).
MPC_BASELINE_S = 6.54   # exp02 pure MPC, nominal plant, Q[0]=0.1
MPC_BEST_FIXED_S = 6.44  # exp04 best fixed Q[0]=0.134
TRACK_EDGE = 0.12
OFF_TRACK = 0.17

# Reward/entropy constants for the converged-q estimate (see exp05_sac_fop docstring).
DS_PER_STEP = 0.0327     # 10.71 m / ~327 steps
W_PROGRESS = {1: 40.0, 2: 40.0, 3: 0.0, 4: 40.0, 5: 40.0, 6: 40.0}
W_TIME = {1: 0.0, 2: 20.0, 3: 1.0, 4: 20.0, 5: 20.0, 6: 20.0}


def _read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _load_val(stage_dir: Path) -> list[dict]:
    p = stage_dir / "val_log.csv"
    if not p.exists():
        return []
    out = [
        dict(
            step=int(float(r["timestamp"])),
            score=float(r["score"]),
            length=float(r["length"]),
            terminated=float(r["terminated"]),
            truncated=float(r["truncated"]),
        )
        for r in _read_csv(p)
    ]
    out.sort(key=lambda d: d["step"])
    return out


def _load_traj(stage_dir: Path) -> tuple[dict[int, dict], float]:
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
        metrics[step] = dict(
            max_abs_n=float(np.max(np.abs(n))),
            mean_abs_n=float(np.mean(np.abs(n))),
            max_v=float(np.max(v)),
            mean_v=float(np.mean(v)),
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

    return {k: col(k) for k in ("q_loss", "pi_loss", "alpha", "q", "entropy")} | {
        "step": col("timestamp")
    }


def _cfg(stage_dir: Path) -> dict:
    """gamma/tau/update_freq/train_start from the run's own config.yaml (no yaml dep)."""
    out = {}
    p = stage_dir / "config.yaml"
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        m = re.match(r"^(gamma|tau|update_freq|train_steps|train_start|batch_size):\s*(\S+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def _converged_q(stage: int, losses: dict, cfg: dict) -> tuple[float, float]:
    """Rough converged batch-mean q, and the effective per-step reward.

    Effective per-step reward = r - alpha*log_p (the entropy bonus baked into the
    critic target, sac_fop.py:233-236). Averaged over an episode the discounted
    sum is r_eff * mean_k[(1-g^k)/(1-g)].
    """
    gamma = cfg.get("gamma", 0.98)
    alpha = float(np.mean(losses["alpha"][-20:])) if len(losses.get("alpha", [])) else 0.05
    ent = float(np.mean(losses["entropy"][-20:])) if len(losses.get("entropy", [])) else -10.4
    log_p = -ent
    r_step = W_PROGRESS.get(stage, 0.0) * DS_PER_STEP - W_TIME.get(stage, 0.0) * 0.02
    r_eff = r_step - alpha * log_p
    N = 330
    ks = np.arange(1, N + 1)
    mean_disc = float(np.mean((1 - gamma**ks) / (1 - gamma)))
    return r_eff * mean_disc, r_eff


def _fmt_lap(v: dict, dt: float) -> tuple[float, bool]:
    return v["length"] * dt, bool(v["terminated"] > 0.5 and v["truncated"] < 0.5)


def analyze(root: Path, stage: int, vs_control: bool) -> None:
    sd = root / f"stage{stage}"
    if not sd.exists():
        raise SystemExit(f"no such stage dir: {sd}")
    val = _load_val(sd)
    if not val:
        raise SystemExit(f"no val_log.csv rows in {sd}")
    traj, dt = _load_traj(sd)
    losses = _load_losses(sd)
    cfg = _cfg(sd)

    steps = np.array([v["step"] for v in val])
    laps = np.array([v["length"] * dt for v in val])
    done = np.array([_fmt_lap(v, dt)[1] for v in val])

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
    fig.suptitle(
        f"exp05 stage {stage} -- SAC-FOP (gamma={cfg.get('gamma', '?')}, tau={cfg.get('tau', '?')})",
        fontweight="bold",
    )

    # 1. lap time
    a = ax[0, 0]
    a.plot(steps, laps, "-", color="#4C72B0", zorder=1)
    if done.any():
        a.scatter(steps[done], laps[done], color="#2A9D3A", s=42, zorder=3, label="completed")
    if (~done).any():
        a.scatter(steps[~done], laps[~done], color="#C44E52", s=52, marker="x", zorder=3, label="DNF")
    a.axhline(MPC_BASELINE_S, ls="--", color="#333", lw=1.2, label=f"pure MPC {MPC_BASELINE_S}s")
    a.axhline(MPC_BEST_FIXED_S, ls=":", color="#B8860B", lw=1.4, label=f"best fixed Q0 {MPC_BEST_FIXED_S}s")
    a.set_xlabel("train step")
    a.set_ylabel("lap time [s]")
    a.set_title("Lap time (RL must go BELOW the dashed line)")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    # 2. critic q vs converged  -- headline panel
    a = ax[0, 1]
    if losses:
        a.plot(losses["step"], losses["q"], color="#4C72B0", label="q (measured)")
        qconv, r_eff = _converged_q(stage, losses, cfg)
        a.axhline(qconv, ls="--", color="#C44E52", lw=1.3, label=f"converged ~{qconv:.1f}")
        frac = losses["q"][-1] / qconv if qconv else float("nan")
        a.set_title(f"Critic q -- at {100 * frac:.0f}% of converged")
        a.legend(fontsize=7)
    a.set_xlabel("train step")
    a.set_ylabel("q")
    a.grid(alpha=0.3)

    # 3. alpha / entropy
    a = ax[0, 2]
    if losses:
        a.plot(losses["step"], losses["alpha"], color="#8172B2", label="alpha")
        a.set_ylabel("alpha", color="#8172B2")
        a2 = a.twinx()
        a2.plot(losses["step"], -losses["entropy"], color="#CCB974", label="log_p")
        a2.set_ylabel("log_p", color="#CCB974")
        a.set_title("Entropy pressure (alpha x log_p = per-step cost)")
    a.set_xlabel("train step")
    a.grid(alpha=0.3)

    # 4. |n|
    a = ax[1, 0]
    if traj:
        ts = sorted(traj)
        a.plot(ts, [traj[t]["max_abs_n"] for t in ts], "-o", ms=3, color="#4C72B0", label="max|n|")
        a.plot(ts, [traj[t]["mean_abs_n"] for t in ts], "-o", ms=3, color="#55A868", label="mean|n|")
    a.axhline(TRACK_EDGE, ls="--", color="#DD8452", label="edge 0.12")
    a.axhline(OFF_TRACK, ls="--", color="#C44E52", label="off-track 0.17")
    a.set_xlabel("train step")
    a.set_ylabel("|n| [m]")
    a.set_title("Lateral offset")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    # 5. speed
    a = ax[1, 1]
    if traj:
        ts = sorted(traj)
        a.plot(ts, [traj[t]["max_v"] for t in ts], "-o", ms=3, color="#C44E52", label="max v")
        a.plot(ts, [traj[t]["mean_v"] for t in ts], "-o", ms=3, color="#4C72B0", label="mean v")
    a.set_xlabel("train step")
    a.set_ylabel("v [m/s]")
    a.set_title("Speed")
    a.legend(fontsize=7)
    a.grid(alpha=0.3)

    # 6. losses
    a = ax[1, 2]
    if losses:
        a.plot(losses["step"], losses["q_loss"], color="#4C72B0", label="q_loss")
        a.set_yscale("log")
        a.set_ylabel("q_loss (log)", color="#4C72B0")
        a2 = a.twinx()
        a2.plot(losses["step"], losses["pi_loss"], color="#DD8452", label="pi_loss")
        a2.set_ylabel("pi_loss", color="#DD8452")
    a.set_xlabel("train step")
    a.set_title("Losses")
    a.grid(alpha=0.3)

    fig.tight_layout()
    png = sd / f"stage{stage}_analysis.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------- vs control
    ctl_png = None
    if vs_control:
        cd = root / CONTROL_DIR
        if cd.exists():
            cval, cdt = _load_val(cd), 0.02
            closs = _load_losses(cd)
            ccfg = _cfg(cd)
            f2, x = plt.subplots(1, 2, figsize=(12, 4.5))
            f2.suptitle(
                "exp05 stage 1: horizon fix vs control (identical reward/box/seed; only gamma+tau differ)",
                fontweight="bold",
            )
            cs = np.array([v["step"] for v in cval])
            cl = np.array([v["length"] * cdt for v in cval])
            x[0].plot(cs, cl, "-o", ms=3, color="#999", label=f"control g={ccfg.get('gamma')} tau={ccfg.get('tau')}")
            x[0].plot(steps, laps, "-o", ms=3, color="#4C72B0", label=f"fixed g={cfg.get('gamma')} tau={cfg.get('tau')}")
            x[0].axhline(MPC_BASELINE_S, ls="--", color="#333", lw=1.2, label=f"pure MPC {MPC_BASELINE_S}s")
            x[0].axhline(MPC_BEST_FIXED_S, ls=":", color="#B8860B", lw=1.4, label=f"best fixed Q0 {MPC_BEST_FIXED_S}s")
            x[0].set_xlabel("train step")
            x[0].set_ylabel("lap time [s]")
            x[0].set_title("Lap time")
            x[0].legend(fontsize=7)
            x[0].grid(alpha=0.3)
            if closs and losses:
                x[1].plot(closs["step"], closs["q"], color="#999", label="control q (tau=0.005)")
                x[1].plot(losses["step"], losses["q"], color="#4C72B0", label="fixed q (tau=0.02)")
                x[1].set_xlabel("train step")
                x[1].set_ylabel("q")
                x[1].set_title("Critic q -- the fix should make this climb ~4x steeper")
                x[1].legend(fontsize=7)
                x[1].grid(alpha=0.3)
            f2.tight_layout()
            ctl_png = sd / f"stage{stage}_vs_control.png"
            f2.savefig(ctl_png, dpi=130)
            plt.close(f2)

    # ---------------------------------------------------------------- summary
    L = []
    L.append(f"===== exp05 stage {stage} summary =====")
    L.append(
        f"cfg: gamma={cfg.get('gamma')} tau={cfg.get('tau')} update_freq={cfg.get('update_freq')} "
        f"batch={cfg.get('batch_size')} train_steps={cfg.get('train_steps')}"
    )
    if cfg:
        k = (cfg.get("train_steps", 40000) - cfg.get("train_start", 2000)) / cfg.get("update_freq", 16)
        horizon = k * cfg.get("tau", 0.02)
        needed = 1.0 / (1.0 - cfg.get("gamma", 0.98))
        L.append(
            f"critic horizon: {k:.0f} updates x tau = {horizon:.1f} steps vs "
            f"1/(1-gamma) = {needed:.1f} needed  -> ratio {horizon / needed:.2f}"
        )
    L.append(f"validations: {len(val)} (steps {steps[0]}..{steps[-1]}), dt={dt}")
    L.append(f"start lap: {laps[0]:.3f} s   end lap: {laps[-1]:.3f} s   delta {laps[-1] - laps[0]:+.3f} s")
    if done.any():
        L.append(f"best completed lap: {laps[done].min():.3f} s")
        L.append(f"vs pure MPC {MPC_BASELINE_S}: {laps[done].min() - MPC_BASELINE_S:+.3f} s"
                 f"   ({'RL WINS' if laps[done].min() < MPC_BASELINE_S else 'MPC wins'})")
    L.append(f"DNF validations: {int((~done).sum())}/{len(val)}")
    if losses:
        qconv, r_eff = _converged_q(stage, losses, cfg)
        L.append(
            f"critic: q {losses['q'][0]:+.2f} -> {losses['q'][-1]:+.2f}   "
            f"est. converged {qconv:+.1f}  ({100 * losses['q'][-1] / qconv:.0f}% there)"
        )
        L.append(
            f"  effective per-step reward r - alpha*log_p = {r_eff:+.3f}   "
            f"(alpha {losses['alpha'][0]:.4f} -> {losses['alpha'][-1]:.4f})"
        )
    if stage == 1:
        L.append("")
        L.append("CAVEAT: stage-1 'progress' reward has a speed-INVARIANT undiscounted return")
        L.append("  (fixed 10.71 m track -> score ~= 430 for ANY completed lap; corr(lap,score)=+0.26).")
        L.append("  Judge by lap time only; ckpt_modus='best' is selecting on overshoot noise.")
    L.append("")
    L.append("per-checkpoint:")
    for i, v in enumerate(val):
        m = traj.get(v["step"], {})
        L.append(
            f"  step {v['step']:6d}: lap={laps[i]:.3f}s  {'DONE' if done[i] else 'DNF '}"
            f"  max|n|={m.get('max_abs_n', float('nan')):.4f}  meanV={m.get('mean_v', float('nan')):.3f}"
        )
    txt = "\n".join(L)
    (sd / f"stage{stage}_summary.txt").write_text(txt + "\n")
    print(txt)
    print(f"\nwrote {png}")
    if ctl_png:
        print(f"wrote {ctl_png}")


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze exp05 SAC-FOP stage results.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--stage", type=int, required=True)
    p.add_argument(
        "--vs-control",
        action="store_true",
        help=f"Overlay the archived {CONTROL_DIR} run (only gamma/tau differ).",
    )
    a = p.parse_args()
    analyze(a.root, a.stage, a.vs_control)


if __name__ == "__main__":
    main()
