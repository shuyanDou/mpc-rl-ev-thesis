"""exp04_sweep_qbox.py -- static lap-time sensitivity to the MPC cost weight Q[0].

Answers one question: **does closed-loop lap time change at all as we vary the
learnable cost weight, or is the actor's lever too weak to matter?** (Follow-up to
exp03, where MPC+RL never beat pure MPC.)

For a grid of logical values of ``Q[0]`` (the progress/speed-tracking cost weight
detuned in exp03 from 0.1 -> 0.03), it sets ``q_diag_sqrt[0] = sqrt(Q[0]*unscale)``,
holds every other weight at its default, and runs ONE deterministic closed-loop
MPC lap (no RL) -- recording lap time, completion, peak |n| and mean speed.
Weights are injected at runtime through the exact controller call path that
run_baseline / exp02 use (``controller(obs, param, ctx)`` with a param vector
from ``default_param``), so NO shared file is modified.

Two plants (chosen for the thesis question):
  * nominal    -- stage-1 plant (plant == MPC model)
  * mismatch   -- stage-4 plant (Cm1=0.85, Cr0=Cr2=1.30), where the MPC's
                  internal model is wrong and weight-tuning might help.

Reading the result:
  * lap time ~flat across the +/-50% box  => cost-weight tuning cannot move lap
    time; "MPC+RL doesn't beat MPC" is structural (need richer learnable params).
  * lap time varies within the box         => there IS headroom the RL failed to
    exploit; look back at reward/schedule.

GRID v2 (2026-07-26 rerun). v1 used ``geomspace(0.005, 0.5, 15)``, which is
sparsest exactly where it matters: it found the optimum at Q[0]=0.134 (6.44 s)
and a DNF at 0.186, with nothing in between. v2 keeps a coarse log grid at the
low end (shape only) and switches to a LINEAR 0.01 step over 0.10..0.20, which
localises the off-track cliff to +/-0.005 and lands exactly on the candidate box
cap. Backup of the v1 run: ``output/exp04_sweep_qbox_v1_20260712/``.

The shaded band is now the CANDIDATE learnable box for the next SAC-FOP run,
given in logical Q[0] directly (``BOX_Q_LO/HI``) rather than derived from a
+/-50% sqrt box. Provisional [0.01, 0.15]: capped below v1's cliff (0.186) and
above its optimum (0.134). Re-set it from this run's results.

Reading the cliff: judge the safe cap on the ``max|n|`` margin to 0.17 (=
n_max 0.12 + violation margin 0.05), NOT only on DNF. This sweep holds Q[0]
FIXED for a whole lap, while an RL policy varies it within the lap and can
transiently overshoot what a fixed Q[0] survives.

Output: output/exp04_sweep_qbox/sweep_q0.png + sweep.csv

Usage
-----
    python scripts/race_car/exp04_sweep_qbox.py             # run the sweep + plot
    python scripts/race_car/exp04_sweep_qbox.py --replot    # redraw from sweep.csv only
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

# acados shared-lib env + single re-exec (mirrors exp02/exp03).
_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_ACADOS_LIB = f"{_ACADOS}/lib"
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + (f":{_prev}" if _prev else "")
    os.execv(sys.executable, [sys.executable, *sys.argv])

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sac_race_car_mixin import make_mismatched_env  # noqa: E402

from leap_c.examples import create_controller  # noqa: E402
from leap_c.examples.race_car.acados_ocp import _Q_DIAG_DEFAULT  # noqa: E402
from leap_c.run import default_controller_code_path  # noqa: E402
from leap_c.torch.rl.buffer import ReplayBuffer  # noqa: E402

DT = 0.02
N_MAX = 0.12
N_EDGE = 0.17
# Candidate learnable box for the next SAC-FOP run, in LOGICAL Q[0] units.
# Provisional -- revisit as the sweep results dictate.
BOX_Q_LO, BOX_Q_HI = 0.01, 0.17
Q0_DEFAULT = float(_Q_DIAG_DEFAULT[0])  # 0.1 -- nominal default == the pure-MPC baseline
MAX_STEPS = 2000                     # generous lap budget (40 s); caps pathological crawls
OUT = Path("output/exp04_sweep_qbox")

# Plants to sweep: (label, cm1, cr0, cr2)
PLANTS = [
    ("nominal (stage1)", 1.0, 1.0, 1.0),
    ("mismatch (stage4)", 0.85, 1.30, 1.30),
]
# logical Q[0] grid, two-piece (see GRID v2 in the module docstring).
# Low end: coarse log spacing, round numbers -- only the overall shape matters there.
_COARSE = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05, 0.07, 0.09]
# Cliff zone: linear 0.01 step over 0.10..0.20 -- hits 0.14/0.15/0.16 exactly and
# localises the off-track transition to +/-0.005.
_FINE = np.round(np.arange(0.10, 0.2001, 0.01), 4)
Q0_GRID = np.unique(np.concatenate([_COARSE, _FINE, [0.225]]))  # 22 points


def _q_slice(param0: np.ndarray) -> tuple[int, int]:
    """Locate q_diag_sqrt (first 6 learnable entries) and sanity-check against defaults."""
    unscale = param0[0] ** 2 / Q0_DEFAULT
    expected = np.sqrt(_Q_DIAG_DEFAULT * unscale)
    if not np.allclose(param0[:6], expected, rtol=1e-3, atol=1e-8):
        raise RuntimeError(
            f"q_diag_sqrt slice check failed: param0[:6]={param0[:6]} vs expected={expected}"
        )
    return 0, 6


def rollout(controller, collate_fn, env, param_flat: np.ndarray, device, seed: int = 0) -> dict:
    obs, _ = env.reset(seed=seed)
    ctx = None
    pt = torch.from_numpy(param_flat.astype(np.float32)).to(device)
    if pt.ndim == 1:
        pt = pt.unsqueeze(0)
    abs_n: list[float] = []
    v: list[float] = []
    nonzero = 0
    terminated = truncated = False
    steps = 0
    for _ in range(MAX_STEPS):
        obs_batched = collate_fn([obs])
        ctx, action = controller(obs_batched, pt, ctx=ctx)
        try:
            st = int(np.asarray(getattr(ctx, "status", 0)).reshape(-1)[0])
        except Exception:
            st = 0
        nonzero += st != 0
        a = action[0].detach().cpu().numpy()
        obs, _r, terminated, truncated, _info = env.step(a)
        abs_n.append(abs(float(obs[1])))
        v.append(float(obs[3]))
        steps += 1
        if terminated or truncated:
            break
    return dict(
        steps=steps,
        lap_time=steps * DT,
        terminated=bool(terminated),
        truncated=bool(truncated),
        completed=bool(terminated and not truncated),
        max_abs_n=max(abs_n) if abs_n else float("nan"),
        mean_v=float(np.mean(v)) if v else float("nan"),
        nonzero_status=int(nonzero),
    )


CSV_COLS = ["plant", "Q0", "qsqrt0", "steps", "lap_time", "completed", "terminated",
            "truncated", "max_abs_n", "mean_v", "nonzero_status"]


def load_rows() -> list[dict]:
    """Read a previous run's sweep.csv back into the same row dicts ``sweep()`` produces."""
    with open(OUT / "sweep.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("Q0", "qsqrt0", "lap_time", "max_abs_n", "mean_v"):
            r[k] = float(r[k])
        for k in ("steps", "nonzero_status"):
            r[k] = int(r[k])
        for k in ("completed", "terminated", "truncated"):
            r[k] = r[k] == "True"
    return rows


def make_figure(rows: list[dict]) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("exp04 -- static lap-time sensitivity to Q[0] (fixed-weight MPC, no RL)",
                 fontweight="bold")
    colors = {"nominal (stage1)": "#4C72B0", "mismatch (stage4)": "#C44E52"}

    for a in ax:
        a.axvspan(BOX_Q_LO, BOX_Q_HI, color="#FFE9A8", alpha=0.5,
                  label=f"candidate RL box [{BOX_Q_LO:g}, {BOX_Q_HI:g}]")
        a.set_xscale("log")

    for label, *_ in PLANTS:
        pr = [r for r in rows if r["plant"] == label]
        q0s = [r["Q0"] for r in pr]
        lap = [r["lap_time"] for r in pr]
        done = np.array([r["completed"] for r in pr])
        maxn = [r["max_abs_n"] for r in pr]
        c = colors[label]
        ax[0].plot(q0s, lap, "-", color=c, label=label, zorder=2)
        ax[0].scatter(np.array(q0s)[done], np.array(lap)[done], color=c, s=28, zorder=3)
        if (~done).any():
            ax[0].scatter(np.array(q0s)[~done], np.array(lap)[~done], color=c, marker="x", s=55, zorder=3)
        ax[1].plot(q0s, maxn, "o-", color=c, label=label, zorder=2)

    ax[0].set(xlabel="logical Q[0]  (log)", ylabel="lap time (s)",
              title="Lap time vs Q[0]  (x = DNF)")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].axhline(N_EDGE, ls=":", color="black", lw=1)
    ax[1].axhline(N_MAX, ls="--", color="gray", lw=1)
    ax[1].set(xlabel="logical Q[0]  (log)", ylabel="peak |n| (m)", title="Peak lateral offset vs Q[0]")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "sweep_q0.png", dpi=130)
    plt.close(fig)


def print_verdict(rows: list[dict]) -> None:
    print(f"\n[sweep] wrote {OUT/'sweep_q0.png'} and sweep.csv")
    for label, *_ in PLANTS:
        pr = [r for r in rows if r["plant"] == label and r["completed"]]
        in_box = [r for r in pr if BOX_Q_LO <= r["Q0"] <= BOX_Q_HI]
        if in_box:
            lt = [r["lap_time"] for r in in_box]
            print(f"[{label}] completed laps in-box: lap-time range {min(lt):.3f}..{max(lt):.3f} s "
                  f"(spread {max(lt)-min(lt):.3f} s over Q0 in [{BOX_Q_LO:.4f},{BOX_Q_HI:.4f}])")
        if pr:
            lt_all = [r["lap_time"] for r in pr]
            print(f"[{label}] completed laps overall: lap-time range {min(lt_all):.3f}..{max(lt_all):.3f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--replot",
        action="store_true",
        help="Redraw sweep_q0.png from the existing sweep.csv without re-running any lap. "
             "Use after changing BOX_Q_LO/HI or the figure code -- the sweep is deterministic, "
             "so a full re-run would reproduce the same CSV at the cost of a codegen + 44 laps.",
    )
    args = parser.parse_args()

    if args.replot:
        rows = load_rows()
        make_figure(rows)
        print_verdict(rows)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    dtype = torch.float32

    controller = create_controller("race_car", default_controller_code_path())
    collate_fn = ReplayBuffer(1, device, dtype, controller.collate_fn_map).collate

    rows: list[dict] = []
    for label, cm1, cr0, cr2 in PLANTS:
        env = make_mismatched_env(
            cm1_scale=cm1, cr0_scale=cr0, cr2_scale=cr2,
            max_steps=MAX_STEPS, random_seed=0, with_episode_stats=False,
        )
        obs0, _ = env.reset(seed=0)
        param0 = np.asarray(controller.default_param(collate_fn([obs0]))).reshape(-1).astype(np.float64)
        s, _e = _q_slice(param0)
        qsqrt0_default = param0[s]

        print(f"\n=== plant: {label}  (q_diag_sqrt[0]_default={qsqrt0_default:.4f}, Q0_default={Q0_DEFAULT}) ===")
        for q0 in Q0_GRID:
            p = param0.copy()
            p[s] = qsqrt0_default * np.sqrt(q0 / Q0_DEFAULT)  # scale sqrt-weight for logical Q[0]
            r = rollout(controller, collate_fn, env, p, device, seed=0)
            r.update(plant=label, Q0=float(q0), qsqrt0=float(p[s]))
            rows.append(r)
            tag = "DONE" if r["completed"] else ("DNF" if r["truncated"] else "??")
            print(f"  Q0={q0:.4f}  lap={r['lap_time']:.3f}s {tag:>4}  "
                  f"max|n|={r['max_abs_n']:.4f}  meanV={r['mean_v']:.3f}  nz_status={r['nonzero_status']}")

    # ---- CSV ----
    with open(OUT / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in CSV_COLS})

    make_figure(rows)
    print_verdict(rows)


if __name__ == "__main__":
    main()
