"""Progress of the leap-c original race-car run: validation laps and the 14 weights the actor sets.

    bash formal/leapc_race_car_original/watch.sh          # pull from thesis-vm3, then this
    python -m formal.leapc_race_car_original.progress [RUN_DIR]

RUN_DIR defaults to the pulled copy gce_results/thesis-vm3/formal/leapc_race_car_original/seed0.
For every validation it prints the step, the lap time of the deterministic policy (validation
episode length x 0.02 s; the score is useless here because the "progress" reward gives every
completed lap about 10.7), how many of the 3 laps were completed, and the 14 cost weights the
actor outputs along the validation lap, as the lap mean of (learned sqrt-weight / default
sqrt-weight): 1.00 = the acados default, the box is 0.90-1.10. Training laps (noisy policy) are
summarised per validation interval. A figure is written to RUN_DIR/progress.png.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from formal.common.paths import REPO_ROOT, LEAPC_ROOT

sys.path.insert(0, str(LEAPC_ROOT / "scripts" / "race_car"))
import run_sac_fop as original  # noqa: E402
from leap_c.examples.race_car.acados_ocp import create_race_car_params  # noqa: E402
from leap_c.ocp.acados.parameters import AcadosParameterManager  # noqa: E402
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor  # noqa: E402

DT = 0.02
DEFAULT_RUN = REPO_ROOT / "gce_results/thesis-vm3/formal/leapc_race_car_original/seed0"
NAMES = ["Q_s", "Q_n", "Q_alpha", "Q_v", "Q_D", "Q_delta", "R_dD", "R_ddelta",
         "Qe_s", "Qe_n", "Qe_alpha", "Qe_v", "Qe_D", "Qe_delta"]
STATE_KEYS = ["s", "n", "alpha", "v", "D", "delta"]


class _ParamSpaceOnly:
    """Stands in for the MPC controller: the actor needs only its parameter box to map
    network outputs to weights (non-residual actor), so no solver has to be built."""

    def __init__(self):
        pm = AcadosParameterManager(parameters=create_race_car_params("global"), N_horizon=50)
        self.param_space = pm.get_param_space()
        self.default = np.asarray(pm.learnable_default_flat, dtype=np.float64).ravel()


def make_actor(ctrl: _ParamSpaceOnly) -> HierachicalMPCActor:
    cfg = original.create_cfg("race_car", 0, "fop")
    env = original.make_mismatched_env(with_episode_stats=False)
    return HierachicalMPCActor(cfg.trainer.actor, env.observation_space, env.action_space, ctrl)


def weight_ratios(run: Path, step: int, actor, ctrl) -> np.ndarray | None:
    """Lap mean of learned/default sqrt-weight along the validation laps at `step`."""
    ckpt, lap = run / "ckpts" / f"{step}_pi.ckpt", run / f"val_log_step{step}.npz"
    if not (ckpt.exists() and lap.exists()):
        return None
    missing, _ = actor.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
    assert not [k for k in missing if k.startswith("mlp")], missing
    d = np.load(lap)
    obs = torch.as_tensor(np.stack([d[k] for k in STATE_KEYS], axis=1), dtype=torch.float32)
    with torch.no_grad():
        param = actor(obs, deterministic=True, only_param=True).param.numpy()
    return (param / ctrl.default).mean(axis=0)


def read_csv(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {"timestamp": np.zeros(0), "lap_time": np.zeros(0), "success": np.zeros(0)}
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    return {k: np.atleast_1d(data[k]) for k in data.dtype.names}


def main() -> None:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN
    val = read_csv(run / "val_log.csv")
    ep = read_csv(run / "train_episode_log.csv")
    ctrl = _ParamSpaceOnly()
    actor = make_actor(ctrl)

    steps = val["timestamp"].astype(int).tolist()
    edges = steps + [np.inf]
    ratios = {}
    print(f"run: {run}")
    print(f"{'step':>7} {'val lap [s]':>11} {'done':>5} | {'train laps':>10} {'done %':>6} "
          f"{'mean [s]':>8} {'best [s]':>8} | weights moved most (learned/default)")
    for i, step in enumerate(steps):
        w = ratios[step] = weight_ratios(run, step, actor, ctrl)
        win = (ep["timestamp"] >= edges[i]) & (ep["timestamp"] < edges[i + 1])
        ok = win & (ep["success"] > 0.5)
        t = ep["lap_time"][ok]
        laps = f"{win.sum():>10} {100 * ok.sum() / max(win.sum(), 1):>6.0f} " \
               f"{t.mean() if t.size else float('nan'):>8.2f} {t.min() if t.size else float('nan'):>8.2f}"
        moved = "" if w is None else ", ".join(
            f"{NAMES[j]} {w[j]:.3f}" for j in np.argsort(-np.abs(w - 1))[:4])
        print(f"{step:>7} {val['length'][i] * DT:>11.2f} {val['terminated'][i] * 3:>5.0f} | {laps} | {moved}")
    if ep["timestamp"].size:
        print(f"last training lap: step {int(ep['timestamp'][-1])}, "
              f"{ep['lap_time'][-1]:.2f} s, success {bool(ep['success'][-1] > 0.5)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ok = ep["success"] > 0.5
    tx, ty = ep["timestamp"][ok], ep["lap_time"][ok]
    a.plot(tx, ty, ".", ms=2, color="0.7", label="training laps (noisy policy)")
    if ty.size > 50:
        a.plot(tx[49:], np.convolve(ty, np.ones(50) / 50, "valid"), color="0.4",
               label="training laps, mean of 50")
    done = val["terminated"] > 0.999
    a.plot(val["timestamp"][done], val["length"][done] * DT, "o-", color="C0",
           label="validation lap (deterministic)")
    a.axhline(val["length"][0] * DT, ls="--", color="C3", lw=1, label="step 0")
    a.set_ylabel("lap time [s]")
    a.legend(fontsize=8)
    have = [s for s in steps if ratios.get(s) is not None]
    if have:
        W = np.array([ratios[s] for s in have])
        for j in range(14):
            b.plot(have, W[:, j], "o-", ms=3, label=NAMES[j], color=plt.cm.tab20(j))
        b.legend(fontsize=7, ncol=7, loc="upper center")
    b.axhspan(0.9, 1.1, color="0.95")
    b.axhline(1.0, color="k", lw=0.8)
    b.set_ylim(0.88, 1.12)
    b.set_ylabel("learned / default\n(sqrt weight, lap mean)")
    b.set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(run / "progress.png", dpi=120)
    print(f"figure: {run / 'progress.png'}")


if __name__ == "__main__":
    main()
