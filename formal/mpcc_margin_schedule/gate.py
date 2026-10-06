"""E4 gates G-a, G-b5, G-b6 (PROTOCOL.md): can a critic of the training architecture learn the
sign of the pair labels on held-out pairs?

A critic of the E5 (14 observations) or E6 (11 observations) architecture is fitted on the
pair loss alone (slope mode, Huber, the training's target scale): 5 000 Adam updates, batch 64,
learning rate 3e-4, seed 0. The gate value is the balanced sign accuracy of min(Q1, Q2) on the
hold-out pairs after the last update; the gate passes at 0.65 or more.

    python -m formal.mpcc_margin_schedule.gate
"""

from __future__ import annotations

import time

import numpy as np
import torch

from formal.common import manifest
from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import run_dir

import common as exp12
from leap_c.torch.nn.extractor import ScalingExtractor
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.sac import SacCritic
from pair_supervision import PairDataset, evaluate_pair_dataset, pair_critic_loss, sha256_file

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.jobs import write_json

UPDATES = 5_000
BATCH = 64
LR = 3e-4
SEED = 0
THRESHOLD = 0.65
CHECK_EVERY = 500


def spaces(obs_dim: int):
    env = exp12.make_env()
    obs_space, act_space = env.observation_space, env.action_space
    env.close()
    if obs_dim == M.OBS_AUG:
        obs_space = M.ScheduleObsWrapper(exp12.make_env(), lambda: (0.125, 0.125)).observation_space
    return obs_space, act_space


def make_critic(obs_dim: int) -> SacCritic:
    obs_space, act_space = spaces(obs_dim)
    cfg = MlpConfig(hidden_dims=(256, 256, 256), activation="relu", weight_init="orthogonal")
    return SacCritic(ScalingExtractor, act_space, obs_space, cfg, 2)


def fit(name: str, data_dir, obs_dim: int) -> dict:
    torch.manual_seed(SEED)
    train = PairDataset(data_dir / "train.jsonl", seed=SEED, obs_dims=obs_dim)
    hold = PairDataset(data_dir / "holdout.jsonl", seed=SEED + 1, obs_dims=obs_dim)
    critic = make_critic(obs_dim)
    opt = torch.optim.Adam(critic.parameters(), lr=LR)
    scale = train.robust_target_scale("slope")
    curve = []
    for i in range(1, UPDATES + 1):
        loss, _ = pair_critic_loss(critic, train.sample(BATCH), "slope", scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % CHECK_EVERY == 0:
            h = evaluate_pair_dataset(critic, hold, "slope", scale)
            t = evaluate_pair_dataset(critic, train, "slope", scale)
            curve.append(dict(update=i, loss=float(loss), holdout_balanced=h["balanced_sign_accuracy_min"],
                              train_balanced=t["balanced_sign_accuracy_min"],
                              holdout_spearman=h["spearman_min"]))
    final = evaluate_pair_dataset(critic, hold, "slope", scale)
    value = final["balanced_sign_accuracy_min"]
    res = dict(gate=name, obs_dim=obs_dim, data=str(data_dir),
               train_sha256=sha256_file(data_dir / "train.jsonl"),
               holdout_sha256=sha256_file(data_dir / "holdout.jsonl"),
               train_records=len(train), holdout_records=len(hold), target_scale=scale,
               holdout=final, value=value, threshold=THRESHOLD,
               passed=bool(np.isfinite(value) and value >= THRESHOLD), curve=curve)
    print(f"{name}: balanced sign accuracy {value:.3f} (threshold {THRESHOLD}) -> "
          f"{'PASS' if res['passed'] else 'FAIL'}; resolved {final['resolved']:.0f}, "
          f"pos acc {final['positive_label_accuracy_min']:.3f}, "
          f"neg acc {final['negative_label_accuracy_min']:.3f}", flush=True)
    return res


def main() -> None:
    out = run_dir(M.EXPERIMENT, "e4_gate")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    torch.set_num_threads(1)
    root = out.parent
    record = manifest.start(out, M.EXPERIMENT, dict(stage="e4_gate", updates=UPDATES, batch=BATCH,
                                                    lr=LR, seed=SEED, threshold=THRESHOLD))
    status, t0 = "failed", time.monotonic()
    results = {}
    try:
        results["G-a"] = fit("G-a", root / "pairs_a_data", M.OBS_AUG)
        results["G-b5"] = fit("G-b5", root / "pairs_b_data", M.OBS_AUG)
        results["G-b6"] = fit("G-b6", root / "pairs_b_data", M.OBS_ENV)
        write_json(out / "gate.json", results)
        status = "finished"
    finally:
        manifest.finish(out, record, status, wall_s=time.monotonic() - t0,
                        **{k: dict(value=v["value"], passed=v["passed"]) for k, v in results.items()})


if __name__ == "__main__":
    main()
