"""exp09: SAC-FOP on the validated Frenet SQP-RTI MPCC, learning only ``mu``.

All outputs are kept below ``output/exp09_mpcc_mu``.  The experiment uses the
requested reward exactly::

    120 * ds - 186 * dt + 30 * completion - 150 * violation

The plant/model mismatch and SAC-FOP defaults come from ``run_sac_fop.py``.
Only the MPCC progress weight ``mu`` is exposed to the high-level policy; all
other MPCC weights remain fixed at the validated Frenet defaults.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# acados shared libraries must be visible before importing torch/casadi bindings.
_ACADOS = os.environ.get("ACADOS_SOURCE_DIR") or "/home/shuyan/thesis/external/acados"
_ACADOS_LIB = f"{_ACADOS}/lib"
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["ACADOS_SOURCE_DIR"] = _ACADOS
    _previous = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + (f":{_previous}" if _previous else "")
    os.execv(sys.executable, sys.orig_argv)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sac_fop import create_cfg  # noqa: E402
from sac_race_car_mixin import (  # noqa: E402
    RaceCarValChannelsMixin,
    make_mismatched_env,
)

from leap_c.examples import create_controller  # noqa: E402
from leap_c.examples.race_car.env import RaceCarRewardConfig  # noqa: E402
from leap_c.run import default_controller_code_path, init_run  # noqa: E402
from leap_c.torch.rl.mpc_actor import (  # noqa: E402
    HierachicalMPCActor,
    StochasticMPCActorOutput,
)
from leap_c.torch.rl.sac_fop import SacFopTrainer  # noqa: E402


CONTROLLER = "race_car_mpcc_v2_mu"
CONTROLLER_ASRTI = "race_car_mpcc_v2_mu_asrti"
CONTROLLER_SQP = "race_car_mpcc_v2_mu_sqp"
CONTROLLER_SQP_WIDE = "race_car_mpcc_v2_mu_sqp_wide"
OUTPUT_ROOT = Path("output/exp09_mpcc_mu")
EXPERIMENT_LOG = OUTPUT_ROOT / "EXPERIMENT_LOG.md"
REWARD = RaceCarRewardConfig(
    w_progress=120.0,
    w_time=186.0,
    w_bonus=30.0,
    w_violation=150.0,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def append_log(title: str, lines: list[str]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not EXPERIMENT_LOG.exists():
        EXPERIMENT_LOG.write_text(
            "# exp09 — Frenet MPCC μ-only SAC-FOP 实验日志\n\n"
            "所有时间均为 Europe/Berlin；所有实验输出均位于本目录。\n",
            encoding="utf-8",
        )
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with EXPERIMENT_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {title}\n\n- 时间：{stamp}\n")
        for line in lines:
            handle.write(f"- {line}\n")


def make_env(cfg, render_mode: str | None = None):
    return make_mismatched_env(
        render_mode=render_mode,
        cm1_scale=cfg.cm1_scale,
        cr0_scale=cfg.cr0_scale,
        cr2_scale=cfg.cr2_scale,
        max_steps=cfg.max_steps,
        reward=cfg.reward,
        randomize_params=cfg.randomize_params,
        param_noise_scale=cfg.param_noise_scale,
        random_seed=cfg.random_seed,
        randomize_init_state=cfg.randomize_init_state,
        init_state_jitter=cfg.init_state_jitter,
    )


class Exp09Trainer(RaceCarValChannelsMixin, SacFopTrainer):
    """Standard SAC-FOP plus the actual emitted ``mu`` in policy CSV logs."""

    def act(self, obs: np.ndarray, deterministic: bool = False, state=None):
        obs_batch = self.buffer.collate([obs])
        with torch.inference_mode():
            out: StochasticMPCActorOutput = self.pi(obs_batch, state, deterministic)
        stats = dict(out.stats)
        param = out.param.detach().cpu().numpy().reshape(-1)
        if param.size != 1:
            raise RuntimeError(f"exp09 expects one learnable parameter, got {param.size}")
        stats["mu"] = float(param[0])
        action = out.action.detach().cpu().numpy()[0]
        return action, out.ctx, stats


class LapConstantMuActor(HierachicalMPCActor):
    """Draw one exploratory mu per lap while keeping update samples ordinary.

    With an observation-independent MLP, the greedy policy is a single scalar.  The
    latch also prevents stochastic training exploration from changing mu at 50 Hz and
    pushing SQP-RTI between the disconnected branches seen in the fixed-mu sweep.
    """

    def __init__(self, cfg, observation_space, action_space, controller) -> None:
        super().__init__(cfg, observation_space, action_space, controller)
        if cfg.noise != "param" or not self.residual:
            raise ValueError("LapConstantMuActor requires parameter noise and residual=True")
        self._latch: dict[bool, tuple[Any, ...]] = {}

    @staticmethod
    def _is_rollout(obs) -> bool:
        return int(obs.shape[0]) == 1 and not torch.is_grad_enabled()

    def _redraw(self, obs, deterministic: bool) -> None:
        out = HierachicalMPCActor.forward(self, obs, None, deterministic, only_param=True)
        self._latch[self.training] = (
            out.param.detach().cpu().numpy().copy(),
            out.log_prob.detach().cpu().numpy().copy(),
            dict(out.stats),
            out.param.dtype,
            out.param.device,
        )

    def latched_param(self) -> float | None:
        entry = self._latch.get(True)
        if entry is None:
            return None
        param = np.asarray(entry[0]).reshape(-1)
        if param.size != 1:
            raise RuntimeError(f"expected scalar mu, got {param.size} values")
        return float(param[0])

    def forward(self, obs, ctx=None, deterministic=False, only_param=False):
        if not self._is_rollout(obs):
            return HierachicalMPCActor.forward(self, obs, ctx, deterministic, only_param)
        if ctx is None or self.training not in self._latch:
            self._redraw(obs, deterministic)
        param_np, log_prob_np, saved_stats, dtype, device = self._latch[self.training]
        param = torch.as_tensor(param_np, dtype=dtype, device=device)
        log_prob = torch.as_tensor(log_prob_np, dtype=dtype, device=device)
        stats = dict(saved_stats)
        if only_param:
            return StochasticMPCActorOutput(param, log_prob, stats)
        ctx, action = self.controller(obs, param, ctx=ctx)
        ctx.param_distribution_info = {
            "distribution": self.param_distribution,
            "dist_params": None,
            "deterministic": deterministic,
            "anchor": self.controller.default_param(obs),
            "lap_latched": True,
        }
        if ctx.log is not None:
            stats |= ctx.log
        return StochasticMPCActorOutput(param, log_prob, stats, action, ctx.status, ctx)


class Exp09LapConstantTrainer(Exp09Trainer):
    """Exp09 trainer with an observation-independent, lap-constant mu actor."""

    def __init__(self, cfg, val_env, output_path, device, dtype, train_env, controller,
                 extractor_cls=None) -> None:
        obs_space = train_env.observation_space
        act_space = train_env.action_space
        super().__init__(
            cfg=cfg,
            val_env=val_env,
            output_path=output_path,
            device=device,
            dtype=dtype,
            train_env=train_env,
            controller=controller,
            extractor_cls=extractor_cls,
        )
        self.pi = LapConstantMuActor(cfg.actor, obs_space, act_space, controller)
        self.pi_optim = torch.optim.Adam(self.pi.parameters(), lr=cfg.lr_pi)

    def report_stats(self, group, stats, verbose=False, with_smoothing=True) -> None:
        if group == "train_episode":
            mu = self.pi.latched_param()
            if mu is not None:
                stats = dict(stats) | {"mu": mu}
        super().report_stats(group, stats, verbose, with_smoothing)


def build_cfg(mode: str, seed: int):
    cfg = create_cfg(CONTROLLER, seed, variant="fop", ckpt_modus="last")
    cfg.reward = REWARD
    cfg.max_steps = 600
    cfg.random_seed = seed
    cfg.trainer.val_report_score = "final"
    cfg.trainer.val_num_render_rollouts = 0

    if mode == "smoke_v1":
        cfg.trainer.train_steps = 4_000
        cfg.trainer.train_start = 500
        cfg.trainer.val_freq = 1_000
        cfg.trainer.val_num_rollouts = 2
        cfg.trainer.buffer_size = 20_000
        cfg.trainer.log.interval = 100
        cfg.trainer.log.window = 200
    elif mode in (
        "smoke_v2",
        "smoke_v2b",
        "smoke_v3",
        "smoke_v3b",
        "smoke_v10_sqp",
        "formal_v2",
        "formal_v10_sqp",
    ):
        is_smoke = mode.startswith("smoke_")
        cfg.trainer.train_steps = 4_000 if is_smoke else 50_000
        cfg.trainer.train_start = 500 if is_smoke else 2_000
        cfg.trainer.val_freq = 1_000 if is_smoke else 5_000
        # Trainer.validate() reuses one policy closure across multiple episodes, so its
        # MPC context is not reset between rollouts.  A second deterministic rollout can
        # therefore start from the previous lap's terminal warm start.  One rollout is
        # deterministic and is the repository's established workaround (exp08).
        cfg.trainer.val_num_rollouts = 1
        cfg.trainer.buffer_size = 20_000 if is_smoke else 60_000
        cfg.trainer.log.interval = 100 if is_smoke else 500
        cfg.trainer.log.window = 200 if is_smoke else 2_000

        # v1 diagnosis: a state-dependent 256^3 actor varied mu within a lap, while
        # 98.8% of sampled du/dmu values were numerically zero.  A scalar actor removes
        # that unnecessary bandwidth and zero initialisation + residual=True anchors
        # the first validation exactly at the pure-MPCC default mu=0.1.
        cfg.trainer.actor.mlp.hidden_dims = None
        cfg.trainer.actor.residual = True
        cfg.trainer.actor.distribution_kwargs = {"log_std_min": -1.0}
        cfg.trainer.critic_extractor_name = "scaling"

        # The requested reward was calibrated for gamma=0.99.  With update_freq=8 and
        # tau=0.02, the 50k run gets target reach 125 > 1/(1-gamma)=100 while cutting
        # differentiable-MPCC cost substantially.  The two-scalar actor needs a larger
        # step than a 256^3 MLP to traverse the pre-squash interval during the smoke.
        cfg.trainer.gamma = 0.99
        cfg.trainer.tau = 0.02
        cfg.trainer.batch_size = 64
        cfg.trainer.update_freq = 8
        cfg.trainer.lr_pi = 3e-3
    elif mode == "formal_v1":
        cfg.trainer.train_steps = 50_000
        cfg.trainer.train_start = 5_000
        cfg.trainer.val_freq = 5_000
        cfg.trainer.val_num_rollouts = 3
        cfg.trainer.buffer_size = 100_000
        cfg.trainer.log.interval = 500
        cfg.trainer.log.window = 2_000
    else:
        raise ValueError(f"unsupported training mode: {mode}")
    return cfg


def fixed_mu_sweep(seed: int, episodes: int) -> None:
    """Evaluate the fixed Frenet MPCC across its current learnable mu box."""
    out = OUTPUT_ROOT / "baseline_sweep_v2"
    out.mkdir(parents=True, exist_ok=False)
    cfg = build_cfg("smoke_v1", seed)
    probe = create_controller(CONTROLLER, default_controller_code_path())
    lo = float(np.asarray(probe.param_space.low).reshape(-1)[0])
    hi = float(np.asarray(probe.param_space.high).reshape(-1)[0])
    default = float(np.asarray(probe.default_param(np.zeros(6))).reshape(-1)[0])
    mu_values = np.linspace(lo, hi, 5).tolist()
    mu_values[len(mu_values) // 2] = default

    rows: list[dict[str, Any]] = []
    for mu in mu_values:
        # A fresh solver object per value avoids carrying a previous value's RTI iterate
        # through acados' internal memory.  Each episode below still receives ctx=None.
        controller = create_controller(CONTROLLER, default_controller_code_path())
        for episode in range(episodes):
            env = make_env(cfg)
            obs, _ = env.reset(seed=seed + episode)
            ctx = None
            score = 0.0
            steps = 0
            failures = 0
            max_abs_n = 0.0
            terminated = truncated = False
            param = torch.tensor([[mu]], dtype=torch.float32)
            while not (terminated or truncated):
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                ctx, action = controller(obs_tensor, param, ctx=ctx)
                failures += int(np.count_nonzero(np.atleast_1d(ctx.status)))
                obs, reward, terminated, truncated, info = env.step(
                    action.detach().cpu().numpy()[0]
                )
                score += float(reward)
                steps += 1
                max_abs_n = max(max_abs_n, abs(float(obs[1])))
            row = {
                "mu": mu,
                "episode": episode,
                "score": score,
                "steps": steps,
                "lap_time": steps * float(env.unwrapped.cfg.dt),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "violation": bool(info.get("task", {}).get("violation", False)),
                "solver_failures": failures,
                "max_abs_n": max_abs_n,
                "s_end": float(obs[0]),
            }
            rows.append(row)
            print("[sweep] " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    with (out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "controller": CONTROLLER,
        "solver": "SQP_RTI",
        "reward": asdict(REWARD),
        "mu_box": [lo, hi],
        "mu_default": default,
        "episodes_per_mu": episodes,
        "rows": rows,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    grouped = {}
    for mu in mu_values:
        selected = [r for r in rows if r["mu"] == mu]
        grouped[mu] = {
            "score": float(np.mean([r["score"] for r in selected])),
            "steps": float(np.mean([r["steps"] for r in selected])),
            "success": float(np.mean([r["terminated"] and not r["violation"] for r in selected])),
        }
    best_mu = max(grouped, key=lambda m: grouped[m]["score"])
    append_log(
        "固定 μ 基线与可优化性扫描",
        [
            f"控制器：`{CONTROLLER}`，Frenet SQP-RTI；μ box=[{lo:.3f}, {hi:.3f}]，默认 μ={default:.3f}。",
            "奖励：`120*ds - 186*dt + 30*completion - 150*violation`。",
            f"每个 μ 使用独立 solver 对象并运行 {episodes} 圈；原始结果：`baseline_sweep_v2/results.csv`。",
            f"扫描最优 μ={best_mu:.3f}：平均 {grouped[best_mu]['steps']:.1f} 步，score={grouped[best_mu]['score']:.3f}。",
            f"纯 MPCC 默认 μ={default:.3f}：平均 {grouped[default]['steps']:.1f} 步，score={grouped[default]['score']:.3f}。",
        ],
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyse_training(out: Path, baseline_path: Path) -> dict[str, Any]:
    val = _read_csv(out / "val_log.csv")
    val_policy = _read_csv(out / "val_policy_log.csv")
    train_episode = _read_csv(out / "train_episode_log.csv")
    loss = _read_csv(out / "loss_log.csv")
    trajectory = _read_csv(out / "train_trajectory_log.csv")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    default = float(baseline["mu_default"])
    baseline_rows = [r for r in baseline["rows"] if abs(float(r["mu"]) - default) < 1e-12]
    baseline_score = float(np.mean([float(r["score"]) for r in baseline_rows]))
    baseline_steps = float(np.mean([float(r["steps"]) for r in baseline_rows]))

    def number(row: dict[str, str], key: str) -> float:
        return float(row[key])

    result: dict[str, Any] = {
        "baseline": {"mu": default, "score": baseline_score, "steps": baseline_steps},
        "validation_points": len(val),
        "train_episodes": len(train_episode),
    }
    if val:
        first, last = val[0], val[-1]
        result["initial_validation"] = {
            "step": number(first, "timestamp"),
            "score": number(first, "score"),
            "steps": number(first, "length"),
            "success": number(first, "terminated"),
            "violation": number(first, "violation"),
        }
        result["final_validation"] = {
            "step": number(last, "timestamp"),
            "score": number(last, "score"),
            "steps": number(last, "length"),
            "success": number(last, "terminated"),
            "violation": number(last, "violation"),
        }
        result["beats_pure_mpcc"] = (
            number(last, "score") > baseline_score
            and number(last, "length") < baseline_steps
            and number(last, "terminated") == 1.0
            and number(last, "violation") == 0.0
        )
    if val_policy and "mu" in val_policy[-1]:
        result["validation_mu"] = [
            {"step": number(r, "timestamp"), "mu": number(r, "mu")} for r in val_policy
        ]
    if train_episode:
        result["train_success_rate"] = float(
            np.mean([number(r, "success") for r in train_episode])
        )
        result["train_violation_rate"] = float(
            np.mean([number(r, "violation") for r in train_episode])
        )
    if loss:
        result["masked_samples_max"] = max(number(r, "masked_samples_perc") for r in loss)
        result["zero_dudp_mean"] = float(
            np.mean([number(r, "zero_dudp_perc") for r in loss])
        )
    if trajectory and "param_0" in trajectory[-1]:
        result["smoothed_mu_first"] = number(trajectory[0], "param_0")
        result["smoothed_mu_last"] = number(trajectory[-1], "param_0")
    return result


def fresh_fixed_mu_eval(
    cfg, mu: float, controller_name: str = CONTROLLER
) -> dict[str, Any]:
    """Evaluate one mu with a newly constructed controller/solver object."""
    controller = create_controller(controller_name, default_controller_code_path())
    env = make_env(cfg)
    obs, _ = env.reset(seed=cfg.random_seed)
    ctx = None
    score = 0.0
    steps = failures = 0
    max_abs_n = 0.0
    terminated = truncated = False
    param = torch.tensor([[mu]], dtype=torch.float32)
    while not (terminated or truncated):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        ctx, action = controller(obs_tensor, param, ctx=ctx)
        failures += int(np.count_nonzero(np.atleast_1d(ctx.status)))
        obs, reward, terminated, truncated, info = env.step(action.detach().cpu().numpy()[0])
        score += float(reward)
        steps += 1
        max_abs_n = max(max_abs_n, abs(float(obs[1])))
    return {
        "controller": controller_name,
        "mu": mu,
        "score": score,
        "steps": steps,
        "lap_time": steps * float(env.unwrapped.cfg.dt),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "violation": bool(info.get("task", {}).get("violation", False)),
        "solver_failures": failures,
        "max_abs_n": max_abs_n,
        "s_end": float(obs[0]),
    }


def candidate_mu_sweep(seed: int, narrow: bool = False, ultra: bool = False) -> None:
    """Fine sweep the high-mu region using one fresh solver per point."""
    out = OUTPUT_ROOT / (
        "candidate_sweep_v6_ultra"
        if ultra
        else ("candidate_sweep_v5_narrow" if narrow else "candidate_sweep_v4")
    )
    out.mkdir(parents=True, exist_ok=False)
    cfg = build_cfg("smoke_v2b", seed)
    if ultra:
        values = [0.11395, 0.11396, 0.11397, 0.11398, 0.11399, 0.11400]
    elif narrow:
        values = [0.11380, 0.11390, 0.11395, 0.11400, 0.11405, 0.11410, 0.11420]
    else:
        values = [0.1115, 0.1120, 0.1125, 0.1130, 0.1140, 0.1150]
    rows = []
    for mu in values:
        row = fresh_fixed_mu_eval(cfg, mu)
        rows.append(row)
        print("[candidate] " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    safe = [r for r in rows if r["terminated"] and not r["violation"] and r["solver_failures"] == 0]
    best = max(safe, key=lambda r: r["score"])
    append_log(
        "高 μ 安全候选细扫",
        [
            f"每个点均使用全新 controller/solver；范围 μ={values[0]:.5f}–{values[-1]:.5f}。",
            f"安全点 {len(safe)}/{len(rows)}；最优 μ={best['mu']:.4f}，steps={best['steps']}，score={best['score']:.3f}。",
            f"原始结果：`{out.name}/results.csv`。",
        ],
    )


def asrti_mu_sweep(seed: int) -> None:
    """Check whether five-iteration AS-RTI removes the standard RTI discontinuities."""
    out = OUTPUT_ROOT / "candidate_sweep_v7_asrti"
    out.mkdir(parents=True, exist_ok=False)
    cfg = build_cfg("smoke_v2b", seed)
    values = [0.10, 0.11, 0.112, 0.113, 0.11399, 0.114, 0.12]
    rows = []
    for mu in values:
        row = fresh_fixed_mu_eval(cfg, mu, CONTROLLER_ASRTI)
        rows.append(row)
        print("[asrti] " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    safe = [r for r in rows if r["terminated"] and not r["violation"] and r["solver_failures"] == 0]
    append_log(
        "AS-RTI 五次迭代连续性扫描",
        [
            "控制器仍为 SQP-RTI 系列，但使用 `as_rti_level=0, as_rti_iter=5`。",
            f"安全点 {len(safe)}/{len(rows)}；原始结果：`candidate_sweep_v7_asrti/results.csv`。",
        ],
    )


def sqp_mu_sweep(seed: int, extended: bool = False) -> None:
    """Check mu continuity when each OCP solve uses converged full SQP."""
    out = OUTPUT_ROOT / (
        "candidate_sweep_v9_full_sqp_extended"
        if extended
        else "candidate_sweep_v8_full_sqp"
    )
    out.mkdir(parents=True, exist_ok=False)
    cfg = build_cfg("smoke_v2b", seed)
    values = [0.13, 0.14, 0.15, 0.16, 0.18, 0.20] if extended else [0.08, 0.09, 0.10, 0.11, 0.12]
    rows = []
    for mu in values:
        row = fresh_fixed_mu_eval(cfg, mu, CONTROLLER_SQP)
        rows.append(row)
        print("[full-sqp] " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    safe = [r for r in rows if r["terminated"] and not r["violation"] and r["solver_failures"] == 0]
    append_log(
        "完整 SQP 的 μ 连续性扫描",
        [
            "Frenet MPCC 数学模型与 μ-only 接口不变；在线求解改为完整 SQP。",
            f"安全点 {len(safe)}/{len(rows)}；原始结果：`{out.name}/results.csv`。",
        ],
    )


def train(mode: str, seed: int, num_threads: int) -> None:
    out = OUTPUT_ROOT / mode
    out.mkdir(parents=True, exist_ok=False)
    baseline_path = OUTPUT_ROOT / "baseline_sweep_v2" / "results.json"
    if not baseline_path.exists():
        raise FileNotFoundError("run --mode sweep before training")
    cfg = build_cfg(mode, seed)
    controller_name = (
        CONTROLLER_SQP_WIDE
        if mode in ("smoke_v10_sqp", "formal_v10_sqp")
        else CONTROLLER
    )
    cfg.controller = controller_name
    run_config = {
        "mode": mode,
        "controller": controller_name,
        "solver": "SQP" if controller_name == CONTROLLER_SQP_WIDE else "SQP_RTI",
        "learnable_parameters": ["mu"],
        "reward": asdict(REWARD),
        "run": _jsonable(asdict(cfg)),
        "num_threads_batch_solver": num_threads,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    append_log(
        f"启动 {mode}",
        [
            f"输出：`{mode}/`；seed={seed}；环境步={cfg.trainer.train_steps}。",
            f"控制器：Frenet MPCC v2，`nlp_solver={run_config['solver']}`；仅 μ 可学习，其余 MPCC 权重为默认值。",
            f"SAC-FOP：variant=fop，batch={cfg.trainer.batch_size}，update_freq={cfg.trainer.update_freq}，train_start={cfg.trainer.train_start}。",
            "奖励精确为 `120*ds - 186*dt + 30*completion - 150*violation`。",
        ],
    )

    trainer_cls = (
        Exp09LapConstantTrainer
        if mode in (
            "smoke_v2",
            "smoke_v2b",
            "smoke_v3",
            "smoke_v3b",
            "smoke_v10_sqp",
            "formal_v2",
            "formal_v10_sqp",
        )
        else Exp09Trainer
    )
    trainer = trainer_cls(
        cfg=cfg.trainer,
        val_env=make_env(cfg, render_mode="rgb_array"),
        train_env=make_env(cfg),
        controller=create_controller(
            controller_name,
            default_controller_code_path(),
            num_threads_batch_solver=num_threads,
        ),
        output_path=out,
        device=torch.device("cpu"),
        dtype=torch.float32,
        extractor_cls=cfg.extractor,
    )
    init_run(trainer, cfg, out)
    started = time.time()
    final_score = trainer.run()
    elapsed = time.time() - started
    timing = {
        "wall_time_s": elapsed,
        "train_steps": cfg.trainer.train_steps,
        "final_score": final_score,
        "ms_per_env_step": elapsed / cfg.trainer.train_steps * 1_000.0,
    }
    (out / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    analysis = analyse_training(out, baseline_path)
    if isinstance(trainer.pi, LapConstantMuActor):
        ref = trainer.pi.param_distribution.loc
        dummy = torch.zeros(
            1,
            int(np.prod(trainer.train_env.observation_space.shape)),
            dtype=ref.dtype,
            device=ref.device,
        )
        with torch.no_grad():
            greedy = HierachicalMPCActor.forward(
                trainer.pi, dummy, None, deterministic=True, only_param=True
            )
        greedy_mu = float(greedy.param.detach().cpu().numpy().reshape(-1)[0])
        fresh = fresh_fixed_mu_eval(cfg, greedy_mu, controller_name)
        (out / "fresh_greedy_eval.json").write_text(
            json.dumps(fresh, indent=2), encoding="utf-8"
        )
        analysis["fresh_greedy_eval"] = fresh
        base = analysis["baseline"]
        analysis["beats_pure_mpcc"] = bool(
            fresh["score"] > base["score"]
            and fresh["steps"] < base["steps"]
            and fresh["terminated"]
            and not fresh["violation"]
            and fresh["solver_failures"] == 0
        )
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    final = analysis.get("final_validation", {})
    append_log(
        f"完成 {mode}",
        [
            f"耗时 {elapsed / 60:.1f} 分钟（{timing['ms_per_env_step']:.0f} ms/环境步）。",
            f"最终验证：score={final.get('score')}，steps={final.get('steps')}，success={final.get('success')}，violation={final.get('violation')}。",
            f"是否同时以 score、圈时和安全性优于纯 MPCC：`{analysis.get('beats_pure_mpcc')}`。",
            f"训练 episode success={analysis.get('train_success_rate')}，violation={analysis.get('train_violation_rate')}。",
            f"求解失败样本最大占比={analysis.get('masked_samples_max')}，零 d(u)/d(mu) 平均占比={analysis.get('zero_dudp_mean')}。",
            f"机器可读分析：`{mode}/analysis.json`。",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=(
            "sweep",
            "candidate_sweep",
            "candidate_sweep_narrow",
            "candidate_sweep_ultra",
            "candidate_sweep_asrti",
            "candidate_sweep_sqp",
            "candidate_sweep_sqp_extended",
            "smoke_v1",
            "smoke_v2",
            "smoke_v2b",
            "smoke_v3",
            "smoke_v3b",
            "smoke_v10_sqp",
            "formal_v1",
            "formal_v2",
            "formal_v10_sqp",
        ),
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=2, help="Episodes per mu in sweep mode.")
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args()
    if args.mode == "sweep":
        fixed_mu_sweep(args.seed, args.episodes)
    elif args.mode == "candidate_sweep":
        candidate_mu_sweep(args.seed)
    elif args.mode == "candidate_sweep_narrow":
        candidate_mu_sweep(args.seed, narrow=True)
    elif args.mode == "candidate_sweep_ultra":
        candidate_mu_sweep(args.seed, ultra=True)
    elif args.mode == "candidate_sweep_asrti":
        asrti_mu_sweep(args.seed)
    elif args.mode == "candidate_sweep_sqp":
        sqp_mu_sweep(args.seed)
    elif args.mode == "candidate_sweep_sqp_extended":
        sqp_mu_sweep(args.seed, extended=True)
    else:
        train(args.mode, args.seed, args.num_threads)


if __name__ == "__main__":
    main()
