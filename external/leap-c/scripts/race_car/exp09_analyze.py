#!/usr/bin/env python3
"""Create read-only plots and a summary for the interrupted exp09 experiment.

This script never constructs an environment, controller, or trainer.  It only
reads CSV/JSON artifacts already present under output/exp09_mpcc_mu.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PURE_MPCC_STEPS = 385.0
PURE_MPCC_SCORE = -116.34116854222209
REQUESTED_STEPS = 50_000


def read_csv(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = {}
            for key, value in raw.items():
                if value is None:
                    row[key] = value
                    continue
                stripped = value.strip()
                if stripped.lower() in {"true", "false"}:
                    row[key] = stripped.lower() == "true"
                    continue
                try:
                    row[key] = float(stripped)
                except ValueError:
                    row[key] = stripped
            rows.append(row)
    return rows


def arr(rows: list[dict[str, object]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows], dtype=float)


def safe(row: dict[str, object]) -> bool:
    return bool(row.get("terminated", False)) and not bool(row.get("violation", False))


def setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_validation(root: Path, out: Path) -> None:
    runs = [
        ("smoke_v1", "RTI/state policy", "#4C78A8", "--"),
        ("smoke_v2b", "RTI/lap policy, seed 0", "#72B7B2", "--"),
        ("smoke_v3b", "RTI/lap policy, seed 1", "#54A24B", "--"),
        ("smoke_v10_sqp", "full SQP smoke", "#F58518", "-"),
        ("formal_v10_sqp", "full SQP formal (interrupted)", "#E45756", "-"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 10.5), sharex=True)
    for dirname, label, color, linestyle in runs:
        vals = read_csv(root / dirname / "val_log.csv")
        policies = read_csv(root / dirname / "val_policy_log.csv")
        if not vals or not policies:
            continue
        x = arr(vals, "timestamp")
        axes[0].plot(x, arr(vals, "length"), marker="o", ms=4, label=label, color=color, ls=linestyle)
        axes[1].plot(x, arr(vals, "score"), marker="o", ms=4, label=label, color=color, ls=linestyle)
        axes[2].plot(arr(policies, "timestamp"), arr(policies, "mu"), marker="o", ms=4, label=label, color=color, ls=linestyle)

    axes[0].axhline(PURE_MPCC_STEPS, color="black", lw=1.2, ls=":", label="pure MPCC: 385 steps")
    axes[1].axhline(PURE_MPCC_SCORE, color="black", lw=1.2, ls=":", label="pure MPCC: -116.34")
    axes[2].axhline(0.10, color="black", lw=1.2, ls=":", label="default mu=0.10")
    axes[0].set_ylabel("validation steps (lower is better)")
    axes[1].set_ylabel("hybrid score (higher is better)")
    axes[2].set_ylabel("greedy policy mu")
    axes[2].set_xlabel("environment steps")
    axes[0].set_title("Validation history from completed and interrupted runs")
    axes[0].legend(ncol=2, fontsize=8, loc="best")
    axes[1].legend(fontsize=8, loc="best")
    axes[2].legend(fontsize=8, loc="best")
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "validation_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_fixed_mu(root: Path, out: Path) -> None:
    rti_files = [
        root / "baseline_sweep_v2" / "results.csv",
        root / "candidate_sweep_v4" / "results.csv",
        root / "candidate_sweep_v5_narrow" / "results.csv",
        root / "candidate_sweep_v6_ultra" / "results.csv",
    ]
    sqp_files = [
        root / "candidate_sweep_v8_full_sqp" / "results.csv",
        root / "candidate_sweep_v9_full_sqp_extended" / "results.csv",
    ]
    rti = [row for path in rti_files for row in read_csv(path)]
    sqp = sorted([row for path in sqp_files for row in read_csv(path)], key=lambda row: float(row["mu"]))
    rti_safe = [row for row in rti if safe(row)]
    rti_bad = [row for row in rti if not safe(row)]
    sqp_clean = [row for row in sqp if safe(row) and float(row.get("solver_failures", 0.0)) == 0]
    sqp_warn = [row for row in sqp if safe(row) and float(row.get("solver_failures", 0.0)) > 0]

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 8.5), sharex=True)
    for ax, metric, ylabel, bad_y in [
        (axes[0], "steps", "successful lap steps (lower is better)", 402.0),
        (axes[1], "score", "hybrid score (higher is better)", -174.0),
    ]:
        ax.scatter(arr(rti_safe, "mu"), arr(rti_safe, metric), s=32, color="#4C78A8", alpha=0.8, label="SQP-RTI safe")
        ax.scatter(arr(rti_bad, "mu"), np.full(len(rti_bad), bad_y), marker="x", s=60, lw=2, color="#E45756", label="SQP-RTI violation/timeout")
        ax.plot(arr(sqp_clean, "mu"), arr(sqp_clean, metric), marker="o", color="#54A24B", lw=2, label="full SQP, 0 failures")
        ax.scatter(arr(sqp_warn, "mu"), arr(sqp_warn, metric), facecolors="none", edgecolors="#F58518", s=75, lw=2, label="full SQP, solver failures")
        ax.set_ylabel(ylabel)
    axes[0].axhline(PURE_MPCC_STEPS, color="black", lw=1.2, ls=":", label="pure MPCC at mu=0.10")
    axes[1].axhline(PURE_MPCC_SCORE, color="black", lw=1.2, ls=":", label="pure MPCC at mu=0.10")
    axes[0].set_ylim(370, 405)
    axes[1].set_ylim(-180, -60)
    axes[1].set_xlabel("fixed mu")
    axes[0].set_title("Fixed-mu landscape: RTI discontinuity versus full-SQP trend")
    axes[0].text(0.111, 403.2, "red crosses are placed at the plot edge; their lap metrics are invalid", color="#E45756", fontsize=8)
    axes[0].legend(ncol=2, fontsize=8, loc="best")
    axes[1].legend(ncol=2, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out / "fixed_mu_landscape.png", bbox_inches="tight")
    plt.close(fig)

    ultra = read_csv(root / "candidate_sweep_v6_ultra" / "results.csv")
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    good = [row for row in ultra if safe(row)]
    bad = [row for row in ultra if not safe(row)]
    ax.plot(arr(good, "mu"), arr(good, "steps"), marker="o", ls="none", color="#4C78A8", label="safe completion")
    ax.scatter(arr(bad, "mu"), np.full(len(bad), 387.0), marker="x", s=100, lw=2.5, color="#E45756", label="violation (actual stop: 26 steps)")
    for row in ultra:
        text = "unsafe" if not safe(row) else f"{int(float(row['steps']))}"
        ax.annotate(text, (float(row["mu"]), 387.0 if not safe(row) else float(row["steps"])), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.set_ylim(380.5, 389)
    ax.set_xlabel("fixed mu")
    ax.set_ylabel("lap steps")
    ax.set_title("SQP-RTI ultra-fine sweep: a 1e-5 mu change flips safety")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "rti_discontinuity.png", bbox_inches="tight")
    plt.close(fig)


def plot_training_signal(root: Path, out: Path) -> None:
    formal = read_csv(root / "formal_v10_sqp" / "train_episode_log.csv")
    smoke = read_csv(root / "smoke_v10_sqp" / "train_episode_log.csv")
    fixed = read_csv(root / "candidate_sweep_v8_full_sqp" / "results.csv") + read_csv(
        root / "candidate_sweep_v9_full_sqp_extended" / "results.csv"
    )
    fixed = sorted(fixed, key=lambda row: float(row["mu"]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for rows, label, color, alpha in [
        (formal, "formal training episodes", "#4C78A8", 0.65),
        (smoke, "smoke training episodes", "#F58518", 0.75),
    ]:
        if rows:
            axes[0].scatter(arr(rows, "mu"), arr(rows, "steps"), s=24, alpha=alpha, color=color, label=label)
            axes[1].scatter(arr(rows, "mu"), arr(rows, "lap_return"), s=24, alpha=alpha, color=color, label=label)
    axes[0].plot(arr(fixed, "mu"), arr(fixed, "steps"), color="#54A24B", marker="o", lw=2, label="fixed-mu full SQP")
    axes[1].plot(arr(fixed, "mu"), arr(fixed, "score"), color="#54A24B", marker="o", lw=2, label="fixed-mu full SQP")
    axes[0].axhline(PURE_MPCC_STEPS, color="black", ls=":", lw=1)
    axes[1].axhline(PURE_MPCC_SCORE, color="black", ls=":", lw=1)
    axes[0].set_xlabel("episode mu")
    axes[1].set_xlabel("episode mu")
    axes[0].set_ylabel("episode steps")
    axes[1].set_ylabel("episode hybrid return")
    axes[0].set_title("Training data contains the high-mu speed signal")
    axes[1].set_title("Higher mu generally gives a better return")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "training_mu_signal.png", bbox_inches="tight")
    plt.close(fig)


def plot_gradient_health(root: Path, out: Path) -> None:
    loss = read_csv(root / "formal_v10_sqp" / "loss_log.csv")
    policy = read_csv(root / "formal_v10_sqp" / "val_policy_log.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 7.2), sharex=False)
    axes[0].plot(arr(loss, "timestamp"), 100 * arr(loss, "zero_dudp_perc"), color="#E45756", lw=1.8, label="zero d(u)/d(mu)")
    axes[0].plot(arr(loss, "timestamp"), 100 * arr(loss, "masked_samples_perc"), color="#F58518", lw=1.5, label="masked solver samples")
    axes[0].set_ylabel("samples (%)")
    axes[0].set_xlabel("environment steps")
    axes[0].set_title("FOP gradient health during the interrupted formal run")
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(-0.2, 101)

    axes[1].plot(arr(policy, "timestamp"), arr(policy, "mu"), marker="o", color="#4C78A8", lw=2, label="greedy mu")
    axes[1].axhline(0.10, color="black", ls=":", lw=1.2, label="initial/default mu")
    axes[1].axhspan(0.14, 0.16, color="#54A24B", alpha=0.15, label="clean fast region in fixed sweep")
    axes[1].set_xlabel("environment steps")
    axes[1].set_ylabel("greedy policy mu")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "gradient_health.png", bbox_inches="tight")
    plt.close(fig)


def group_stats(rows: list[dict[str, object]], predicate) -> dict[str, float | int | None]:
    selected = [row for row in rows if predicate(float(row["mu"]))]
    if not selected:
        return {"episodes": 0, "mean_steps": None, "mean_return": None}
    return {
        "episodes": len(selected),
        "mean_steps": float(np.mean(arr(selected, "steps"))),
        "mean_return": float(np.mean(arr(selected, "lap_return"))),
    }


def build_summary(root: Path) -> dict[str, object]:
    vals = read_csv(root / "formal_v10_sqp" / "val_log.csv")
    policy = read_csv(root / "formal_v10_sqp" / "val_policy_log.csv")
    episodes = read_csv(root / "formal_v10_sqp" / "train_episode_log.csv")
    loss = read_csv(root / "formal_v10_sqp" / "loss_log.csv")
    final = vals[-1]
    initial = vals[0]
    best_score = max(vals, key=lambda row: float(row["score"]))
    best_steps = min(vals, key=lambda row: float(row["length"]))
    completed_steps = int(float(final["timestamp"]))
    return {
        "status": "interrupted_by_user",
        "requested_environment_steps": REQUESTED_STEPS,
        "last_complete_validation_step": completed_steps,
        "completion_fraction": completed_steps / REQUESTED_STEPS,
        "reward": "120*ds - 186*dt + 30*completion - 150*violation",
        "learnable_parameters": ["mu"],
        "pure_mpcc_reference": {"steps": PURE_MPCC_STEPS, "score": PURE_MPCC_SCORE, "solver": "SQP_RTI"},
        "formal_initial": {
            "step": int(float(initial["timestamp"])),
            "steps": float(initial["length"]),
            "score": float(initial["score"]),
            "mu": float(policy[0]["mu"]),
        },
        "formal_best_score": {
            "step": int(float(best_score["timestamp"])),
            "steps": float(best_score["length"]),
            "score": float(best_score["score"]),
        },
        "formal_best_lap": {
            "step": int(float(best_steps["timestamp"])),
            "steps": float(best_steps["length"]),
            "score": float(best_steps["score"]),
        },
        "formal_final": {
            "step": completed_steps,
            "steps": float(final["length"]),
            "score": float(final["score"]),
            "mu": float(policy[-1]["mu"]),
            "terminated": bool(final["terminated"]),
            "violation": float(final["violation"]),
        },
        "formal_vs_pure_mpcc_final": {
            "extra_steps": float(final["length"]) - PURE_MPCC_STEPS,
            "score_delta": float(final["score"]) - PURE_MPCC_SCORE,
            "outperformed": float(final["length"]) < PURE_MPCC_STEPS and float(final["score"]) > PURE_MPCC_SCORE,
        },
        "training_episodes": len(episodes),
        "training_success_rate": float(np.mean(arr(episodes, "success"))),
        "training_violation_rate": float(np.mean(arr(episodes, "violation"))),
        "low_mu_training": group_stats(episodes, lambda mu: mu <= 0.10),
        "high_mu_training": group_stats(episodes, lambda mu: mu >= 0.14),
        "gradient_health": {
            "mean_zero_dudp_fraction": float(np.mean(arr(loss, "zero_dudp_perc"))),
            "min_zero_dudp_fraction": float(np.min(arr(loss, "zero_dudp_perc"))),
            "mean_masked_fraction": float(np.mean(arr(loss, "masked_samples_perc"))),
            "max_masked_fraction": float(np.max(arr(loss, "masked_samples_perc"))),
        },
    }


def write_report(summary: dict[str, object], out: Path) -> None:
    initial = summary["formal_initial"]
    best = summary["formal_best_score"]
    final = summary["formal_final"]
    delta = summary["formal_vs_pure_mpcc_final"]
    grad = summary["gradient_health"]
    low = summary["low_mu_training"]
    high = summary["high_mu_training"]
    report = f"""# exp09 已有结果分析（实验已中断）

- 状态：按用户要求中断；未再启动训练。最后完整验证点为 {final['step']:,}/{REQUESTED_STEPS:,}（{100 * summary['completion_fraction']:.0f}%）。
- 正式运行从 `mu={initial['mu']:.6f}`、{initial['steps']:.0f} steps、score={initial['score']:.3f} 开始。
- 正式运行最好 score 出现在 {best['step']:,} 步：{best['steps']:.0f} steps、score={best['score']:.3f}。
- 中断前最后验证：`mu={final['mu']:.6f}`、{final['steps']:.0f} steps、score={final['score']:.3f}，成功完赛且无 violation。
- 相对纯 SQP-RTI MPCC（385 steps、score={PURE_MPCC_SCORE:.3f}），最后结果慢 {delta['extra_steps']:.0f} steps，score 低 {abs(delta['score_delta']):.3f}；没有达到“优于纯 MPCC”的目标。

## 诊断结论

1. full-SQP 固定参数扫描显示清晰的正确趋势：`mu=0.08 -> 0.16` 时圈速从 398 改善至 381 steps，score 从 -163.171 改善至 -99.293；因此奖励排序和环境数据本身能够表达“更高 mu 更优”。
2. 正式 SAC-FOP 的 greedy mu 却从 {initial['mu']:.6f} 降至 {final['mu']:.6f}，方向与固定参数扫描相反。它在 5k 步只有短暂改善，之后退化。
3. FOP 梯度几乎失活：`zero_dudp_perc` 平均 {100 * grad['mean_zero_dudp_fraction']:.2f}%（最低仍为 {100 * grad['min_zero_dudp_fraction']:.2f}%）。求解失败 mask 平均仅 {100 * grad['mean_masked_fraction']:.3f}%、最大 {100 * grad['max_masked_fraction']:.3f}%，所以主要瓶颈不是样本被 solver-failure mask，而是大多数样本的控制量对 mu 的可用导数为零。
4. 训练集也保留了奖励趋势：低 mu（<=0.10）共 {low['episodes']} 圈，平均 {low['mean_steps']:.2f} steps / return {low['mean_return']:.2f}；高 mu（>=0.14）共 {high['episodes']} 圈，平均 {high['mean_steps']:.2f} steps / return {high['mean_return']:.2f}。critic 能看到高 mu 样本，但 actor 的 FOP 更新没有稳定利用该信号。
5. 原 SQP-RTI 基线在 `mu=0.11398` 安全、`0.11399` 违规、`0.11400` 又安全，说明其参数响应有数值不连续性；full-SQP 消除了训练区间内的大部分不连续性，却没有消除上述梯度失活。

## 图表

- `validation_overview.png`：各次已有训练的验证圈速、score 和 greedy mu。
- `fixed_mu_landscape.png`：SQP-RTI 与 full-SQP 的固定 mu 性能/安全性对比。
- `rti_discontinuity.png`：SQP-RTI 在 1e-5 尺度上的安全性跳变。
- `training_mu_signal.png`：训练 episode 与固定参数扫描中的 mu—性能关系。
- `gradient_health.png`：正式运行的 FOP 导数健康度及 greedy mu 演化。

机器可读统计见 `summary.json`。所有结论仅使用中断前已经生成的文件。
"""
    (out / "ANALYSIS.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("output/exp09_mpcc_mu"),
        help="existing exp09 output directory",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_validation(root, out)
    plot_fixed_mu(root, out)
    plot_training_signal(root, out)
    plot_gradient_health(root, out)
    summary = build_summary(root)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(summary, out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
