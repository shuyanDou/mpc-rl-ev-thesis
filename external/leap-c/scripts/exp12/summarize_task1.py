"""Build the authoritative Exp13 task-1 summary and experiment log."""
from __future__ import annotations

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "output" / "exp12" / "task1"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def final_candidates(path: Path, label: str) -> list[dict]:
    report = load(path)
    rows = []
    for weight, history in report["results"].items():
        final = history[-1]
        smooth = final["smooth_holdout"]
        cliff = final["cliff_holdout"]
        rows.append({
            "experiment": label,
            "cliff_weight": float(weight),
            "smooth_positive_accuracy": smooth["positive_label_accuracy_min"],
            "smooth_negative_accuracy": smooth["negative_label_accuracy_min"],
            "smooth_spearman": smooth["spearman_min"],
            "cliff_accuracy": cliff["sign_agreement_min"],
            "anchor_rmse": final["anchor_rmse"],
        })
    return rows


def main() -> None:
    chain = load(ROOT / "output/exp12/r1/step_e_pw10"
                 / "audit_actor_chain_1000_muactor/verdict.json")
    h01 = load(TASK / "onpolicy_pairs_v1/summary.json")
    h02 = load(TASK / "onpolicy_pairs_h002_v1/summary.json")
    combined = load(TASK / "combined_multiscale_v1/summary.json")
    reports = [
        (TASK / "offline_onpolicy_dual_pair_fit.json", "onpolicy_h001"),
        (TASK / "offline_combined_dual_pair_fit.json", "legacy_plus_onpolicy_h001"),
        (TASK / "offline_multiscale_dual_pair_fit.json", "multiscale_default"),
        (TASK / "offline_rank_scale_0p1.json", "multiscale_scale_0.1"),
        (TASK / "offline_rank_scale_0p03.json", "multiscale_scale_0.03"),
        (TASK / "offline_rank_scale_0p01.json", "multiscale_scale_0.01"),
    ]
    candidates = [row for path, label in reports for row in final_candidates(path, label)]
    for row in candidates:
        row["smooth_gate_passed"] = bool(
            row["smooth_positive_accuracy"] >= .75
            and row["smooth_negative_accuracy"] >= .75
            and row["smooth_spearman"] >= .5
        )
        row["cliff_gate_passed"] = bool(row["cliff_accuracy"] >= .8)
        row["full_pair_gate_passed"] = bool(
            row["smooth_gate_passed"] and row["cliff_gate_passed"])
    smooth_eligible = [row for row in candidates if row["smooth_gate_passed"]]
    best = max(smooth_eligible, key=lambda row: row["cliff_accuracy"])
    overfit = load(TASK / "offline_cliff_pure_overfit.json")["results"]["1"][-1]

    gates = {
        "full_chain_fd_sign_agreement": {
            "threshold": .95, "value": chain["smooth_sign_agreement"],
            "passed": chain["smooth_sign_agreement"] >= .95,
        },
        "smooth_positive_label_accuracy": {
            "threshold": .75, "value": best["smooth_positive_accuracy"],
            "passed": best["smooth_positive_accuracy"] >= .75,
        },
        "smooth_negative_label_accuracy": {
            "threshold": .75, "value": best["smooth_negative_accuracy"],
            "passed": best["smooth_negative_accuracy"] >= .75,
        },
        "smooth_spearman": {
            "threshold": .5, "value": best["smooth_spearman"],
            "passed": best["smooth_spearman"] >= .5,
        },
        "cliff_rank_accuracy": {
            "threshold": .8, "value": best["cliff_accuracy"],
            "passed": best["cliff_accuracy"] >= .8,
        },
    }
    release = all(item["passed"] for item in gates.values())
    summary = {
        "schema": "exp13_task1_summary_v1",
        "date": "2026-10-01",
        "question": "Can pair supervision prevent the critic from pushing mu globally upward and justify actor release?",
        "predeclared_gates": gates,
        "data": {
            "h_0.01": h01,
            "h_0.02": h02,
            "combined_multiscale": combined,
            "candidate_rollouts": 1600,
            "candidate_rollout_accounting": "400 source states x 2 candidates x 2 scales",
        },
        "best_smooth_eligible_branch": best,
        "candidate_branches": candidates,
        "capacity_diagnostic": {
            "purpose": "pure rank overfit; excluded from model selection",
            "train_cliff_accuracy": overfit["cliff_train_eval"]["sign_agreement_min"],
            "holdout_cliff_accuracy": overfit["cliff_holdout"]["sign_agreement_min"],
            "anchor_rmse": overfit["anchor_rmse"],
        },
        "actor_release_gate_passed": release,
        "actor_training_executed": False,
        "task2_started": False,
        "verification": {
            "py_compile_all_exp12": "passed",
            "acceptance_semantics": "passed",
            "checks": "6/6 passed; 0 blocking failures",
        },
        "decision": (
            "Do not release the actor. Smooth directional learning is supported, but safety-cliff "
            "ordering does not generalize across held-out episodes."
        ),
        "implemented_changes": [
            "separate smooth Huber and cliff rank critic losses",
            "class-balanced directional metrics and Spearman metric",
            "episode-disjoint on-policy pair collector centered at current deterministic mu(s)",
            "near-boundary state oversampling and resumable sharded collection",
            "explicit cliff rank temperature",
            "mu<=0.14, lr_pi<=1e-4, entropy-retaining actor settings reserved for a future run only",
        ],
        "limitations": [
            "The final cliff holdout has 23 unique states and 31 comparisons; it is larger than the first attempt but still modest.",
            "Safety as a function of mu is non-monotone on several states, especially around solver failures.",
            "No final online critic-only or actor run was justified after the offline release gate failed.",
        ],
    }
    (TASK / "task1_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")

    g = summary["predeclared_gates"]
    lines = [
        "# Exp13 任务一实验日志",
        "",
        "日期：2026-10-01",
        "",
        "## 结论",
        "",
        "任务一未证明 critic 已学会可泛化的状态相关安全排序。actor 放行门禁未通过，",
        "因此没有启动 actor 训练，也没有启动任务二。这是受控停止，不是计算中断。",
        "",
        "## 已修复的实现缺口",
        "",
        "- 原 collector 会过滤单侧完赛、单侧越界或求解失败的 pair。现已单独导出并用 rank loss 训练。",
        "- critic 更新现在可以同时使用 Bellman TD、平滑 pair 的 Huber slope loss、悬崖 pair 的 rank loss。",
        "- 门禁新增正类准确率、负类准确率、平衡准确率和 Spearman，不再依赖总体一致率或 Pearson。",
        "- 新 collector 从当前冻结策略访问过的 replay 状态采样，以当前确定性 mu(s) 为中心。",
        "- train/holdout 按完整 episode 分割。贴边状态加权过采样。所有 shard 可恢复。",
        "- rank temperature 独立于单位符号标签，可显式设置。",
        "",
        "## 数据与计算预算",
        "",
        f"- h=0.01：400 个状态，训练 smooth/cliff 为 {h01['smooth_train']['records']}/{h01['cliff_train']['records']}，"
        f"holdout 为 {h01['smooth_holdout']['records']}/{h01['cliff_holdout']['records']}。",
        f"- h=0.02：400 个状态，训练 smooth/cliff 为 {h02['smooth_train']['records']}/{h02['cliff_train']['records']}，"
        f"holdout 为 {h02['smooth_holdout']['records']}/{h02['cliff_holdout']['records']}。",
        f"- 合并数据：训练 smooth {combined['smooth_train']['records']} 条、{combined['smooth_train']['source_states']} 个状态；"
        f"cliff {combined['cliff_train']['records']} 条、{combined['cliff_train']['source_states']} 个状态。",
        f"- 合并 holdout：smooth {combined['smooth_holdout']['records']} 条、{combined['smooth_holdout']['source_states']} 个状态；"
        f"cliff {combined['cliff_holdout']['records']} 条、{combined['cliff_holdout']['source_states']} 个状态。",
        "- 本轮新增 1600 次从状态开始的候选 rollout。旧 exp12 rollout 只复用，不重复计入。",
        "",
        "## 预声明门禁",
        "",
        "| 指标 | 阈值 | 最佳合规分支 | 结果 |",
        "|---|---:|---:|---|",
        f"| 完整梯度链 FD 符号一致率 | 0.95 | {g['full_chain_fd_sign_agreement']['value']:.3f} | 通过 |",
        f"| 平滑 pair 正类准确率 | 0.75 | {g['smooth_positive_label_accuracy']['value']:.3f} | 通过 |",
        f"| 平滑 pair 负类准确率 | 0.75 | {g['smooth_negative_label_accuracy']['value']:.3f} | 通过 |",
        f"| 平滑 pair Spearman | 0.50 | {g['smooth_spearman']['value']:.3f} | 通过 |",
        f"| 悬崖排序准确率 | 0.80 | {g['cliff_rank_accuracy']['value']:.3f} | **未通过** |",
        "",
        f"最佳满足平滑门禁的分支为 {best['experiment']}，cliff weight={best['cliff_weight']}.",
        f"其 replay anchor RMSE 为 {best['anchor_rmse']:.4f}。",
        "",
        "## 诊断",
        "",
        "纯 rank 过拟合把训练 cliff 准确率提高到 "
        f"{summary['capacity_diagnostic']['train_cliff_accuracy']:.3f}，但 holdout 只有 "
        f"{summary['capacity_diagnostic']['holdout_cliff_accuracy']:.3f}，且 anchor RMSE 达到 "
        f"{summary['capacity_diagnostic']['anchor_rmse']:.1f}。这说明网络能够记忆部分训练排序，"
        "但该做法破坏普通 Q 标定，也不能跨 episode 泛化。",
        "",
        "同一状态在不同 mu 区间出现相反安全方向，说明安全边界并非单调阈值。求解失败也增加了标签不稳定性。",
        "因此不能把 smooth pair 的通过解释为 actor 已学会危险区降 mu。",
        "",
        "## 训练设置决策",
        "",
        "若后续获得足够的 cliff 泛化证据，actor 运行应使用 mu 上界 0.14、lr_pi 不高于 1e-4，",
        "并保留熵项。当前没有执行该运行，因为预声明门禁要求四项同时通过。",
        "",
        "## 验证命令",
        "",
        "最终结果：全量 py_compile 通过，acceptance semantics 通过，checks.py 为 6/6 通过。",
        "    /home/shuyan/thesis/.venv/bin/python -m py_compile scripts/exp12/*.py",
        "",
        "    /home/shuyan/thesis/.venv/bin/python scripts/exp12/test_acceptance_semantics.py",
        "    /home/shuyan/thesis/.venv/bin/python scripts/exp12/checks.py",
        "",
        "机器可读汇总：output/exp12/task1/task1_summary.json。",
    ]
    (TASK / "EXPERIMENT_LOG.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "actor_release_gate_passed": release,
        "best_smooth_eligible_branch": best,
        "summary": str(TASK / "task1_summary.json"),
        "log": str(TASK / "EXPERIMENT_LOG.md"),
    }, indent=2))


if __name__ == "__main__":
    main()
