# Exp12: SAC-FOP + differentiable MPCC

Exp12 从 exp11 handoff 第 10 节步骤 A 继续，不重新分析前序结论。代码只在
`scripts/exp12/`，实验产物只在 `output/exp12/`。

## 最终状态

- 步骤 A--G 已执行并记录。
- primary acceptance：所有 plant sub-step 满足 `max|n| <= 0.17 m`、完成一圈、
  无 timeout、solver failure 或 fallback。`0.12 m` 与 `|a_lat| > 4 m/s^2`
  仅报告，不作为本轮 hard gate。
- 33 点真实 fixed-MPCC scan 的最佳安全基线：`mu=0.1169`，
  `6.696231161846235 s`。
- 选中策略：`output/exp12/r1/step_f_qonly_lr3e4/ckpts/300_pi.ckpt`；
  单圈 `6.448434373482803 s`，快 `247.797 ms`（`3.7005%`），且 nominal
  三个配对初态均安全并快于 fixed baseline。
- 完整链式导数 FD gate 通过：smooth-state sign agreement `98.61%`，中位相对误差
  `1.89%`，相关系数 `0.9586`；显式因子
  `-dQ/du · du/dmu` 与 autograd 的最大相对误差 `2.05e-8`。
- 鲁棒性优势**未建立**：15-lap 参数扰动集中，learned acceptable rate 为 `20%`，
  fixed baseline 为 `60%`。因此只声称 nominal 圈速目标达成。

权威机器可读汇总：`output/exp12/step_g/final_summary.json`。

## 关键脚本

- `acceptance.py`：统一 hard-max acceptance 语义。
- `baseline.py`、`continuous_mu_oracle.py`：fixed baseline 与连续参数 oracle。
- `collect_pair_dataset.py`：同状态 directional-pair 数据集。
- `smoke.py`：SAC-FOP 训练，actor 输出状态相关 `mu`，并绑定训练前 FD verdict。
- `audit_actor_chain.py`：验证完整链 `dL_Q/dmu = -dQ/du · du/dmu`。
- `test_diff_mpc_scalar_qp.py`：底层可微 QP 灵敏度基准。
- `evaluate.py`：配对初态及参数扰动评估。
- `summarize_critic_only.py`、`summarize_final.py`：critic ablation 和最终审计。
- `checks.py`：熵、Bellman target、奖励、warm-start 与 box-invariance 集成检查。

## 最终审计

在 leap-c 根目录、项目虚拟环境中运行：

```bash
/home/shuyan/thesis/.venv/bin/python -m py_compile scripts/exp12/*.py
/home/shuyan/thesis/.venv/bin/python scripts/exp12/test_acceptance_semantics.py
/home/shuyan/thesis/.venv/bin/python scripts/exp12/checks.py
/home/shuyan/thesis/.venv/bin/python scripts/exp12/summarize_final.py
```

`summarize_final.py` 只读取已记录 artifact，并用硬断言检查 scalar-QP、训练前/后
full-chain FD gate、critic 分支选择、选中圈的 hard safety 和 nominal 3/3 配对优势。

## 文档索引

- 总操作日志：`output/exp12/EXPERIMENT_LOG.md`
- A--C：`output/exp12/docs/01_*.md` 至 `04_*.md`
- D 数据集：`output/exp12/docs/05_step_d_pair_dataset.md`
- E critic-only：`output/exp12/docs/06_step_e_critic_only.md`
- F actor 与梯度：`output/exp12/docs/07_step_f_actor_and_gradient.md`
- G benchmark：`output/exp12/docs/08_step_g_final_benchmark.md`
- 机理讨论与 Pacejka/model-mismatch 后续计划：
  `output/exp12/docs/09_discussion_and_robustness_plan.md`
