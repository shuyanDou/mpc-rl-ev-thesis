# Thesis Experiment Plan — race_car 之上的毕设执行清单

**作者:** Shuyan Dou · **创建:** 2026-06-22 (W8→W9 交界)
**配套文件:** [PROGRESS.md](PROGRESS.md) 是「周级别 / 高层」进度；本文件是「最小步骤 / 可勾选」的执行清单。
两者分工：PROGRESS.md 回答*这周做什么*，本文件回答*现在这一步具体敲什么、产出什么*。

> **怎么用这张表**
> 1. 永远只看「⏭ 你在这里」标记的那一个步骤，不要往后看。
> 2. 每个步骤都小到半天～一天，且**只有一个产出物**（一张图 / 一个 csv / 一个数 / 一段代码）。
> 3. 产出物存在了 = 这步 done，勾掉 `[x]`，把 ⏭ 往下移一格。
> 4. 不确定时，回到「完成信号」那一行——它说了什么算做完。

---

## 0. 全局地图：PR #295 已经给了你什么 vs 你要补什么

| 你毕设需要的东西 | PR #295 是否已有 | 你要做的 |
|---|---|---|
| 车辆模型 + Frenet MPC（Pure MPC baseline） | ✅ `run_planner_closed_loop.py` 已能跑完整圈 | 只需用统一 KPI 量一遍 |
| 策略 C：可微 MPC（梯度穿过求解器，SAC-FOP） | ✅ `run_sac_fop.py` 全套 | 真正训练 + 评估 |
| 策略 A：NN 设定 MPC 权重（SAC-ZOP, Gros&Zanon） | ✅ `run_sac_zop.py` 全套 | 真正训练 + 评估 |
| 鲁棒性实验（建模误差，RQ3） | ✅ `curriculum.py` stage 4/5/6 | 直接 `--stage 4/5` 跑 |
| 学习曲线绘图 | ✅ `plot_episode_stats.py` | 直接用 |
| **统一 KPI 评估台**（同一把尺量所有方法） | ❌ 没有 | **你来写**（M1，全程复用） |
| 策略 B：MPC 安全滤波器 | ❌ 没有 | 自己写（M6，可砍） |
| 策略 D：RL 学终端值函数 | ❌ 没有 | 自己写（M6，冲刺目标） |
| Pure RL baseline | ⚠️ 有 `sac.py` trainer | 最后做（M7） |

**一句话结论：** 你不是在「造平台」，平台已经在了。你在做的是**用一把统一的尺，把已有的几个方法量出来、比出来、写出来**。这正是 comparative study 的核心。

---

## 1. 主进度表（里程碑 M0–M7）

| 里程碑 | 内容 | 对应 RQ / 策略 | 状态 |
|---|---|---|---|
| **M0** | 收尾「理解」：梯度 aha + 读懂 trainer 数据流 | 背景理解 | ⏭ **进行中** |
| **M1** | 写统一 KPI 评估台，先量 Pure MPC baseline | Pure MPC + RQ1 基础设施 | ☐ |
| **M2** | 训练 + 评估 策略 C（SAC-FOP） | 策略 C / RQ1 | ☐ |
| **M3** | 训练 + 评估 策略 A（SAC-ZOP） | 策略 A / RQ1 | ☐ |
| **M4** | 三方对比（MPC vs C vs A）出主结果表+图 | RQ1 / RQ2 | ☐ |
| **M5** | 鲁棒性：mismatch / 扰动下重新量一遍 | RQ3 | ☐ |
| **M6** | 冲刺：策略 B 安全滤波器 / 策略 D 终端值 | 加分项 | ☐ |
| **M7** | Pure RL baseline（最后做） | 对照 | ☐ |

> **建议节奏（对齐 PROGRESS.md W8→W18）：** M0 半天 → M1 一天 → M2 占 W9（训练慢，挂后台）→ M3 占 W10 → M4 出第一张主结果图（里程碑★）→ M5 鲁棒性 → 写作穿插。M6/M7 是缓冲后才碰。

---

## 2. 详细步骤（每步 = 一个产出物）

格式：`[ ] 动作` → **命令/文件** → 📦 产出物 → ✅ 完成信号

### M0 — 收尾理解（半天，关闭「黑箱感」）

- [ ] **M0.1 ⏭ 梯度 aha（learning path Phase 4）**：算 `d(u0)/d(weight)`，用有限差分验证。
  - 文件：新建 notebook 或 `experiments/exp07_gradient_check.py`
  - 做法：取一个学习权重（如某个 `r`），autograd 求 `∂u0/∂r`，再用 `r±ε` 两次 solve 做有限差分，对比两者。
  - 📦 产出：一张/一段打印，显示 `analytic ≈ finite-diff`（相对误差 < 1e-3）。
  - ✅ 完成信号：你能一句话说清「梯度确实穿过了 acados 求解器」——这是策略 C 全部存在的理由。

- [ ] **M0.2 读懂 trainer 数据流（Phase 5 读代码，不跑）**：读 `torch/rl/mpc_actor.py` + `torch/rl/sac_fop.py` 主循环。
  - 📦 产出：在本文件末尾「附录 B」写 5 行：obs → NN → MPC 参数分布 → MPC.solve → action → env → reward → 回传梯度。
  - ✅ 完成信号：能指出「策略 A 和策略 C 在代码里差在哪一行」（梯度在 ZOP 停在参数、在 FOP 穿过 solve）。

### M1 — 统一 KPI 评估台（一天，全程复用，最重要的基础设施）

- [ ] **M1.1 定义 KPI 函数**：吃一条闭环轨迹（state/action/solve_time/status 序列），吐一个 dict。
  - 文件：新建 `experiments/eval/kpis.py`
  - 至少这几个 KPI（覆盖 RQ1 的五个维度）：
    - `lap_time_s`（性能）
    - `n_rms_m`, `n_max_m`（横向跟踪误差，n=偏离中心线）
    - `viol_rate`（出界步数比例）+ `success`（是否跑完一圈）
    - `solve_ms_mean`, `solve_ms_p95`（计算时间）
  - 📦 产出：`kpis.py` + 对一条已有 baseline 轨迹打印出的 KPI dict。
  - ✅ 完成信号：函数能跑、数值合理（lap_time 和你 exp06 baseline 的 6.54s 量级一致）。

- [ ] **M1.2 固定评估协议 + 跑 Pure MPC baseline**：用固定 N 个 seed（如 5 个）跑 `run_planner_closed_loop.py`，每条轨迹过 `kpis.py`，汇总成表。
  - 文件：新建 `experiments/eval/run_eval.py`（吃一个 controller，跑 N seeds，存 csv）
  - 📦 产出：`output/eval/pure_mpc/kpis.csv`（每行一个 seed）+ 一张轨迹叠加图。
  - ✅ 完成信号：csv 里有 5 行，均值/方差能算——这就是你论文里 Pure MPC 那一列。

### M2 — 策略 C：SAC-FOP（W9，训练慢，挂后台）

- [ ] **M2.1 GPU 冒烟**：先确认能在 CUDA 上学起来（之前 smoke 是硬编码 cpu）。
  - 命令：`python scripts/race_car/run_sac_fop.py --controller race_car --variant fop --stage 1 --device cuda:0 --seed 0 --max-steps 4000`（先小步数试，确认不崩、q_loss 下降即可 Ctrl-C）
  - 📦 产出：终端日志显示 q_loss 下降、写出 checkpoint。
  - ✅ 完成信号：在 GPU 上能正常前进，不报 device mismatch。
  - ⚠️ 注意：MPC 求解是 acados CPU-bound，GPU 主要加速 NN；整体仍偏慢，**务必挂后台 + 夜里跑 + checkpoint**。

- [ ] **M2.2 stage 1 正式训练（sanity：progress reward, plant==model）**：先证明在最简设定能学好。
  - 命令：同上去掉 `--max-steps` 限制，用默认 `train_steps`（500k，按需调小），后台跑。
  - 📦 产出：`output/.../train_episode_log.csv` + `plot_episode_stats.py` 出的学习曲线 png（lap_time 下降 / success 上升）。
  - ✅ 完成信号：success rate 明显上升、lap_time 明显下降——策略 C 真的在学。

- [ ] **M2.3 stage 4 正式训练（mismatch：真实主结果设定）**：`--stage 4`，这是你论文要报的那个数。
  - 📦 产出：stage 4 的学习曲线 + checkpoint。
  - ✅ 完成信号：mismatch 下也学起来（可能比 stage 1 慢/低，正常）。

- [ ] **M2.4 用 M1 的尺评估策略 C**：把训练好的 policy 套进 `run_eval.py`，5 seeds。
  - 📦 产出：`output/eval/sac_fop/kpis.csv`。
  - ✅ 完成信号：拿到了策略 C 那一列 KPI。

### M3 — 策略 A：SAC-ZOP（W10，结构和 M2 完全对称）

- [ ] **M3.1 冒烟** → `run_sac_zop.py ... --device cuda:0`。📦 日志学起来。
- [ ] **M3.2 正式训练 stage 1 + stage 4**。📦 学习曲线 + checkpoint。
- [ ] **M3.3 评估**（同一把尺）。📦 `output/eval/sac_zop/kpis.csv`。
  - ✅ 完成信号：拿到策略 A 那一列；A 和 C 现在可比了。

### M4 — 三方对比（出第一张主结果，★里程碑）

- [ ] **M4.1 合并 KPI 总表**：把 `pure_mpc / sac_fop / sac_zop` 三个 kpis.csv 拼成一张大表（均值±std）。
  - 文件：`experiments/eval/make_comparison_table.py`
  - 📦 产出：`output/eval/comparison_table.csv` + 一张「方法 × KPI」的条形图/表格图（可直接进论文）。
- [ ] **M4.2 轨迹叠加图**：同一条赛道上画 MPC / C / A 三条线。📦 `output/eval/trajectories_overlay.png`。
- [ ] **M4.3 写作**：把 RQ1 的 results 小节草稿写出来（趁热写，别攒到 W17）。📦 `ThesisWriting/` 里一段 results 草稿。
  - ✅ 完成信号：你能用一句话回答 RQ1「在标准机动下三者谁强谁弱、强在哪」。

### M5 — 鲁棒性（RQ3）

- [ ] **M5.1 mismatch 下评估三方**：用 stage 4/5 的扰动 env 重跑 `run_eval.py`（三个方法都跑）。
  - 📦 产出：`output/eval/robust/kpis.csv`（method × 扰动）。
- [ ] **M5.2 对比 nominal vs perturbed 退化幅度**：画「性能下降%」对比图。
  - 📦 产出：`output/eval/robustness_degradation.png`。
  - ✅ 完成信号：能回答 RQ3「hybrid 比 pure MPC 在建模误差下更稳吗」。

### M6 — 冲刺策略（有缓冲再碰，可砍）

- [ ] **M6.1 策略 B 安全滤波器**：RL 出动作 → MPC 投影到安全集（复用 `ocp/acados/diff_mpc` 做投影 QP + `sac.py` agent）。📦 一个能跑的 filter 闭环 + KPI。
- [ ] **M6.2 策略 D 终端值函数**（最新颖、最高风险）：RL 学的 V(x) 当 MPC 终端代价（复用参数化 `cost_expr_ext_cost_e`）。📦 一个能跑的原型。
  - ✅ 完成信号：哪怕只是「能跑 + 一张图」也是论文亮点；跑不动就如实写成 future work，不影响核心对比。

### M7 — Pure RL baseline（最后做）

- [ ] **M7.1 用 `sac.py` 在同一个 env 训一个纯 RL 策略**（不含 MPC）。📦 学习曲线 + checkpoint。
- [ ] **M7.2 评估并并入总表**。📦 总表多一列 Pure RL。
  - ✅ 完成信号：四方对比（MPC / RL / A / C）齐了，主图最终版。

---

## 附录 A — KPI 定义速查（M1 用）

| KPI | 含义 | 怎么算 |
|---|---|---|
| `lap_time_s` | 圈速 | `steps * dt`（success 时） |
| `n_rms_m` / `n_max_m` | 横向偏离中心线 | state 里的 `n` 序列的 RMS / max |
| `viol_rate` | 违约率 | `n` 超出 ±走廊宽度 的步数 / 总步数 |
| `success` | 是否跑完整圈 | env 终止时 `terminated and not truncated` |
| `solve_ms_mean/p95` | 单步计算时间 | 每步 solve 用时（baseline 记 MPC solve；RL 记推理） |

## 附录 B — trainer 数据流（M0.2 填写）

> 待 M0.2 完成后写 5 行：obs → ... → reward → 梯度回传。A 与 C 的分叉点：______。

---

## 变更记录
- 2026-06-22：创建本文件；定位「下一步 = M0.1 梯度 aha → M1 KPI 评估台」。
