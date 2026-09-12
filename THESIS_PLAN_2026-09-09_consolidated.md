# 毕设方案总汇 · 诊断型研究
# Thesis Plan (Consolidated) — Diagnostic Study

> 整理自 2026-09-03 的规划对话，2026-09-09 更新状态与日程。
> Consolidated from the 2026-09-03 planning session; status and schedule updated 2026-09-09.
> 前身文档 / predecessors: `PLAN_2026-09-03_diagnostic.md`（同内容原版）、
> `/home/shuyan/.claude/plans/examiner-supervisor-1-proposal-2-3-4-5-hashed-anchor.md`
>（9 月 3 日记忆副本）、`PLAN_2026-08-23_reframe.md`（均已被取代 / superseded）。
>
> **执行优先级：** 本文 §0--§11 是截至 2026-09-09 的执行版本；§12 只保存此前建议及其被取代原因，
> 不应与当前路线并行执行。当前默认选择是**诊断型研究**；EV--TV--DLC 路线已暂停并只作为 Outlook 素材。

**2026-09-03 已确认的四个决定 / Four decisions confirmed:**

| # | 决定 Decision |
|---|---|
| ① | 核心主张 = **诊断型研究** (central claim = diagnostic study) |
| ② | **只做两个新实验然后冻结** (2 new experiments, then freeze) |
| ③ | 日历没有定死，**越早完成越好** (no fixed calendar — finish as early as possible) |
| ④ | **AI assistant/Codex 起草章节，你审改并拥有** (assistant drafts; Shuyan reviews and owns) |

---

## 0 · 一页执行板（每天先看这里）
## 0 · One-page execution board

### 最终交付物

不是“训练出一个一定优于 MPC 的 RL 控制器”，而是一篇能被复核、能答辩的实证论文：

> 在两个车辆 OCP 案例和一个阳性对照上，测量 NMPC 参数学习成功所需的三项条件——
> **可达增益、梯度可靠性、训练信号**——并解释为什么现有 SAC-FOP 车辆实验没有捕获已经存在的收益。

### 现在的唯一主线

1. 把已有 E1/E1b/E2/E3、exp09 和 CartPole 证据写进 Results。
2. 完成 **X1 梯度保真度审计**；它是最后一个无条件新实验。
3. 只有 X1 找到可接受的梯度条件时才运行 **X2**；否则取消 X2，直接写清风险--收益权衡。
4. 2026-09-17 后不再改控制架构、奖励、研究问题或实验矩阵。

### 今天开始时的三个动作

- [ ] 保存两个 dirty worktree 的 `status`、`diff --stat` 和 patch；只做快照，不批量提交或回滚。
- [ ] 在论文仓库先写 Results 的 R1：固定参数地形、E1、E1b、E2、E3 和固定 μ 反例。
- [ ] 先重跑 X1 self-test，再运行正式 X1；运行期间继续写作，不盯终端。

### 每天的 Definition of Done

一天至少产生一个**论文产物**：一节可读正文、一张定稿图、一张经 CSV 核对的表，或一页答辩讲稿。
“代码更多了”“又跑了一个 smoke”“发现一个新方向”都不算完成。每个定量句子必须能指向数据文件，
每张图必须同时有方法说明、结果段落和 caption。

### 禁止并行的路线

`ev-tv-dlc` 分支已经有 plant、MPC 和接口 smoke，但没有 20k smoke、正式训练、420-episode 矩阵或
与之匹配的完整论文正文。它是一个可以以后继续的独立课题，不是十月底前的第二主线。

---

## 1 · 诊断：卡住的到底是什么
## 1 · Diagnosis — what is actually blocking you

**中文.** 你问过三次「卡住了」：8/17、8/23、9/3。三次的诊断完全一样——**东西够了，只是没写**。
而三次之后的实际行为也一样：又开一条新的工程分支。

**EN.** Three times the diagnosis was identical: *the work exists, it has simply never been moved
out of `notes/` into the chapters.* Three times the response was to open a new engineering branch.

| 日期 Date | 发生了什么 What happened |
|---|---|
| 2026-08-13 | `Theory.tex` 扩到 842 行真实内容。**`thesis-paper` 最后一次 commit。** |
| 2026-08-17 | 「工作量不够」→ battle card。诊断：工作存在，在 `notes/` 里。 |
| 2026-08-23 | 「完全卡住了」→ 写了 reframe 计划并**获批准**。第一步只是跑一个通宵 sweep。 |
| 2026-08-24–31 | **计划没有被执行。** 取而代之：MPCC v2 从零重写、3 次 smoke、1 次 35k 正式跑。 |
| 2026-09-03 | 又一次「完全卡住了」。四个章节仍是 lorem ipsum。**三周，零页正文。** |

**核心诊断 / Core diagnosis：卡住的不是研究，是「论文文档不存在」。**
「卡住」是手上没有成品时唯一正确的情绪反应。每开一条新代码分支，都是**只增加素材、不增加页数**，
所以只会让这个感觉更严重。

*Every new code sprint adds material without adding pages, so it makes the feeling worse, not better.*

**因此本方案在结构上是反的：写作在最前，实验压缩成一条有明确终点的短旁路。**
*This plan is structurally inverted: writing first, experiments boxed into a short side channel.*

---

## 2 · 你手上已经有的东西（全部不需要新算力）
## 2 · Assets — none of this needs new compute

| 资产 Asset | 数量 Amount |
|---|---|
| 训练跑 Training runs | ~24 curriculum runs · 200k cartpole · 130k race_car · exp08 20k · exp09 formal 35k · 3 MPCC smokes |
| 确定性扫描 Sweeps | exp04 Q[0] landscape · E1 (90 schedules) · E1b (25-pt sieve) · E2 (K-hold) · E3 (20 plants × 11 Q0 = 220 laps) · exp09 μ ground truth (9 pts) |
| 能跑的控制器 Controllers | leap-c `race_car` (6.54 s lap) · **MPCC v2**（4 配置，整圈，0 solver failure）· `src/ev_tv` |
| 英文 LaTeX 笔记 Notes | **4 423 行** across `notes/part1..part5` |
| `include/Theory.tex` | 842 行真实内容 |
| 图 Figures | 21 张 in `notes/figures/` |
| 参考文献 Bibliography | 16 条（目标 ~32） |

---

## 3 · 论文要建在哪个发现上
## 3 · The finding the thesis is built on

`notes/part4_experiment_log.tex:1085`（exp09 formal v10）——**你已经写好了**，只需从「日志条目」
提升为「头号结果」。

- 一个可学标量 μ，**已知单调 ground truth**：μ=0.08 → 7.96 s，μ=0.16 → 7.62 s。
  训练数据里 `corr(μ, lap return) = 0.994`。
- **SAC-FOP 朝反方向走**：35k 步里 0.100 → 0.093。
- 机理是**量出来的**，不是猜的：隐式 MPC 雅可比预测不了求解器的真实响应。
  `corr(implicit, FD)` = **−0.09**(Ḋ) / **+0.10**(δ̇)；符号一致率 **53.1 % / 62.5 %**（随机 = 50 %）；
  某状态 Δμ = 2·10⁻⁴ 让 Ḋ 从 **+3.438 翻到 −2.930**，两次 solve 都 status 0。
- 最容易想到的替代解释已排除：`zero_dudp_perc` = 98.6 % 是**非零**雅可比的比例。
  **这不是梯度死掉的 bug。**

### 文献定位（2026-09-03，非系统综述）

最接近的近作 *Accelerating RL via MPC Solver-Gradient Guidance for Weights-varying MPC*
([arXiv:2609.01061](https://arxiv.org/abs/2609.01061), 2026-09) 将 bounded solver gradient
作为 sampled-return RL 的辅助引导，并报告样本效率收益。它是 RQ2 的直接对照：你的工作不需要与它争夺
算法性能，而是测量隐式梯度与数值 solver 响应之间的保真度，并分析这种保真度如何影响训练。
综述和可微 NMPC 工作都提示灵敏度依赖求解条件，但在**当前已检查的最接近文献**中，尚未看到与你的
X1 完全相同的闭环、逐点数值审计。这个判断用于定位，不足以支持“首次”声明；定稿前仍要完成系统检索。

*The defensible gap is an empirical one: solver-gradient reliability at the tolerances actually used by this
closed-loop learning pipeline.*

---

## 4 · 论文本身
## 4 · The thesis

### 题目 / Title

> **Diagnosing Differentiable-MPC Reinforcement Learning for Vehicle Motion Control:
> Achievable Gain, Gradient Reliability, and Training Signal**

**丢掉**注册题目里的 torque vectoring、over-actuated、"comparative study"——工作都不支持。
**保留** MPC、RL、learning、vehicle control。

### 主线：三个必要条件 / The spine — three necessary conditions

要让「学参数」打赢一个调好的 NMPC，**三个条件必须同时成立**。论文逐条测量，每一条都在数据里被违反过。

---

**C1 · 有没有奖品？/ Is there a prize?**
最优参数必须比最优固定参数好过测量噪声底（0.02 s，一个环境步）。

→ exp04 landscape · E1（90 条 schedule：圈内调度无可靠增益）· E1b（**可行集是筛子**——
Q[0] ∈ [0.155, 0.215] 上 7 次可行/不可行跳变；0.1796 撞车，0.1797 完成）· E2（不需要带宽：
0.02 s 到 2 s 的 hold 得分一样）· E3（单车适应天花板 = **0.05 s/圈** = 2.5 个量子）。

**结论：奖品小，而且地形不只是平——它是断开的。**

**关键**：exp09 的 μ 是**反例**——奖品 = 12 步 = 6 个量子，且单调。所以那里 C1 是**满足的**，
这正是把失败**隔离到 C2 和 C3** 的东西。

---

**C2 · 梯度可不可信？/ Is the gradient trustworthy?**
隐函数定理给的 ∂u\*/∂p 必须能预测求解器真正返回什么。→ exp09 v10 审计，由 **X1** 系统化。

**结论：在生产 tolerance `nlp_solver_tol_stat = 2e-2` 下，符号一致率接近随机。**

---

**C3 · 训练信号到得了吗？/ Does the training signal arrive?**

→ 熵项是任务奖励的 **10–13×**（7 参数）、**16–22×**（μ-only lap_time）、**12.6–17.6×**（μ-only hybrid）。
  α 每次涨 **+29.5 % / +29.9 % / +30.2 %**——三个不同配置涨幅一模一样，因为参数箱很小时
  `target_entropy = −action_dim` 根本够不着（实际熵 −5.4 到 −6.8），α 在追一个追不到的目标。
→ 奖励平坦：`progress` 不管圈速、每完成一圈都给 ~10.72；`hybrid` 下**未折扣回报在整个 μ 箱上
  平到 0.018**——全部梯度都活在折扣里。
→ **协议错配：** 训练时每圈锁一个 μ；但 SAC 更新对每个 replay state 重采 μ，critic target 再采一次。
  更新优化的是**另一个策略类**，不是被验证的那个。critic 根本看不到 μ。

**结论：每一次跑都被违反，和奖励怎么设计无关。**

---

**阳性对照 / Positive control.** Cartpole SAC-FOP 200k：0.84 → 19.5/20。同一套 leap-c 机器、
同一条 FOP 梯度通路，但奖品大、奖励密、求解良态。**三个条件成立时，管线是会学的。**
*This is what makes it a finding, not a bug report.*

**可迁移性证据 / Transfer evidence.** 相似的 C2/C3 失败出现在两个结构不同的 OCP 上——跟踪型代价的
`race_car`（可学 Q[0]）和经济型 **MPCC v2**（可学 μ）。这比单一案例更有说服力，但正文仍应称为
“两个案例中的重复现象”，而不是普适规律。

### 研究问题 / Research questions

- **RQ1** 相对测量噪声底，适应 NMPC 参数的可达增益有多大？参数地形是什么**形状**？
- **RQ2** 隐式可微 MPC 梯度能否忠实预测求解器数值响应？如何依赖 solver tolerance 与扰动尺度？
- **RQ3** RL 训练回路里哪些环节阻止了一个**已测量、单调**的改进被捕获——修正它们能否找回来？

### 贡献陈述（原样写进 Introduction）/ Contributions

1. **三条件诊断协议**（奖品·梯度·信号），可在投入训练**之前**跑，每项给出实测代价。
2. 在闭环 RL 场景下对隐式 MPC 梯度与数值求解器响应做**系统实证审计**，测量生产 tolerance 下的
   符号一致率、响应率和收敛代价。除非完成系统文献检索，否则正文不使用“首次”。
3. SAC-over-MPC-parameters 的**定量失败机理目录**，含一个未被记录的熵标度病理。
4. 一个**可复现、能跑的 MPCC benchmark 实现**（MPCC v2）：原始配置会停摆，你这版已完成整圈且
   零 solver failure。只有在代码实际公开后才称其为“开放 benchmark”。

### 关于「负面结果会不会拿低分」

答辩上被扣分的是 *"我试了，不行，我不知道为什么"*。被加分的是 *"不行，这是确切原因，
这是我实现没错的证据，这是你该先检查什么"*。三样你全都有：**ground truth**（μ 单调 corr 0.994）、
**阳性对照**（cartpole）、**实测机理**（雅可比审计）。

**把协议当成贡献，把失败当成它的证据——绝不能反过来。**

---

## 5 · 两个实验，然后冻结
## 5 · The two experiments, then freeze

### X1 · 梯度保真度审计 —— 头号图  ✅ 脚本完成并已验证

`external/leap-c/scripts/race_car/exp10_gradient_audit.py`（新建，**不训练，纯 solve**）。

**方法.** 沿已验证的 nominal 圈采 N≈200 个状态（`race_car_mpcc_v2_frenet_sqp_full_lap.npz`）；
每状态、μ 在 [0.08, 0.16] 的 9 点网格上，取隐式 `du0/dμ`，并与**冷启动中心差分**
（`h ∈ {1e-5, 1e-4, 1e-3, 1e-2}`）对比；外层扫 `nlp_solver_tol_stat ∈ {2e-2, 1e-4, 1e-6, 1e-8}`。

**只在两个物理动作 Ḋ、δ̇ 上算**（排除 MPCC 内部控制量 v_θ——环境和 critic 都看不到它）。
Warm-start 差分是混杂因素，单独作为一条带标签的臂，**绝不混进主结果**。

**签名图.** x = solver tolerance（对数），y = 符号一致率，每个 h 一条线，画 50 % 随机线。

#### 9/3 已经拿到的三个硬结果

**① 审计代码已被独立验证（self-test 改成了 pointmass 交叉验证）。**
同一套代码路径跑 `pointmass`：**300 点、0 solver failure、符号一致率 1.0000、相关 +1.0000、
中位相对误差 2.3e-4**。→ race_car 上的差表现是**数值问题，不是脚本 bug**。这是 C2 论证的命门。

> 原设计的 self-test（tol=1e-8 断言高一致）**不可用**：该 tolerance 下求解器根本收敛不了。
> 改用 pointmass 后，检验从循环论证变成了真正独立的检验。

**② 收紧 tolerance 不是免费的**（`max_iter=200` 原本掩盖了一部分）：

| tol | max_iter=200 | max_iter=2000 |
|---|---|---|
| 2e-2（生产值） | **100 %** | — |
| 1e-3 | 99.1 % | — |
| 1e-4 | 89.8 % | **100 %** |
| 1e-6 | 60.2 % | 87.0 % |
| 1e-8 | 62.0 % | 81.5 % |

1e-4 要 **10 倍迭代**才 100 % 收敛；1e-6 即便 2000 次迭代也只 87 %，且开始出现 status 3（QP 失败）。
→ **「把 tolerance 调紧就行了」不是一个免费的修复**，这本身就是论文里的一个结果。

**③ 已看到真实失配点.** 某状态 solver 动作确实动了（1.45e-4），隐式梯度 −0.0031，
有限差分 **+0.72**——**小 230 倍且符号相反**。

#### 一个被发现并修掉的指标 bug

初版把"两侧都非零"当作可比点。但求解器噪声级的位移（~7e-7）除以 2h 会**制造出一个符号随机的
导数**。现改为只在 **responsive**（动作真的动了，> `motion_atol`）的点上算符号一致率，
并把三个阈值 {1e-7, 1e-6, 1e-5} 一起报告，使结论不依赖阈值选取。
另加 `no_motion_frac`、`saturated_frac`、`implicit_dead_frac`（solver 动了但隐式梯度说没动）。
原始逐点数据存 `.npz`，**改阈值不需要重跑几小时的 solve**。

#### 对 leap-c 的两处小改动（默认行为不变）

`mpcc_learnable_acados_ocp_v2.py` + `mpcc_learnable_planner_v2.py`：新增 config 旋钮
`nlp_solver_tol_stat`、`nlp_solver_max_iter`，并把它们编进 `model_name_suffix`
（否则不同 tolerance 会生成同名 `.so`，装不进同一进程）。默认值映射到空后缀，
**所有现有控制器的库名和行为完全不变**。

#### 尚未做 / Still to do

**完整审计还没跑**（只跑了 self-test 和收敛诊断）。
`output/exp10_gradient_audit/summary_self_test_*.{csv,json}` 是**旧版 buggy 指标的残留**，应删除。

```bash
# 先自检，再跑正式的
python scripts/race_car/exp10_gradient_audit.py --self-test
python scripts/race_car/exp10_gradient_audit.py --n-states 200
python scripts/race_car/exp10_gradient_audit.py --n-states 200 --max-iter 2000
python scripts/race_car/exp10_gradient_audit.py --arm warm --n-states 100
```

### X2 · 修正后的 μ-only 重跑

**只在 X1 找到能恢复一致性的 tolerance/条件区间时才跑。**
复用 `_smoke_sac_fop_mpcc_v2.py --controller race_car_mpcc_v2_mu`。四处改动一起上：

1. `nlp_solver_tol_stat` 设成 X1 里符号一致率 ≥ 90 % 的值（**注意**：据 ② 可能需要同时抬 `max_iter`）。
2. **熵修复：** `target_entropy` 钉到可达值（≈ −7），或 `lr_alpha = 0` 配小固定 α，或 `entropy_reward_bonus = False`。
3. **协议修复：** 更新内部也按 episode 锁 μ，或把 μ 喂给 critic。
4. **箱体居中：** 探索中心放 0.12 而非 0.10——残差策略原本锚在箱中心**下方**，把探索偏向了差的一端。

**启动前先登记预测：** μ 应爬向 0.16，圈速从 7.86 s 降到 ≈7.62 s。50k 步 × 245 ms ≈ **3.4 h**，一个通宵。

**两种结果都是一章：** μ 爬上去 → 「找到缺陷并修好了」，论文正面收尾。
μ 还是不爬 → 「即便梯度已验证、熵已修正，协议错配仍主导」，RQ3 更锋利。

### 永久砍掉（各在 Limitations / Outlook 写一段）

torque vectoring · over-actuation / 4-wheel · CarMaker · Strategy B (safety filter) · pure-RL
baseline · `src/ev_tv` 全尺寸 EV 复现 · 8/23 计划里的 `ceiling(m)` 曲线和 `cm1_only` 接口
（E3 那个单点天花板数**留着**当 R1 证据，但**不扩展**）。

---

## 6 · 章节规划、素材来源、页数预算
## 6 · Chapter plan, sources, page budget

目标是约 **55--65 页有实质内容的正文**，附录按需要增加；页数不是成功指标，论证闭合才是。
每一章都已经有英文素材，但日志行数不能自动换算为论文完成度。

| 章 Ch | 页 | 素材 Source | 要做的事 |
|---|---|---|---|
| 1 Introduction | 6 | 新写（**已完成骨架+正文**） | 动机 · gap（含 arXiv:2609.01061 foil）· RQ1–3 · 四条贡献 · outline |
| 2 Theory | 12--14 | `include/Theory.tex`（842 行） | **补引用——现在是零** · 删 L828–841 模板节 · 填 L691–693 三个空 stub · 清 5 个 `\todo{}` · 改 `criteriopn/kniematic/framwork/funxtion/gradiant`、`$s_ref$`、"cost-value"→**action-value** |
| 3 Method | 11--13 | `notes/part2_technical.tex`（1180 行）+ 新写 | 平台与模型 · OCP · **MPCC v2 及原始配置为何停摆** · 参数化 · 可微 MPC · SAC-FOP · **新写：三条件协议、噪声底定义、梯度审计方法** |
| 4 Results | 14--17 | `notes/part4_experiment_log.tex`（1283 行）+ X1/X2 | R1–R5，见下 |
| 5 Discussion | 6 | `notes/part3_weekly_log.tex`（1106 行） | 何时学权重值得 · 为何已有工作报告出增益 · 局限 · 展望 |
| 6 Conclusion | 3 | 新写 | |
| Abstract | 1 | 新写，**最后写** | |
| Appendix | 8 | part3 + part5 | **失败机理目录表** · 奖励推导 · 完整 sweep 表 · 复现 |

### Results 章逐节映射

- **R1 — 有没有奖品？(C1)** exp04 · E1 · E1b sieve · E2 K-hold · E3 ceiling。图**已存在**：
  `exp04_sweep_q0.png`、`sweep_q0.png`、`exp07_e1_{score,lap_time,attribution}_stage2.png`、
  `exp07_e1b_edge_stage2.png`、`exp07_e2_khold_stage2.png`、`exp07_e3_plant_sweep.png`。
  外加 **μ 反例**。
- **R2 — 梯度可不可信？(C2)** exp09 μ ground-truth 表（`tab:exp09_full_sqp_mu_reference`，已写好）·
  v10 验证轨迹表（`tab:exp09_formal_v10_validation`，已写好）· `zero_dudp_perc` 更正 ·
  **X1 签名图** · **pointmass 交叉验证**（证明审计本身可信）· **收敛率 vs tolerance 表**。
- **R3 — 信号到得了吗？(C3)** 三次 MPCC smoke · 奖励平坦 · 协议错配 · exp05/exp06/exp08 机理 ·
  exp01/02/03 curriculum 作为 m≈0 对照（`compare_exp01_vs_exp02.png` 等）。
- **R4 — 阳性对照.** Cartpole 200k，`cartpole_fop_200k_seed0_learning.png`。
- **R5 — 修正尝试.** X2。预测在结果**之前**陈述。
- Method 章平台图：`mpcc_frenet_original_incomplete.png`、`mpcc_v2_frenet_rti_full_lap.png`。

### 参考文献：16 → ~32

**Reiter et al.**, [*Synthesis of MPC and RL: survey and classification*](https://arxiv.org/abs/2502.02133),
Annual Reviews in Control 61 (2026) — 用其分类法搭第 2 章骨架 ·
**Frey et al.**, [*Differentiable Nonlinear Model Predictive Control*](https://arxiv.org/abs/2505.01353)
— leap-c 实现的灵敏度理论 ·
**Zarrouki et al.**, [*Solver-Gradient Guided RL*](https://arxiv.org/abs/2609.01061) — RQ2 的直接 foil ·
**Zarrouki, Spanakakis, and Betz**, *Safe RL-driven Weights-varying MPC*,
[arXiv:2402.02624](https://arxiv.org/abs/2402.02624) — 他们用离散 BO 预优化
权重目录，正是 E1b 筛子结果独立佐证的做法 ·
**Hirt et al.**, [*Stability-informed BO for MPC Cost Function Learning*](https://arxiv.org/abs/2404.12187) ·
**Liniger/Domahidi/Morari 2015**, ORCA 1:43 — 为尺度正名 ·
**Haarnoja et al. 2018** SAC（熵/奖励标度论证）·
**Jordan et al. 2020**, [*Evaluating the Performance of Reinforcement Learning Algorithms*](https://proceedings.mlr.press/v119/jordan20a.html)
（支持均值、区间和完整评估协议，而非 best-of-N）· leap-c · acados · CasADi。

---

## 7 · 进度与日程
## 7 · Status and schedule

### 9/3 当天已完成 / Completed

| 项 | 状态 |
|---|---|
| **杀掉全部 lorem ipsum** | ✅ `Main.pdf` **56 页，零 lorem ipsum，干净编译** |
| Introduction | ✅ 真正的正文：motivation、gap、RQ1–3、四条贡献、scope、outline |
| Methods / Results / Discussion / Conclusion | ✅ 真骨架，每节标注素材来源与要用的图 |
| Titlepage / Abstract / Acknowledgements / Appendix | ✅ 新题目、真实姓名与系所；封面图换成你自己的 `mpcc_v2_frenet_rti_full_lap.png` |
| Discussion 章 | ✅ 新建并接进 `Main.tex` |
| X1 脚本 | ✅ 写完，self-test 通过（pointmass 1.0000） |
| leap-c tolerance / max_iter 旋钮 | ✅ 默认行为不变 |
| 收敛率 vs tolerance 测量 | ✅ 见 §5 ② |

### 待办 / Pending

- ⬜ **跑完整 X1**（~1.3 h）→ 签名图
- ⬜ X2（视 X1 结果，~3.4 h 一个通宵）
- ⬜ 五章正文（Results → Method → Theory 修补 → Intro 终稿 → Discussion → Conclusion → Abstract）
- ⬜ 文献 16 → ~32
- ⬜ 删除 `output/exp10_gradient_audit/summary_self_test_*` 旧残留

### 日程（以 2026-09-09 为起点重排）

> 原方案按 9/4 起排、9/26 出初稿。**实际起点是 9/9，落后 6 天**，故整体后移。
> 十月仍是缓冲，不是工作量。

| 日期 | 写作（主线） | 实验（旁路） |
|---|---|---|
| **9/9–15** | **Results 章**（最大，1283 行素材已存在）。先搬 R1、R3、R4 | 跑完整 **X1**；若指认 tolerance 则启动 **X2** |
| **9/16–21** | **Method 章**：part2 + 新写的协议节。把 X1/X2 折进 R2/R5 | **★ 9/17 硬性冻结 HARD FREEZE** |
| **9/22–27** | **Theory 修补**（引用、todo、模板垃圾、stub、拼写）+ **Introduction 终稿** | — |
| **9/28–10/2** | **Discussion** + **Conclusion** + **Abstract** + 文献补到 ~32 + 图 + 完整构建 | — |
| **10/2** | ★ **初稿完成**：无 lorem ipsum、无 `\todo{}`、章节闭合、数字可追溯、完整编译 | — |
| **10/6** | 发 examiner + supervisors，附一段 scope 变更**通知**（是通知不是请示，不等回复） | — |
| **10/7–31** | 约答辩（约 3 周后）· opposition · slides · 修订 · 上传 | — |

**交付物闸门——每天按内容检查，不靠页数制造进度：**

- 9/15：Results R1--R4 可连续阅读；每个数字有数据来源；X1 有结果或有明确的失败记录。
- 9/21：Methods 能让第三方复现实验；X1/X2 已冻结；不再打开新实验脚本。
- 9/27：Theory 无空 stub、无 `\todo{}`，Introduction 与 RQ/贡献完全一致。
- 10/2：全文可从头读到尾，图表、引用、附录和构建全部闭合。

页数只作为异常检测：若正文明显短于约 50 页，检查是否漏了必要论证；若超过约 65 页，优先删日志式细节，
而不是为了数字填充内容。

### 防复发规则（这才是真正的干预）

1. **不存在新实验概念。** X1 和 X2 已命名并规格化。任何新想法写进 `OUTLOOK.md` 一句话，永不实现。
2. **绝不让 `Main.pdf` 再含模板文字。** 它是「卡住感」最大的单一来源。
3. **感觉卡住时 → 打开 `Main.tex`，不是打开终端。** 这个感觉已经错了三次；
   它的意思是"没有页数"，不是"没有结果"。
4. 写作顺序 Results → Method → Theory → Intro → Discussion → Conclusion → Abstract。
   Results 打头因为素材最厚、见效最快；Abstract 垫底因为它只能在别的都为真之后才写得出来。

---

## 8 · 分工
## 8 · Division of labour

**AI assistant/Codex 起草，你审改并拥有。**

- 我把 `notes/part2..part5` 重构改写成 `include/*.tex` 章节草稿，**保留你的结果、你的数字、
  你的结论**，只重新组织到 C1/C2/C3 主线上，并写成论文文体而非日志文体。
- 你逐章读、纠正与实际不符处、把不像你说话的地方改掉。
  **所有主张必须是你能当场口头辩护的。**
- 我还负责：插引用、扩文献、修 LaTeX、排图、对着 CSV 校验数字一致性、写实验脚本。
- 你负责：所有关于"什么是真的"的判断、最终措辞、答辩。

---

## 9 · 风险
## 9 · Risks

| 风险 | 应对 |
|---|---|
| X1 显示 tolerance **不是**主因 | C2 改成"因 active-set 变化 / 局部解跳变而不可靠"——仍是实测结果。X2 取消，R2 靠 v10 的数站住。 |
| 收紧 tolerance 收敛率掉太多 | **这已经是观测到的事实**（§5 ②），本身就是结果：「调紧 tolerance」不是免费修复。 |
| X2 跑了，μ 还是往下走 | 结论**更强**：即便梯度已验证、熵已修正，协议错配仍主导。事先登记预测使其可报告而非"补救"。 |
| Examiner 反对改范围 | 新 RQ 是对 proposal RQ2/RQ3 的**收窄锐化**。一句话讲明。**不请示。** |
| 「这不就是个负面结果」 | 阳性对照 + ground truth + 实测机理 + 可复用协议。**先讲协议。** |
| 1:43 尺度被质疑 | 引 Liniger et al. 2015；Limitations 写明；说明 `src/ev_tv` 存在但因时间降范围。 |
| 复发去搞新工程 | §7 防复发规则，加每日交付物闸门。 |

---

## 10 · 验证规则（写作和跑实验时必须遵守）
## 10 · Verification rules

**X1**
- 自检先跑：`--self-test`（pointmass）必须过，否则任何 race_car 数字都无意义。
- 必须复现 v10 观察：μ ≈ 0.092815、`h = 1e-4`、生产 tolerance 下 corr ≈ −0.09/+0.10，符号 ≈ 53 %/63 %。
- 所有指标排除 MPCC 内部控制量 v_θ；只有 Ḋ 和 δ̇ 被环境和 critic 看到。
- Warm-start 差分单独一条臂，**绝不**混进主数字。
- 符号一致率只在 **responsive** 点上算；三个 `motion_atol` 一起报告。

**X2**
- 比较前先在**新的** solver tolerance 下重测固定-μ 参考——
  `tab:exp09_full_sqp_mu_reference` 那组数是 tolerance-specific 的。
- 每圈必须 `terminated=1 AND violation=0 AND reversing=0`。
  **倒着跑完一圈在这个环境里算成功**——用 `v<0` 比例 + Theil-Sen 筛，不要 `polyfit`。
- **绝不**拿随机策略 best-of-N 比确定性基线。比均值，写明 0.02 s 量子和散布。

**读日志**
- `loss_log.csv` 每列都是 10 000 步滑动平均——**绝不**从上面读圈内变化。
- `zero_dudp_perc` 是**非零** du/dp 的比例（≈1.0 = 健康）。这条更正必须写进论文；早先草稿写反了。

**论文构建**
- `latexmk -pdf Main.tex` 干净通过。本机无 `epstopdf`（logo 已预转 PDF）；
  `Main.tex` 用 `subfiles` + 多级 `\graphicspath`，每章可单独编译。
- 零 `\todo{}` · 零 lorem ipsum · 每章都有必要引用 · 10/2 前形成可连续审阅的完整初稿。

---

## 11 · 需要你决定的开放项
## 11 · Open items needing your decision

1. **Examiner 姓名** — `Titlepage.tex` 的 imprint 页目前是 `[EXAMINER NAME]` 占位符。
2. **Division 名称** — 我写的是 "Division of Systems and Control"，请确认。
3. **答辩与交稿的行政间隔** — 10 分钟在 student portal 查清楚（不需要问导师），然后据此微调 §7 日程。
4. **`ev-tv-dlc` 分支的定位** — repo 里有一条平行的 EV torque-vectoring / 双移线路线
   （`EV_TV_DLC_PROTOCOL.md`、`PLAN_2026-09-03_EV_TV_DLC_STEP_BY_STEP.md`、
   `experiments/exp10..exp13_ev_dlc_*.py`、`src/ev_tv/vehicle/double_track.py` 等）。
   9/3 晚 23:10 曾有一次把封面与摘要改写成该方向、随后又被你改回诊断研究。
   **两条线并行会同时拖慢两条。** 若确定走诊断研究，建议把 EV-TV-DLC 的现状写进 `OUTLOOK.md`
   一段话并停手；若想改走那条，本方案需整体重排（那些实验的数据目前还不存在）。

**边界说明：** “自己干”适用于研究判断、实现和写作，不适用于学校的强制行政流程。
[Chalmers EENX60 课程要求](https://www.chalmers.se/utbildning/dina-studier/hitta-kurs-och-programplaner/kursplaner/EENX60/)
列有获批报告、英文答辩、opposition、旁听其他答辩和电子发布等必需环节；这里只把导师从“技术依赖”中移除，
不假定能绕过制度步骤。答辩还需至少提前两周公告，因此行政预约不能拖到论文完全写完以后才开始。

---

## 12 · 对话建议演变记录（归档，不执行）
## 12 · Decision history (archive; do not execute)

这一节保留 2026-08-23 那轮重构建议，目的是让将来的论文叙事能解释“为什么改题”，而不是让你恢复旧实验。

### 8 月 23 日建议的课题

> **Quantifying the Benefit of NMPC Cost-Weight Adaptation under Model Mismatch —
> An Empirical Study in Frenet-Frame Vehicle Control**

当时的两个问题是：

- 植物--模型失配增大时，每车选择常量 `Q0` 相对最佳共享常量的收益有多大？
- 状态相关调度和 differentiable-MPC RL 能捕获多少收益，受到什么限制？

当时建议把已有结果组织成：E1 无可靠圈内调度收益；E1b 可行域碎片化；E2 更新频率没有明显作用；
E3 每车常量适应收益约 0.05 s/圈；SAC-FOP 未稳定击败 MPC；CartPole 是阳性对照。建议的唯一新实验是
`ceiling(m)`：对失配强度 `m={0,0.1,0.2,0.3,0.4}`，复用 20 个方向一致的车辆扰动，在
`Q0∈[0.01,0.17]` 的 15 点网格上比较：

- C：默认 `Q0=0.1`；
- B：所有车辆共享的最佳常量；
- A：每辆车在离散网格上的最佳常量；
- `H=A-B`：**每车常量-Q0 适应的 grid-oracle headroom**，不是所有学习方法的普适上界。

有效圈要求完成、无 violation、无倒车、QP failure <5%，并报告安全加权 return、有效圈率、圈时、最大横向
偏差、solver failure 和最优 `Q0` 分布；统计上按车辆做 paired bootstrap，并对最优 `Q0` 做 ±1%/±2%
扰动。0.02 s 是时间量子，小于约 0.04 s 的差异默认不可分辨。任何 RL 结果比较均使用多 seed 均值，
不得用 best-of-N checkpoint 代替均值。

### 为什么 9 月 3 日后不再执行该方案

8 月 24--31 日没有运行 `ceiling(m)`，而是完成了 MPCC v2、固定 μ ground truth 和 35k SAC-FOP。
这些新数据构成了更直接的诊断链：**收益确实存在且方向单调，但学习仍向反方向移动**。在十月底截止条件下，
继续跑约 1200 圈的 mismatch sweep 会增加一条新主线，却不会解决“论文还没写”的真正瓶颈。因此当前方案
保留 E3 的单点 headroom 作为 C1 证据，取消扩展曲线，并把最后的实验预算交给 X1 与条件式 X2。

### 两轮建议始终一致的原则

1. 研究目标可以收窄，不必忠于 proposal 的全部设想。
2. 结果不要求 RL 获胜；失败必须由 ground truth、阳性对照和机理审计支撑。
3. 不碰 torque vectoring、CarMaker、第二种 hybrid、pure-RL baseline 或新的车辆模型。
4. 不用单 seed、best checkpoint 或事后改指标制造正面结果。
5. 实验必须有预先写下的停止条件、数据来源和可复现命令。
6. 最大风险是 dirty worktree 和持续开新工程分支，不是实验数量不足。

---

## 13 · 从 9 月 9 日开始的每日对照表
## 13 · Daily checklist from 9 September

| 日期 | 当天唯一主要产物 | 验收标准 |
|---|---|---|
| 9/9 | worktree 快照 + Results R1 骨架 | 不改未知变更；R1 的每个小节已有图/表占位和数据路径 |
| 9/10 | X1 self-test + 正式审计启动；R1 第一稿 | self-test 指标通过；实验运行时继续写，不等待终端 |
| 9/11 | X1 初步表/图；Results R2 骨架 | 清楚区分 convergence、responsive rate、sign agreement |
| 9/12 | X2 go/no-go 决策；Results R3 | 决策写入日志；不以“再试一个配置”延迟判断 |
| 9/13 | Results R4 阳性对照 + 失败机理表 | CartPole 只证明管线可学，不夸大到车辆任务 |
| 9/14 | Results 数字核对与 captions | 每个数字能追到 CSV/NPZ；修正 `zero_dudp_perc` 语义 |
| 9/15 | Results 可连续阅读的第一稿 | R1--R4 完整；R5 仅在 X2 实际运行时出现 |
| 9/16 | Methods：平台、模型、OCP | 符号一致；只写实际使用的模型 |
| 9/17 | **实验硬冻结** | 保存 config、seed、commit/patch、原始数据和环境信息 |
| 9/18--21 | Methods：三条件协议、SAC-FOP、统计 | 第三方能据此复现；结果不能泄漏进方法设计 |
| 9/22--25 | Theory 修补 | 5 个 `\todo{}` 和空 stub 清零；关键公式均有引用或推导 |
| 9/26--27 | Introduction 终稿 | 题目、RQ、贡献、Results 小节逐项对应 |
| 9/28--30 | Discussion 与 Limitations | 分清事实、推断、局限；EV-TV-DLC 只放 Outlook |
| 10/1--2 | Conclusion、Abstract、全量构建 | 零占位、零断链引用、PDF 可连续审阅 |
| 10/3--6 | 自审与提交审阅版 | 用 examiner 视角列质疑；发送 scope 变更说明，不等待技术指导 |
| 10/7--16 | 第一轮修订 + slides | 修改有清单；12--15 分钟主讲版能完整讲通 |
| 10/17--23 | 模拟答辩 + opposition | 能口头解释每个图、每个 failure mode 和每项局限 |
| 10/24--31 | 最终修订、行政检查、上传 | 文件名、PDF、来源、声明、提交状态逐项确认 |

### 每晚 10 分钟收尾

- [ ] 今天的论文产物是什么？
- [ ] 新增的每个数字是否有数据路径？
- [ ] 是否不小心扩大了 scope？若是，立即把想法移到 Outlook。
- [ ] 明天唯一主要产物是什么？
- [ ] 实验是否全部停止或有明确 PID、输出目录和结束条件？

---

*文档生成：2026-09-09。计划原版 `PLAN_2026-09-03_diagnostic.md`。*
