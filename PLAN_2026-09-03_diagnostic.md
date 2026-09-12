# ARCHIVED — DO NOT EXECUTE

This diagnostic/mini-car route was archived on 2026-09-03.  The only active route is
[`EV_TV_DLC_PROTOCOL.md`](EV_TV_DLC_PROTOCOL.md): full-size EV, double lane change,
pure MPC, pure SAC, and residual SAC+MPC, with torque-vectoring and mismatch ablations.
The material below is retained only as a research record.

# 毕设抢救方案 v2 — 诊断型研究，9/26 出完整初稿
# Thesis rescue plan v2 — diagnostic study, full draft by 2026-09-26

> 写于 2026-09-03，取代 `PLAN_2026-08-23_reframe.md`。
> Written 2026-09-03. Supersedes `PLAN_2026-08-23_reframe.md`.
>
> **今天已确认的四个决定 / Four decisions confirmed today:**
> ① 核心主张 = 诊断型研究 (central claim = diagnostic study)
> ② 只做两个新实验然后冻结 (2 new experiments, then freeze)
> ③ 日历没有定死，越早完成越好 (no fixed calendar — finish as early as possible)
> ④ 我起草章节，你审改并拥有它 (Claude drafts from the notes, Shuyan reviews and owns)

---

## 1 · 背景：为什么要有这份计划，为什么它和上一份长得不一样
## 1 · Context — why this plan exists and why it is shaped differently

**中文**

你问过三次「卡住了」：8/17、8/23、今天。三次的诊断都一样——**东西够了，只是没写**。
而三次之后的实际行为也一样：又开一条新的工程分支。

**EN**

You have said "stuck" three times: Aug 17, Aug 23, today. The diagnosis was identical each
time — *the work exists, it has simply never been moved out of `notes/`*. And the behaviour
after each diagnosis was also identical: a new engineering branch was opened.

### 事实记录（来自 repo，不是感觉）/ The record, from the repo rather than from feeling

| 日期 Date | 发生了什么 What happened |
|---|---|
| 2026-08-13 | `Theory.tex` 扩到 842 行真实内容。**`thesis-paper` 最后一次 commit。** / Last commit to `thesis-paper`. |
| 2026-08-17 | 「工作量不够」→ 写了 battle card。诊断：工作存在，在 `notes/` 里。 / Diagnosis: the work exists, it is in `notes/`. |
| 2026-08-23 | 「完全卡住了」→ 写了 `PLAN_2026-08-23_reframe.md` 并**获你批准**。第一步只是跑一个通宵 sweep。 / Approved. First action was one overnight sweep. |
| 2026-08-24–31 | **计划没有被执行。** 取而代之：MPCC v2 从零重写、3 次 SAC-FOP smoke、1 次 35k 正式跑。都是真活——但属于**范围扩张**。 / The plan was not executed. Real work, but scope *expansion*. |
| 2026-09-03 | 又一次「完全卡住了」。`include/Introduction.tex` 仍然是 Chalmers 模板那页 *"This chapter presents the section levels…"*；Methods / Results / Conclusion 仍是 lorem ipsum。**三周，零页正文。** / Three weeks, zero pages. |

**诊断：卡住的不是研究，是「论文文档不存在」。**
**Diagnosis: the blocker is not the research, it is that the thesis document does not exist.**

「卡住」是"手上没有成品"时唯一正确的情绪反应。每开一条新代码分支，都是**只增加素材、不增加页数**，
所以只会让这个感觉更严重，不会缓解。

"Stuck" is the correct emotional response to having no artifact. Every new code sprint adds
material without adding pages, so it makes the feeling worse, not better.

**所以这份计划在结构上和上一份是反的。** 8/23 那版把四周实验放在前面、写作放在后面，
结果正好在这个接缝处断掉。**这一版把写作放在最前面，把实验压缩成一条有明确终点的 9 天旁路。**

**This plan is therefore structurally inverted.** The Aug 23 plan put four weeks of experiments
first and writing after; it failed at exactly that seam. This plan puts writing first and boxes
the experiments into a 9-day side channel with a named end.

### 你手上已经有的东西（以下全部不需要新算力）/ What you already have — none of it needs new compute

| 资产 Asset | 数量 Amount |
|---|---|
| 训练跑 Training runs | ~24 curriculum runs · 200k cartpole · 130k race_car · exp08 20k · exp09 formal 35k · 3 MPCC smokes |
| 确定性扫描 Deterministic sweeps | exp04 Q[0] landscape · E1 (90 schedules) · E1b (25-pt sieve) · E2 (K-hold) · E3 (20 plants × 11 Q0 = 220 laps) · exp09 μ ground truth (9 pts) |
| 能跑的控制器 Working controllers | leap-c `race_car` (6.54 s lap) · **MPCC v2**（4 配置，整圈，0 solver failure）· `src/ev_tv` 全尺寸 EV |
| 英文 LaTeX 笔记 English notes | 4 423 行 across `notes/part1..part5` |
| `include/Theory.tex` | 842 行真实内容 real lines |
| 图 Figures | 21 张 in `notes/figures/` |
| 参考文献 Bibliography | 16 条（目标 ~32）/ 16 entries (target ~32) |

### 这篇论文要建在哪个发现上 / The finding this thesis is built on

`notes/part4_experiment_log.tex:1085`（exp09 formal v10）——**你已经写好了**，只需要从「日志条目」
提升成「头号结果」。Already written up; it only needs promoting from a log entry to a headline result.

- 一个可学标量 μ，**已知单调 ground truth**：μ = 0.08 → 7.96 s，μ = 0.16 → 7.62 s。
  训练数据里 `corr(μ, lap return) = 0.994`。
  *One learnable scalar with a known monotone ground truth.*
- **SAC-FOP 朝反方向走**：35k 步里 0.100 → 0.093。
  *SAC-FOP moved the wrong way.*
- 而且机理是**量出来的**，不是猜的：隐式 MPC 雅可比预测不了求解器的真实响应。
  `corr(implicit, finite-difference)` = **−0.09**（Ḋ）/ **+0.10**（δ̇）；符号一致率
  **53.1 % / 62.5 %**（随机 = 50 %）；有一个状态 Δμ = 2·10⁻⁴ 就让 Ḋ 从 **+3.438 翻到 −2.930**，
  两次 solve 都返回 status 0；还有 warm start 下 Δμ 大到 0.005 动作纹丝不动、而雅可比非零。
  *The mechanism is measured, not guessed.*
- 最容易想到的替代解释已经被排除：`zero_dudp_perc` = 98.6 % 是**非零**雅可比的比例。
  **这不是梯度死掉的 bug。** *It is not a dead-gradient bug.*

**文献检查（2026-09-03 做的）——这个坑是真空的 / Literature check done today — the gap is real.**

最接近的近作 *Accelerating RL via MPC Solver-Gradient Guidance for Weights-varying MPC*
([arXiv:2609.01061](https://arxiv.org/abs/2609.01061), 2026-09) 是**绕开**这个问题的
（用 bounded solver gradient 当辅助引导），但**从不验证隐式梯度对不对**，而且只报正面结果。
综述层面的说法都是「梯度精度依赖前向收敛」——**理论人人都讲，没人在真实 tolerance 下量过它，
更没人量过它对闭环 RL 的破坏**。这个测量就是你的贡献。

The closest recent work *routes around* the problem without validating the implicit gradient
against the solver response, and reports positive outcomes only. Survey-level sources state
gradient-accuracy-depends-on-convergence as **theory**; nobody measures how bad it gets at
production tolerances or what it does to a closed-loop RL run. That measurement is your contribution.

---

## 2 · 论文本身 / The thesis

### 题目 / Title

> **Diagnosing Differentiable-MPC Reinforcement Learning for Vehicle Motion Control:
> Achievable Gain, Gradient Reliability, and Training Signal**

备选（疑问句形式）/ Alternative in question form:
*When Is Learning Nonlinear-MPC Parameters Worth It? A Diagnostic Study …*

**丢掉**注册题目里的：torque vectoring、over-actuated、"comparative study"——这三样工作都不支持。
**保留**：MPC、RL、learning、vehicle control。
*Drops what the work does not support; keeps what it does.*

### 主线：三个必要条件 / The spine — three necessary conditions

要让「学参数」打赢一个调好的 NMPC，**三个条件必须同时成立**。论文逐条测量，而且每一条都在数据里被违反过。
For learning to beat a tuned NMPC, **all three** must hold. The thesis measures each separately.

---

**C1 · 有没有奖品？/ Is there a prize?**
最优参数必须比最优固定参数好过测量噪声底（这里是 0.02 s，一个环境步）。

→ exp04 landscape · E1（90 条 schedule：圈内调度没有可靠增益）· E1b（**可行集是筛子**——
Q[0] ∈ [0.155, 0.215] 上有 7 次可行/不可行跳变；0.1796 撞车，0.1797 完成）· E2（不需要带宽：
0.02 s 到 2 s 的 hold 得分一样）· E3（单车适应天花板 = **0.05 s/圈** = 2.5 个量子）。

**结论：奖品小，而且地形不只是平——它是断开的。**
*Verdict: small, and the landscape is not merely shallow but disconnected.*

关键在于 exp09 的 μ 是**反例**：奖品 = 12 步 = 6 个量子，而且单调。所以在那里 C1 是**满足的**——
这正是把失败**隔离到 C2 和 C3** 的东西。
*This is what isolates the failure to C2 and C3.*

---

**C2 · 梯度可不可信？/ Is the gradient trustworthy?**
隐函数定理给的 ∂u\*/∂p 必须能预测求解器真正返回什么。

→ 上面的 exp09 v10 审计，由 **X1** 系统化。

**结论：在生产 tolerance `nlp_solver_tol_stat = 2e-2` 下，符号一致率接近随机。**
*Verdict: at the production tolerance, sign agreement is near chance.*

---

**C3 · 训练信号到得了吗？/ Does the training signal arrive?**
奖励梯度、熵平衡，以及——最关键的——**更新时用的采样协议必须和被评估的那个一致**。

→ 熵项是任务奖励的 **10–13×**（7 参数）、**16–22×**（μ-only lap_time）、**12.6–17.6×**（μ-only hybrid）。
  α 每次涨 **+29.5 % / +29.9 % / +30.2 %**——三个完全不同的配置涨幅一模一样，因为参数箱很小时
  `target_entropy = −action_dim` 根本够不着（实际熵 −5.4 到 −6.8），α 在追一个永远追不到的目标。
→ 奖励平坦：`progress` 不管圈速多少、每完成一圈都给 ~10.72；`hybrid` 下**未折扣回报在整个 μ 箱上
  平到 0.018**——全部梯度都活在折扣里。
→ **协议错配：** 训练时每圈锁一个 μ；但 SAC 更新时对每个 replay state 重采一次 μ，critic target
  还要再采一次。于是更新优化的是**另一个策略类**，不是被验证的那个。而且 critic 根本看不到 μ。

**结论：每一次跑都被违反，和奖励怎么设计无关。**
*Verdict: violated in every run, independently of reward choice.*

---

**阳性对照——这是让它成为「发现」而不是「bug 报告」的东西。**
**Positive control — this is what makes it a finding, not a bug report.**

Cartpole SAC-FOP 200k：0.84 → 19.5/20。同一套 leap-c 机器、同一条 FOP 梯度通路，但奖品大、
奖励密、求解良态。**三个条件成立时，管线是会学的。**

**通用性 / Generality.** 同样的 C2/C3 失败出现在两个结构完全不同的 OCP 上——跟踪型代价的
`race_car`（可学 Q[0]，exp01–exp08）和经济型 **MPCC v2**（可学 μ，exp09）。
一个平台是轶事，两个平台是规律。*One platform is an anecdote; two is a pattern.*

### 研究问题 / Research questions

- **RQ1** 相对测量噪声底，在线适应 NMPC 参数的可达增益有多大？参数地形是什么**形状**？
  *How large is the achievable gain relative to the noise floor, and what is the landscape's shape?*
- **RQ2** 隐式可微 MPC 梯度能否忠实预测求解器的数值响应？它如何依赖 solver tolerance 和扰动尺度？
  *Does the implicit gradient faithfully predict the solver's response, and how does that depend on tolerance and perturbation size?*
- **RQ3** RL 训练回路里哪些环节阻止了一个**已测量、单调**的改进被捕获——修正它们能否找回来？
  *Which components prevent a measured, monotone improvement from being captured — and can correcting them recover it?*

### 贡献陈述（原样写进 Introduction）/ Contribution statement (verbatim into the Introduction)

1. **三条件诊断协议**（奖品 · 梯度 · 信号），让实践者在投入一次可微 MPC RL 训练**之前**就能跑，
   每一项都给出实测代价。
   *A three-condition diagnostic protocol runnable before committing to a training run.*
2. **首次在闭环 RL 场景下，把隐式 MPC 梯度与数值求解器响应做实证审计**，显示在生产 tolerance 下
   符号一致率接近随机。
   *The first empirical audit of implicit-MPC-gradient fidelity against the solver response.*
3. SAC-over-MPC-parameters 的**定量失败机理目录**，含一个此前未被记录的熵标度病理——
   低维有界参数空间下 α 发散，因为 `target_entropy = −action_dim` 不可达。
   *A quantitative failure-mode catalogue, including a previously undocumented entropy pathology.*
4. 一个**开放、能跑的 MPCC benchmark**（MPCC v2）：官方版本会停摆，你这版零 solver failure 跑完整圈，
   而且根因有文档。
   *An open, working MPCC benchmark where the shipped formulation stalls.*

### 关于「负面结果会不会拿低分」/ On the "negative result" worry

答辩上被扣分的是 *"我试了，不行，我不知道为什么"*。被加分的是 *"不行，这是确切原因，
这是我实现没错的证据，这是你该先检查什么"*。三样你全都有：
**ground truth**（μ 单调，corr 0.994）、**阳性对照**（cartpole）、**实测机理**（雅可比审计）。

把**协议当成贡献**，把失败当成它的证据——绝不能反过来。
*Lead with the protocol as the contribution and the failures as its evidence — never the reverse.*

---

## 3 · 两个实验，然后冻结 / The two experiments, then freeze

两个都有已知 ground truth，所以**正反都能写**。除此之外什么都不建。
Both have a known ground truth, so **both directions are reportable**. Nothing else gets built.

### X1 · 梯度保真度审计 —— **头号图** / Gradient-fidelity audit — the headline figure
**目标 9/7 出结果 / target: done Sep 7**

新建 `external/leap-c/scripts/race_car/exp10_gradient_audit.py`。**不训练，纯 solve。**
把 v10 已经做过的事后检查系统化成一次正式测量。

- 沿已经在磁盘上的验证过的 nominal 圈采 N ≈ 200 个状态
  （`output/race_car_mpcc_v2_frenet_sqp_full_lap.npz`）。
- 每个状态、μ 在 [0.08, 0.16] 的 9 点网格上：
  - 用 leap-c 现成 FOP 灵敏度通路取隐式 `du*/dμ`；
  - **中心差分**，冷启动求解，`h ∈ {1e-5, 1e-4, 1e-3, 1e-2}`。
    Warm-start 下的差分是混杂因素——单独作为**一条带标签的臂**跑，不能混进主结果。
- 外层扫：`nlp_solver_tol_stat ∈ {2e-2（生产值）, 1e-4, 1e-6, 1e-8}`。
- 每个 (tol, h) 的指标，**只在两个物理动作 Ḋ 和 δ̇ 上算**（排除 MPCC 内部控制量 v_θ——
  环境和 critic 都看不到它）：
  Pearson corr · **符号一致率** · 相对幅值误差 · "动作完全没动" 的比例 · "动作跳 > 1 单位" 的比例。
- **签名图 / Signature figure：** x = solver tolerance（对数），y = 符号一致率，每个 h 一条线，
  画出 50 % 随机线。**如果它从 2e-2 处的 ≈55 % 爬到 1e-6 处的 ≈95 %，这一张图就撑起整篇论文。**
- **内置自检 / Built-in self-test：** 在 `tol = 1e-8`、`h = 1e-4` 处一致率**必须**高。
  如果不高，是审计脚本本身写错了——先修它，别读任何别的数。
- 代价 ≈ 200 × 9 × 4 × 2 × 4 ≈ 5.8 万次 solve ≈ **1.3 h**（按 ~80 ms/solve）。慢就把 N 砍到 100。

### X2 · 修正后的 μ-only 重跑 / Corrected μ-only re-run
**9/8 启动，9/10 读结果 / launch Sep 8, read Sep 10**

**只在 X1 找到能恢复一致性的 tolerance/条件区间时才跑。**
复用 `_smoke_sac_fop_mpcc_v2.py --controller race_car_mpcc_v2_mu`。四处改动，一起上
（没时间做干净的消融梯队——X1/X2 提前做完才回头消融）：

1. `nlp_solver_tol_stat` 设成 X1 里符号一致率 ≥ 90 % 的那个值。
2. **熵修复：** `target_entropy` 钉到可达值（≈ −7），或 `lr_alpha = 0` 配一个小的固定 α，
   或 `entropy_reward_bonus = False`。
3. **协议修复：** 更新内部也按 episode 锁 μ，或者把 μ 喂给 critic。
4. **箱体居中：** 探索中心放 0.12 而不是 0.10——残差策略原本锚在箱中心**下方**，
   把探索偏向了差的那一端。

**启动前先把预测登记下来 / Pre-register the prediction before launching：**
μ 应当爬向 0.16，圈速应当从 7.86 s 降到 ≈7.62 s。50k 步 × 245 ms ≈ **3.4 h**，一个通宵。

**两种结果都是一章 / Either outcome is a chapter：**
μ 爬上去 → 「找到缺陷并修好了，这是找回来的增益」，论文以正面收尾。
μ 还是不爬 → 「即便梯度已验证、熵已修正，协议错配仍然主导」，RQ3 的答案更锋利。

### ★ 硬性实验冻结：2026-09-12 / HARD EXPERIMENT FREEZE

此日之后不跑脚本、不重生成结果、不重试参数。若 X2 在 9/10 还读不出结果，就照现状写，
论文靠 X1 加已有的 v10 测量站住。
*After this date nothing is run, regenerated, or retried.*

### 永久砍掉（各在 Limitations / Outlook 里写一段）/ Dropped permanently

torque vectoring · over-actuation / 4-wheel · CarMaker · Strategy B (safety filter) ·
pure-RL baseline · `src/ev_tv` 全尺寸 EV 复现 · 8/23 计划里的 `ceiling(m)` 曲线和 `cm1_only`
接口（E3 那个单点天花板数**留着**当 R1 证据，但**不扩展**）。

---

## 4 · 章节规划、素材来源、页数预算 / Chapter plan, sources, page budget

目标 ≈ 72 页。**每一章都已经有写好的英文素材。** Every chapter has source material already in English.

| 章 Ch | 页 Pages | 素材 Source | 要做的事 Work |
|---|---|---|---|
| 1 Introduction | 6 | 新写 new | 动机 · gap（含 arXiv:2609.01061 这个 foil）· RQ1–3 · 四条贡献 · outline |
| 2 Theory | 16 | `include/Theory.tex`（842 行真实内容） | **补引用——现在是零** · 删 L828–841 的模板 `\section{Others}` / `Source code listing` / `To-do note` · 填 L691–693 三个空 stub · 清 6 个 `\todo{}` · 改 `criteriopn / kniematic / framwork / funxtion / gradiant`、`$s_ref$`、"cost-value" → **action-value** |
| 3 Method | 14 | `notes/part2_technical.tex`（1180 行）+ 新写 | 平台与模型 · OCP · **MPCC v2 公式，以及官方那版为什么停摆** · 参数化 · 可微 MPC · SAC-FOP · **新写：三条件协议、噪声底定义、梯度审计方法** ← 方法论贡献所在 |
| 4 Results | 18 | `notes/part4_experiment_log.tex`（1283 行）+ X1/X2 | R1–R5，见下 |
| 5 Discussion | 6 | `notes/part3_weekly_log.tex`（1106 行） | 什么时候学权重值得 · 为什么已有工作报告出了增益 · 局限 · 展望（TV、CarMaker、safety filter、EV 尺度） |
| 6 Conclusion | 3 | 新写 new | |
| Abstract | 1 | 新写，**最后写** written last | |
| Appendix | 8 | part3 + part5 | **失败机理目录表** · 奖励设计推导 · 完整 sweep 表 |

### Results 章逐节映射 / Results chapter, section by section

- **R1 — 有没有奖品？(C1)** exp04 landscape · E1 90 schedules · E1b sieve · E2 K-hold ·
  E3 20-plant ceiling。图**已存在**：`exp04_sweep_q0.png`、`sweep_q0.png`、
  `exp07_e1_{score,lap_time,attribution}_stage2.png`、`exp07_e1b_edge_stage2.png`、
  `exp07_e2_khold_stage2.png`、`exp07_e3_plant_sweep.png`。
  → 0.05 s/圈 对 0.02 s 量子；可行集断开。**外加 μ 这个反例。**
- **R2 — 梯度可不可信？(C2)** exp09 μ ground-truth 表（`tab:exp09_full_sqp_mu_reference`，已写好）·
  v10 验证轨迹表（`tab:exp09_formal_v10_validation`，已写好）· `zero_dudp_perc` 更正 ·
  **X1 签名图**。
- **R3 — 信号到得了吗？(C3)** 三次 MPCC smoke（熵比、α +30 % ×3）· 奖励平坦 · 协议错配 ·
  exp05/exp06/exp08 机理 · exp01/02/03 curriculum 作为 m ≈ 0 的对照条件
  （`compare_exp01_vs_exp02.png`、`compare_exp02_vs_exp03_stages.png`、`exp0{1,2,3}_*.png`、
  `q0_alpha_vs_steps.png`、`within_lap_q0_step25000.png`）。
- **R4 — 阳性对照。** Cartpole 200k，`cartpole_fop_200k_seed0_learning.png`。
- **R5 — 修正尝试。** X2。预测在结果**之前**陈述。
- Method 章的平台图：`mpcc_frenet_original_incomplete.png`、`mpcc_v2_frenet_rti_full_lap.png`。

### 参考文献：16 → ~32 / Bibliography

必加，已核实 / Must-add, verified：
**Reiter/Hoffmann/Reinhardt/Diehl**, *Synthesis of MPC and RL: survey and classification*,
Annual Reviews in Control 61 (2026) — 用它的分类法搭第 2 章骨架 ·
**Frey/Baumgärtner/Diehl**, *Differentiable NMPC*, arXiv:2505.01353 — leap-c 实现的灵敏度理论 ·
**arXiv:2609.01061**, *SG-RL* — RQ2 的直接 foil ·
**Bethge et al.**, *Safe RL-driven Weights-varying MPC*, arXiv:2402.02624 ——
他们用离散 BO 预优化权重目录，正是 E1b 的筛子结果独立佐证的做法 ·
*Stability-informed BO for MPC Cost Function Learning*, arXiv:2404.12187 ·
**Liniger/Domahidi/Morari 2015**, ORCA 1:43 — 引来为尺度正名 ·
**Haarnoja et al. 2018** SAC（熵/奖励标度论证要用）· leap-c · acados · CasADi（后两条已在库里）。

---

## 5 · 时间表 —— 2026-09-26 出完整初稿 / Schedule — draft complete Sep 26

按*「越早越好」*倒排，**不是**按 10/31 倒排。十月变成缓冲，不是工作量。
Back-planned from "as early as possible", not from Oct 31. October becomes slack, not workload.

| 日期 Days | 写作（主线）Writing (primary) | 实验（旁路）Experiments (side channel) |
|---|---|---|
| **9/4**（Day 1） | 改题目 · 写 RQ 和贡献 · **今天就把所有 lorem ipsum 删掉**——四个 stub 章节换成真骨架，让 `Main.pdf` 再也不是模板文字 · 花 10 分钟在 student portal 确认交稿→答辩的间隔 | 写并启动 **X1** |
| **9/5–10** | **Results 章**（最大的一章，而且 1283 行素材已经存在）。先搬 R1、R3、R4——R2 等 X1。 | 9/7 读 X1 · 9/8 启动 **X2** · 9/10 读 X2 |
| **9/11–16** | **Method 章**：part2 + 新写的协议节。把 X1/X2 折进 R2/R5。 | **★ 9/12 硬性冻结 HARD FREEZE** |
| **9/17–21** | **Theory 修补**（引用、todo、模板垃圾、stub、拼写）+ **Introduction** | — |
| **9/22–26** | **Discussion** + **Conclusion** + **Abstract** + 文献补到 ~32 + 过一遍图 + 完整干净构建 | — |
| **9/26** | ★ **初稿完成。** 无 lorem ipsum、无 `\todo{}`、每章有引用、≥ 70 页。 | — |
| **9/29** | 发给 examiner + supervisors，附一段 scope 变更**通知**（**是通知，不是请示**——不等回复） | — |
| **9/30–10 月** | 约答辩（约 3 周后）· opposition 准备 · slides · 修订 · 最终上传 | — |

**页数闸门——每天查 `pdfinfo Main.pdf` / Page-count gate, checked daily:**
9/10 ≥ 24 · 9/16 ≥ 40 · 9/21 ≥ 55 · 9/26 ≥ 70。
未达标时的应对是**从某章砍内容**，**绝不**延长时间表，**绝不**打开脚本。
*If a gate is missed, cut scope from a chapter — never extend the schedule, never open a script.*

### 防复发规则（这才是真正的干预）/ Anti-relapse rules — this is the actual intervention

1. **不存在新实验概念。** X1 和 X2 已在上面命名并规格化。任何新想法写进 `OUTLOOK.md` 一句话，
   永不实现。
   *No new experiment concept exists.*
2. **Day 1 杀掉全部 lorem ipsum。** 一个含模板文字的 `Main.pdf` 是「卡住感」最大的单一来源。
   今天就删，哪怕替换内容很薄。
   *Day 1 kills all lorem ipsum.*
3. **感觉卡住时 → 打开 `Main.tex`，不是打开终端。** 这个感觉已经错了三次；
   它的意思是"没有页数"，不是"没有结果"。
   *When you feel stuck, open `Main.tex`, not a terminal.*
4. 写作顺序 Results → Method → Theory → Intro → Discussion → Conclusion → Abstract。
   Results 打头是因为素材最厚、见效最快；Abstract 垫底是因为它只能在别的都为真之后才写得出来。

---

## 6 · 分工 / Division of labour

按你的选择：**我起草，你审改并拥有。** / As you chose: **I draft, you review and own.**

- 我把 `notes/part2..part5` 重构改写成 `include/*.tex` 章节草稿，**保留你的结果、你的数字、
  你的结论**，只是重新组织到 C1/C2/C3 主线上，并写成论文文体而不是日志文体。
- 你逐章读、纠正任何和你实际做的不符的地方、把不像你说话的地方改掉。
  **所有主张必须是你能当场口头辩护的。** *The claims must be ones you can defend out loud.*
- 我还负责：插引用、扩文献、修 LaTeX、排图、对着 CSV 校验记号和数字的一致性、写 X1 脚本。
- 你负责：所有关于"什么是真的"的判断、最终措辞、答辩。

---

## 7 · 风险 / Risks

| 风险 Risk | 应对 Response |
|---|---|
| X1 显示 tolerance **不是**主因 | C2 的说法改成"因 active-set 变化 / 局部解跳变而不可靠"——仍是实测结果。X2 取消，R2 靠 v10 的数站住。 |
| X2 跑了，μ 还是往下走 | 结论**更强**：即便梯度已验证、熵已修正，协议错配仍主导。事先登记预测，正是让它可报告而非"补救"的原因。 |
| Examiner 反对改范围 | 新 RQ 是对 proposal RQ2（改进从哪来）和 RQ3（建模误差下的鲁棒性）的**收窄锐化**。在通知里用一句话讲明。**不请示。** |
| 「这不就是个负面结果」 | 阳性对照（cartpole 0.84 → 19.5）+ ground truth（corr 0.994）+ 实测机理 + 可复用协议。**先讲协议。** |
| 1:43 尺度被质疑 | 引 Liniger et al. 2015；在 Limitations 里写明；说明 `src/ev_tv` 存在但因时间被降范围。 |
| 复发去搞新工程 | §5 规则 1–3，加每日页数闸门。 |

---

## 8 · 验证 / Verification

**X1 正确性 / correctness**
- 自检：`tol = 1e-8`、`h = 1e-4` 处符号一致率必须高。不高就是脚本写错了。
- 必须复现 v10 的那个观察：μ ≈ 0.092815 附近、`h = 1e-4`、生产 tolerance 下，
  corr ≈ −0.09（Ḋ）、≈ +0.10（δ̇），符号一致率 ≈ 53 % / 63 %。
- 所有指标排除 MPCC 内部控制量 v_θ；只有 Ḋ 和 δ̇ 被环境和 critic 看到。
- Warm-start 差分作为单独一条臂报告，**绝不**混进主数字。

**X2 正确性 / correctness**
- 比较之前，先在**新的** solver tolerance 下重测固定-μ 参考——
  `tab:exp09_full_sqp_mu_reference` 那组数是 tolerance-specific 的。
- 每一圈必须满足 `terminated=1 AND violation=0 AND reversing=0`。
  **倒着跑完一圈在这个环境里算成功**——用 `v<0` 比例 + Theil-Sen 筛，不要用 `polyfit`。
- **绝不**拿随机策略的 best-of-N 去比确定性基线。比均值，并写明 0.02 s 量子和散布。

**读日志 / Reading logs**
- `loss_log.csv` 每一列都是 10 000 步滑动平均——**绝不**从上面读圈内变化。
- `zero_dudp_perc` 是**非零** du/dp 的比例（≈1.0 = 健康）。这条更正必须写进论文；早先草稿写反了。

**论文构建 / Thesis build**
- `latexmk -pdf Main.tex` 干净通过。这台机器上没有 `epstopdf`（logo 已预转 PDF）；
  `Main.tex` 用 `subfiles` + 多级 `\graphicspath`，每章可单独编译。
- 零 `\todo{}` · 零 lorem ipsum · 每章都有 `\cite{}` · 9/26 前 ≥ 70 页。
- lorem ipsum 清干净之前只分享 `include/Theory.pdf`，绝不分享 `Main.pdf`
  （Day 1 就清掉，所以这条限制立即失效）。

---

## 9 · 9/4 的头三件事 / First three actions on Sep 4

1. **删掉全部 lorem ipsum。** 把 `Introduction.tex` / `Methods.tex` / `Results.tex` /
   `Conclusion.tex` 换成真骨架，带上 RQ、C1/C2/C3 小节标题、图位。改 `Titlepage.tex` 的题目。
   构建一次。**`Main.pdf` 今天就不再是模板。**
2. **写并启动 `exp10_gradient_audit.py`（X1）。** ~1.3 h 的 solve；9/7 读。
3. **从 R1 开始写 Results 章**，把 E1/E1b/E2/E3 从 `notes/part4_experiment_log.tex` 搬到 C1 主线上。

执行时这份计划会另存一份到 `/home/shuyan/thesis/PLAN_2026-09-03_diagnostic.md`。
`PROGRESS.md`、已注册的 proposal、`PLAN_2026-08-23_reframe.md` 全部**不动**。
