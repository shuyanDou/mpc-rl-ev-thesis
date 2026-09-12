# 毕设完成路线整理（仅整理自本次对话）

> 整理日期：2026-09-09  
> 内容范围：仅收录本次对话中助手已经给出的回答、判断与建议。  
> 本文没有参考或改写工作区中已有的 MD 计划文档，也没有加入新的研究建议。

---

## 一、分析过程中的阶段性判断

### 1. 工作方式与判断标准

我会把这次当作一次“毕业导向的课题重构”：先完整盘点两个工作区、现有笔记/实验/论文草稿与历史记录，再核实外部研究现状，最后给出一个以 10 月底提交为硬约束、允许推翻原方案的最小可行课题和逐周执行计划。判断标准会优先放在可完成、可验证、可写成论文，而不是保留沉没成本。

### 2. 仓库初步判断

初步状态已经暴露出一个重要事实：仓库并不是“没有进展”，而是正处在一次未收口的重构中——旧的双移线/车辆模型与论文草稿被删除或替换，新的圆形/样条赛道、Frenet 模型、MPC 和 SAC-FOP 代码尚未纳入版本控制；同时已经有一份今天生成的重构计划。我会先核对这些改动究竟完成到什么程度，避免把“代码散乱”误判成“研究不可行”。

### 3. Proposal 范围判断

proposal 本身确实过宽：它同时承诺了三种混合架构、纯 RL、过驱动四轮转矩矢量、CarMaker、不同模型复杂度和多维评价；以剩余约 10 周为约束，这不是“需要更努力”，而是必须改研究问题。现有材料最有价值的部分已经转向了可微 NMPC 参数学习、模型失配和“可适应收益上限”，这与 proposal 的大方向仍连续，但范围可以缩到一个可防守的实证问题。下一步我会验证这个收缩方向的代码与数据是不是真的站得住。

### 4. 代码验证判断

代码验证出现了两个层次：基础几何/动力学测试已经通过；MPC 相关测试最初失败只是因为我只激活了 venv、没有加载 acados 动态库路径，不是模型错误。按项目自己的 `activate.sh` 重跑后核心测试正在继续通过。这也说明当前环境可用，但测试入口缺少隔离配置，后续需要把“如何复现实验”写得更可靠。

### 5. 已有实验的核心含义

现有实验已经给出一个非常关键、而且对毕业有利的结论：在当前 RC-car/LMS 设置里，状态内调权重和跨车辆调权重的可获收益只有约 0.05 s，低于实验噪声；多次 RL 训练失败并不意味着没有论文，而是说明原来的“RL 一定要赢 MPC”这个成功标准设计错了。不过，今天那份计划仍偏激进：它又加入了模型参数接口、结构失配、全尺寸 EV 复现和两次 RL。我会用外部文献检查哪些是论文必需，哪些其实应该砍掉。

### 6. 当前真正的临界路径

我也核对了论文成品状态：项目源码 19 个定向测试全部通过，实验资产非常多（约 5.1 GB、218 个 CSV、248 个轨迹包）；但正式论文仍是模板状态，现有 PDF 的标题、作者、摘要、Methods、Results、Conclusion 都还是示例文本。真正的临界路径已经不是“再训练更多模型”，而是尽快锁定一个最低可交付研究问题，把已有技术笔记和实验结论迁入正式论文。接下来我只再检查是否有独立的记忆/资源存档，然后给出最终收敛方案。

---

## 二、最终完整建议

结论先说：你现在不需要重做一个更宏大的毕设，也不应该继续追求原 proposal。最稳妥的毕业路线，是把课题收缩为：

> **Quantifying the Benefit of NMPC Cost-Weight Adaptation under Model Mismatch — An Empirical Study in Frenet-Frame Vehicle Control**

中文可理解为：**模型失配下 NMPC 代价权重自适应的收益空间：基于 Frenet 车辆控制的实证研究。**

核心不再是“训练一个 RL 打败 MPC”，而是先回答：**在什么失配程度下，自适应 MPC 权重究竟有多少可获得收益；已有 SAC-FOP 是否捕获了这个收益，为什么。**

这是一个切实可完成、无论结果正负都能成立的硕士论文。

## 1. 目前的真实状态

你不是“什么都没做出来”，而是研究成果没有被收束成论文。

| 方面 | 当前情况 | 判断 |
|---|---|---|
| 代码 | Frenet 车辆模型、赛道、纯 MPC、可微 MPC、SAC-FOP 已存在；定向测试 `19 passed` | 技术管线已打通 |
| 数据 | leap-c 输出约 5.1 GB，218 个 CSV、248 个轨迹包、多轮训练和扫描 | 实验量已经足够 |
| 关键结果 | E1/E1b/E2/E3 已测量权重调度收益、可行域碎裂、更新频率和跨车辆收益 | 已有论文核心 |
| 正面对照 | CartPole SAC-FOP 从 0.84 提升到约 19.5/20 | 能证明方法在收益充分时可以学习 |
| 车辆 SAC-FOP | 多轮训练没有可靠超过 MPC，且原因有定量分析 | 可作为诊断结果，而不是“失败” |
| 正式论文 | Introduction、Methods、Results、Conclusion、Abstract 仍基本是模板文本 | 当前最大风险 |
| 仓库状态 | 大量新代码未提交，旧模型被删除，leap-c 子模块有未提交修改 | 当前最大工程风险 |

正式论文的 Introduction 仍是模板，可见 [Introduction.tex](/home/shuyan/thesis-paper/include/Introduction.tex:5)。Theory 已有 842 行实质内容，可见 [Theory.tex](/home/shuyan/thesis-paper/include/Theory.tex:5)，但目前几乎没有文献引用，且还存在 TODO 和模板小节。

现有 E1–E3 已经明确得到：

- 90 个圈内权重调度中，最优调度与最优常数权重圈速相同，收益低于预设分辨率，见 [实验记录](/home/shuyan/thesis-paper/notes/part4_experiment_log.tex:735)。
- 在可行性边缘，`Q[0]=0.1796` 崩溃、`0.1797` 完赛；可行域不是光滑边界，而是“筛子”，见 [E1b](/home/shuyan/thesis-paper/notes/part4_experiment_log.tex:805)。
- 20 辆不同参数车辆的 oracle 自适应收益只有约 0.05 s/圈，低于 0.10 s 判定阈值，见 [E3](/home/shuyan/thesis-paper/notes/part4_experiment_log.tex:859)。
- exp06 所谓“RL 赢 0.02 s”实际上是取最优样本造成的选择偏差；按均值判断，没有阶段可靠超过 MPC，见 [RESULTS.md](/home/shuyan/thesis/external/leap-c/output/exp06_sac_fop_less_learnable_param/RESULTS.md:66)。

所以，现在最有价值的问题不是“怎么把 RL 再训好一点”，而是：

> 为什么要学习一个本来几乎没有收益空间的参数？

这就是论文的研究问题。

## 2. 对现有重构计划的修正

现有 [重构计划](/home/shuyan/thesis/PLAN_2026-08-23_reframe.md:1) 的核心洞察是对的：把“方法必须成功”改成“先测量可适应收益空间”。但它还是太大，仍然加入了模型参数接口、结构失配、全尺寸 EV 复现和新 RL 训练。

我的决定是：

- 保留：失配—收益空间曲线。
- 保留：已有 E1/E1b/E2/E3 和 SAC-FOP 失败机制。
- 主平台只用 leap-c RC race-car benchmark。
- `src/ev_tv` 全尺寸车辆只放入附录或 exploratory work，不作为毕业必需结果。
- 默认不再训练任何 RL。
- 删除 mandatory 的 E-B、E-C、E-D、E-E。
- 删除 torque vectoring、over-actuation、CarMaker、DLC、纯 RL、三种混合架构比较。
- 不宣称“第一个 mismatch–gain curve”，因为目前没有充分文献检索支持这个 novelty claim。
- 不把 `A-B` 称为“所有学习方法的理论上界”。它只是：**在给定 Q0 网格、每辆车使用一个常数 Q0 的策略族内的 oracle headroom**。状态相关调度或学习其他参数理论上仍可能超过它。

还有一个文献错误需要修正：计划中提到的安全 weights-varying MPC 不是 “Bethge et al.”，正确作者是 Zarrouki、Spanakakis、Betz。该工作先用 450 次 MOBO 建立安全权重目录，再进行 150 万步、16 个并行环境的 PPO 训练，远超你现在应承担的实验规模；它反而支持你缩小到“先测量收益空间”的路线。[Zarrouki et al.](https://arxiv.org/abs/2402.02624)

## 3. 最终研究问题

建议只保留两个正式 RQ。

RQ1：

> How does plant–model mismatch magnitude affect the achievable closed-loop benefit of per-vehicle NMPC cost-weight adaptation compared with the best shared constant weight?

即：随着 `Cm1/Cr0/Cr2` 失配增大，每辆车独立选择 Q0 相比全车队共享最优 Q0，能够获得多大收益？

RQ2：

> Do state-dependent scheduling and differentiable-MPC reinforcement learning capture a practically meaningful fraction of this headroom, and what limits their performance?

即：已有的圈内调度和 SAC-FOP 是否捕获了有实际意义的收益；如果没有，是收益不足、可行域不连续、评价偏差，还是训练问题导致的？

预期贡献可以写成：

1. 一套在训练前量化 MPC 参数自适应收益空间的实验协议。
2. 一条模型失配程度与 Q0 自适应收益之间的经验曲线。
3. 对不连续可行域、时间分辨率和 best-of-N 偏差的系统分析。
4. 对 SAC-FOP 在车辆 benchmark 上的负结果及六类失败机制的定量诊断。
5. CartPole 正面对照，证明相同学习管线在收益充分时能够成功学习。

这些贡献不依赖 RL 最终赢不赢。

## 4. 唯一必须新增的实验

新增 `exp09_ceiling_vs_mismatch.py`，从已有 `exp07_e3_plant_sweep.py` 改造，而不是另建平台。

### 实验变量

- 失配等级：`m ∈ {0.0, 0.1, 0.2, 0.3, 0.4}`。
- 固定生成 20 个方向向量 `z_i ∈ [-1,1]^3`。
- 第 i 辆车在失配等级 m 下：

  `scale_i(m) = 1 + m z_i`

- 同一组方向在所有 m 下复用，这样 m 是唯一系统变化。
- MPC 始终使用 nominal 模型。
- 每辆车扫描同一组 15 个 Q0，范围限制在预注册的安全区间 `[0.01, 0.17]`。

### 三条曲线

- `C(m)`：默认 `Q0=0.10`。
- `B(m)`：所有车辆共享的最优常数 Q0。
- `A(m)`：每辆车各自选择最优常数 Q0 的 grid oracle。
- 核心量：`H(m)=A(m)-B(m)`。

论文中称它为：

> grid-oracle headroom for per-vehicle constant-Q0 adaptation

而不是 universal upper bound。

### 有效圈定义

一个 rollout 只有同时满足以下条件才算有效：

- 完成整圈；
- 未越界；
- 没有倒车完成；
- QP failure rate 小于 5%；
- `max |n|` 在允许范围内。

主要指标：

- safety-weighted return；
- valid-lap rate；
- 完赛圈速；
- 最大横向偏移；
- solver failure rate；
- Q0 最优值分布。

统计处理：

- 以车辆为单位做 paired bootstrap 置信区间；
- 任何最优 Q0 必须通过 `±1%` 和 `±2%` 参数扰动；
- 不能用“最好的一个 rollout”比较随机 RL 与确定性 MPC；
- 0.02 s 是时间量化单位，低于 0.04 s 的差异默认视为不可分辨；
- score 到秒的转换只能作为 clean-lap 区域的辅助解释，不能在包含 crash 时当作严格等价。

预计约 1200 次 rollout。按现有 E3 的实测速度，大约一夜可以完成。

### 无论得到什么都能写

- 若 `H(m)` 始终低于噪声：结论是这个 benchmark 上学习 Q0 没有足够收益空间。
- 若只在高失配下显著：结论是自适应只在超过某个失配阈值后值得使用。
- 若很早就显著：再讨论 SAC-FOP 为什么没捕获它。
- 若可行域高度碎裂：结论是连续权重学习本身不适合，应该使用经过离线优化的离散安全权重目录，这和 Zarrouki 等人的设计形成直接对话。

只有在 9 月 6 日前同时满足以下条件，才允许启动新 RL：

- `H(m)` 的置信区间下界超过约 0.10 s；
- 选定失配等级上的 Q0 最优区间对 ±2% 扰动稳定；
- 5k-step smoke test 的策略移动方向正确；
- 有时间跑至少 3 个 seed。

否则不再训练，直接使用现有 SAC-FOP 结果。单个新 seed 不足以支持方法性能结论；RL 评价方法研究同样强调指标、重复实验和避免选择偏差的重要性。[Jordan et al.](https://proceedings.mlr.press/v119/jordan20a.html)

## 5. 论文结构

目标是 45–55 页正文，而不是继续扩展理论百科全书。

| 章节 | 页数 | 内容来源 |
|---|---:|---|
| Introduction | 4–5 | 新写：问题、gap、两个 RQ、贡献、范围 |
| Background | 12–14 | 精简现有 Theory：Frenet、NMPC、参数化/可微 MPC、SAC |
| Methods | 10–12 | 从 `part2_technical` 提取；新增 headroom、mismatch、评价协议 |
| Results | 12–14 | exp04、E1/E1b/E2/E3、exp09、已有 SAC-FOP |
| Discussion | 6–8 | 是否值得学习、失败机制、和外部文献比较、限制 |
| Conclusion | 2–3 | 逐条回答两个 RQ |
| Appendix | 不限 | 完整网格、失败机制表、旧探索、全尺寸 EV |

Results 的推荐顺序：

1. 固定 Q0 的性能和可行性地形。
2. 圈内状态相关调度是否有收益。
3. 可行域为什么是筛状而不是光滑区间。
4. 现有宽失配车队的 0.05 s headroom。
5. 新的 mismatch–headroom 曲线。
6. SAC-FOP 相对 headroom 的结果。
7. CartPole 正面对照。
8. 失败机制汇总表。

Theory 只保留支撑实验所需内容。可微 NMPC 的灵敏度理论可引用 [Frey et al.](https://arxiv.org/abs/2505.01353)，MPC+RL 分类用 [Reiter et al.](https://arxiv.org/abs/2502.02133)，模型失配下通过闭环数据学习 MPC cost 的相近工作用 [Hirt et al.](https://arxiv.org/abs/2404.12187)。这些文献说明你的问题是合理研究问题，但不要求你实现它们的全部算法。

## 6. 从现在到十月底的计划

| 周 | 日期 | 必须完成的交付物 |
|---|---|---|
| W1 | 8/24–8/30 | 冻结仓库版本；确认标题/RQ；exp09 smoke；正式 Introduction 骨架；Methods 中实验协议初稿 |
| W2 | 8/31–9/6 | 完整 mismatch sweep；主曲线、结果表、bootstrap CI；作出“是否新训 RL”的最终决定 |
| W3 | 9/7–9/13 | Q0 扰动验证和必要的局部细扫；Results 对应小节写完；**核心实验冻结** |
| W4 | 9/14–9/20 | 整理所有已有 RL 结果和失败机制；Theory 加引用、删 TODO；**绝对实验冻结 9/20** |
| W5 | 9/21–9/27 | Methods 完稿；Results 完稿；Discussion 初稿 |
| W6 | 9/28–10/4 | Conclusion、Introduction 回写、图表统一、参考文献；形成完整 draft v1 |
| W7 | 10/5–10/11 | 自审：RQ 是否逐条回答、数字是否可追溯、全部图表/引用/附录；形成 examiner-ready PDF |
| W8 | 10/12–10/18 | 修改语言、压缩冗余；准备 20–25 分钟 presentation 和答辩问题 |
| W9 | 10/19–10/25 | presentation/opposition 窗口；根据意见做最终修改 |
| W10 | 10/26–10/30 | 最终检查与上传；10/31 只作为事故缓冲，不作为工作日 |

## 7. 止损规则

这些规则比具体模型选择更重要。

- 任何新增代码任务连续两天没有形成 CSV 或图，就停止并降级。
- 9 月 13 日之后不再增加研究问题。
- 9 月 20 日之后不再运行新实验。
- 不升级 leap-c、acados 或 PyTorch；当前版本已经能工作。
- 不再实现新控制架构。
- 不因负结果调整评价指标或 reward。
- 不用最佳 checkpoint 代替均值。
- 不把单 seed 当成算法性能结论。
- 每周至少生成一次完整论文 PDF。
- 每产生一张图，立即写完它对应的 Methods、Results 和 caption。
- 全尺寸 EV、torque vectoring、CarMaker、纯 RL 都只能进入 Limitation/Future Work。

## 8. 未来 72 小时

1. 先保存当前状态：为根仓库和 dirty leap-c 建立明确的 thesis-freeze 分支/提交，禁止清理或覆盖现有数据。
2. 把正式论文标题页、作者和章节标题换成新课题；不要再让主 PDF 显示模板内容。
3. 将 E3 脚本复制为 exp09，加入 mismatch level、固定方向车队、resume 和 CSV 输出。
4. 只跑 `m=0` 与 `m=0.2` 的两辆车 smoke，确认同一 Q0 能复现旧结果。
5. 在 smoke 运行时写完 Methods 中的“Mismatch protocol”和“Headroom metric”。
6. 第三天必须出现一张即使数据不完整的 mismatch–headroom 草图。出现图，课题就从“卡住”变成了可推进的论文。

最后需要说清一件事：“技术上自己干”完全可行，但“毕业手续全部自己完成”不可能。Chalmers 当前课程要求还包括批准的论文、答辩、对另一篇论文的 opposition，以及参加其他 presentation；这些是正式毕业条件，不是向导师寻求研究建议。[Chalmers EENX60 syllabus](https://www.chalmers.se/en/education/your-studies/find-course-and-programme-syllabi/course-syllabus/EENX60/)

因此可以暂时不和导师讨论技术方向，但最迟 9 月 20 日必须启动答辩和 opposition 的行政安排。它不影响你现在按上述路线独立推进。

按这个收缩方案，十月底完成是现实的。真正必须防止的不是实验失败，而是继续扩题、继续训练，以及直到十月才开始把笔记写进正式论文。
