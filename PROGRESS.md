# Thesis Progress Tracker / 毕业论文进度跟踪

**Author / 作者:** Shuyan Dou (Chalmers, M.Sc. Complex Adaptive Systems)
**Thesis / 题目:** Model Predictive Control and Reinforcement Learning for Over-actuated Electric Vehicle Control — A Comparative Study with Torque Vectoring
**Supervisors / 导师:** Wenliang Zhang, Kartik Prashant Shetty

> **Purpose / 用途:** Single source of truth for *where I am* and *what's next*.
> Update the **Weekly Log** every week; keep the **Status Snapshot**, **Roadmap**, and **Schedule** current.
> 本文件是"我在哪 / 下一步做什么"的唯一权威来源。每周更新**周志**,保持**状态快照 / 路线图 / 周计划**最新。

---

## 1. Target & assumptions / 目标与假设

**EN**
- **Hard target:** finish the *bulk* of the work — all experiments + a complete first full draft — by **2026-08-31**.
- **Why:** Sep–Oct are reserved for one remaining course + relocation to China; only revision/polish after Aug 31.
- **Reality check:** ~10 working weeks remain (today = **2026-06-25**, ≈ **W9**). Writing must be **interleaved** with experiments.
- **Guiding principle:** *prioritize experiment integrity over scenario breadth*. Fewer methods done rigorously beats all of them done superficially.
- **Compute reality (confirmed 2026-06-21):** training is **CPU-bound on acados MPC solves**, not the neural network — a GPU does **not** accelerate acados. The bottleneck is the number of MPC solves (forward QP + FOP backward sensitivity QP). See Risk register for the mitigation strategy.

**中文**
- **硬性目标:** 在 **2026-08-31** 前完成主体工作——所有实验 + 一份完整的初稿。
- **原因:** 9–10 月留给剩下一门课 + 回国事宜;8 月底后只做修订润色。
- **现实:** 约 10 个工作周(今天 = **2026-06-25**, ≈ **W9**)。写作必须**与实验穿插**进行。
- **指导原则:** *重实验质量,轻场景广度*。少而精胜过多而浅。
- **算力现实(2026-06-21 确认):** 训练瓶颈在 **CPU 解 acados MPC**,不在神经网络——GPU **加速不了** acados。瓶颈是 MPC 求解次数(前向 QP + FOP 反向灵敏度 QP)。缓解策略见风险登记。

---

## 2. Status snapshot / 状态快照 (as of 2026-06-25)

### Done / 已完成
- [x] Environment: acados + leap-c + PyTorch CUDA verified / 环境验证
- [x] Project skeleton (`src/leap_ev/`, configs, tests, experiment numbering) / 项目骨架
- [x] exp01 — kinematic bicycle MPC / 运动学自行车 MPC
- [x] exp02 — dynamic bicycle MPC, DLC at 15 & 30 m/s / 动力学自行车 MPC,双移线
- [x] exp03 — leap-c SAC-FOP differentiable-MPC pipeline reproduced (≈ Strategy C) / 可微 MPC 管线复现
- [x] exp04 / exp05 — CasADi race-car references (learning) / CasADi 赛车参考
- [x] Group vehicle data imported (`data_from_group/`: DefaultVehicle, Pacejka/Brush/Linear tyres, drivetrain) / 课题组车辆数据
- [x] **exp06 — race_car reproduction driver** (`experiments/exp06_race_car_repro.py`): builds the OCP + runs the planner↔env closed loop on the upstream race_car example / race_car 复现薄驱动器
- [x] **Deep understanding of leap-c (7-phase bottom-up study, 2026-06-21):** model → OCP → differentiable controller → gradient-through-MPC (analytic ≈ finite-difference verified) → SAC-FOP training; plus the acados/PyTorch/leap-c architecture, numpy-vs-tensor, FOP-vs-ZOP. Can now modify the model and use leap-c independently. / **吃透 leap-c(七阶段自底向上,2026-06-21):** 从模型→OCP→可微控制器→梯度穿过MPC(解析≈有限差分已验证)→SAC-FOP训练,并理清三者架构、numpy与张量、FOP与ZOP。已能独立改模型、用 leap-c。

### Not started / 未开始
- [ ] **M1 — port the group vehicle into a leap-c example** (the real keystone) / 把课题组车辆搬进 leap-c example(真正的 keystone)
- [ ] M2 — MPC-only baseline validated vs exp05 / 纯 MPC 基线对齐 exp05
- [ ] M3 — Strategy C (SAC-FOP) on the new env / 策略 C
- [ ] M4 — Strategy A (SAC-ZOP) / 策略 A
- [ ] M5 — unified evaluation + comparison (C / A / pure-MPC) / 统一评测与对比
- [ ] M6 — robustness (modeling error, RQ3) + writing / 鲁棒性 + 写作
- [ ] Pure RL baseline (SAC, reuse env) — *done last* / 纯 RL 基线(最后做)
- [ ] Thesis document (`ThesisWriting/` empty) / 论文文档

> **Scope (supervisor, 2026-06-05):** bicycle model only — **drop double-track / 4-wheel torque vectoring**. MPC+RL is the main focus; pure RL last; study path = CasADi race_car + josipkh (exp04/exp05).
> **范围(导师 2026-06-05):** 只用自行车模型——**砍掉双轨/四轮扭矩矢量**。MPC+RL 为主;纯 RL 最后;学习路径 = CasADi race_car + josipkh(exp04/exp05)。

---

## 3. Roadmap: 6 milestones / 路线图:六个里程碑

The arc from "framework understood" to "full draft". M1 is the current and only bottleneck.
从"已理解框架"到"完整初稿"的主线。M1 是当前唯一瓶颈。

```
M1  Port your vehicle into a leap-c example   把你的车搬进 leap-c example   (W9–10) ← NOW
M2  MPC-only baseline, validated vs exp05      纯 MPC 基线,对齐 exp05        (W10)
M3  Strategy C — SAC-FOP on your env           策略 C(可微 MPC,旗舰)         (W10–11)
M4  Strategy A — SAC-ZOP                        策略 A(RL 调权重,近乎免费)     (W11)
M5  Unified evaluation: C / A / pure-MPC        统一评测与对比                 (W12)
M6  Robustness (modeling error) + writing       鲁棒性 + 写作收尾              (W13→W18)
```

- **M1 is the real keystone** — it unlocks M3/M4 almost for free (swap the env; weights are already learnable). / **M1 是真正的 keystone**——做完它,M3/M4 几乎免费(换 env;权重已可学)。
- Strategy B (safety filter) and Strategy D (terminal value fn) are **stretch goals**, deferred/droppable. / 策略 B(安全滤波)和 D(终端价值函数)是 **stretch**,延后/可砍。

---

## 4. M1 detailed steps / M1 详细执行步骤

**Key insight / 核心认知:** Do **not** port raw MATLAB from scratch. Lift **exp05** (already a working CasADi version) into the leap-c example structure. exp05 is the ground truth → lowest risk.
不要从零搬 MATLAB,而是把 **exp05**(已是可用的 CasADi 版本)抬进 leap-c 的 example 结构。exp05 是 ground truth → 风险最低。

Method / 方法: same bottom-up, each step ends in a self-verifiable result (a plot or an equation that holds). 沿用自底向上,每步以"可亲手验证的产出(一张图或一个成立的等式)"结尾。

| Step | Do / 做什么 | Files / 文件 | Acceptance / 验收 |
|------|------------|--------------|-------------------|
| **0** | Decide **task/scenario** (DLC / path-tracking, reuse exp05) and **model fidelity** (which tyre: Linear/Brush/Pacejka). Write `x, u, params, dx/dt` on one page. / 定**任务场景**与**模型保真度**,一页纸写出状态/控制/参数/动力学方程 | — | Can write `dx/dt` by hand / 能手写出 `dx/dt` |
| **1** | `cp -r examples/race_car examples/<your_car>`; edit `dynamics.py` (your params) + `bicycle_model.py` (copy exp05's `define_f_expl_expr`) / 建包,填参数与动力学方程 | `dynamics.py`, `bicycle_model.py` | Hand-computed `dx/dt` matches `f(x,u)` / 手算 `dx/dt` 与函数一致 |
| **2** | Edit `acados_ocp.py`: your cost (ref/progress), your constraints (accel/steer limits), declare learnable weights / 改代价、约束、声明可学权重 | `acados_ocp.py` | Build OCP; solve one open-loop MPC; plot planned trajectory / 解一次开环 MPC 并画规划轨迹 |
| **3** | Edit `env.py`: your reward, init state, termination; reuse exp05 closed-loop logic / 改 reward、初值、终止,复用 exp05 闭环 | `env.py` | Closed-loop lap runs; trajectory plot / 闭环跑通并出轨迹图 |
| **4 (=M2)** | MPC-only closed loop **matches exp05** (trajectory/lap time); write thin orchestrator / 纯 MPC 闭环对齐 exp05;写薄驱动器 | `experiments/expXX.py` | Matches exp05 within tolerance → **keystone done** / 与 exp05 基本一致 → keystone 完成 |

After M1/M2: **M3** = swap cartpole→your-controller in the exp03 SAC-FOP pipeline; **M4** = switch to `run_sac_zop`. Near-free.
做完后:**M3** = 把 exp03 里的 cartpole 换成你的 controller;**M4** = 换 `run_sac_zop`。接近免费。

---

## 5. Schedule W9 → W18 / 周计划

Week numbering continues the original 20-week plan (W1 = 2026-04-28). We are in **W9**. ★ = milestone.
周编号沿用原 20 周计划(W1 = 2026-04-28)。当前 **W9**。★ = 里程碑。

| Week | Dates | Focus / 重点 | Deliverable / 交付 |
|------|-------|--------------|--------------------|
| **W9**  | Jun 23–29 | **M1 start**: port exp05 dynamics → leap-c example (Steps 0–2). In parallel: apply for cluster + recompile acados with OpenMP. / 启动 M1(Step 0–2);并行申请集群、用 OpenMP 重编 acados | example package scaffolded; OCP solves / example 建好、OCP 能解 |
| **W10** | Jun 30–Jul 06 | Finish **M1/M2** (Steps 3–4): env + reward, MPC-only validated vs exp05. Then start **M3 (SAC-FOP)**. / 完成 M1/M2,启动 M3 | ★ MPC-only matches exp05; FOP training starts on cluster |
| **W11** | Jul 07–13 | **M3** tuning/eval + **M4 (SAC-ZOP)** running. Draft method sections. / M3 调优 + M4,写方法学 | ★ Strategy C trained; Strategy A running |
| **W12** | Jul 14–20 | **M5**: unified eval harness + KPIs; C / A / pure-MPC comparison. / 统一评测与对比 | ★ Comparison plots + tables |
| **W13** | Jul 21–27 | **M6 start**: robustness (modeling error, RQ3) + **catch-up buffer**. / 鲁棒性 + 缓冲 | Robustness results (1–2 cases) |
| **W14** | Jul 28–Aug 03 | Pure MPC baseline consolidated; (optional) Strategy B / D stretch. / 纯 MPC 基线;可选 B/D | All core experiments done |
| **W15** | Aug 04–10 | Pure RL baseline (reuse env) + finalize result set (seeds, sensitivity). / 纯 RL + 定稿结果 | Frozen results |
| **W16** | Aug 11–17 | Final figures/tables; freeze. / 出图定稿 | ★ Final figures/tables |
| **W17** | Aug 18–24 | Write: intro, background, method, results. / 写前四章 | Draft ch.1–4 |
| **W18** | Aug 25–31 | Write: discussion, conclusion, polish. / 写讨论结论、润色 | ★ **Full first draft → supervisors** |

> **Writing is not only W17–W18 / 写作不只在 W17–W18:** draft each method's section in the week you build it (W10–W13). By W17 the methodology chapter should be ~80% done.
> 每搭好一个方法,当周就写它的方法学小节(W10–W13)。到 W17,方法章应已 ~80%。

---

## 6. Scope management (must-have vs. drop-if-late) / 范围管理

If compute/time slips, cut in this order — protect the core comparison, not breadth.
若算力/时间吃紧,按此顺序砍——保核心对比,不保广度。

1. **Must-have / 必须有:** M1 example · pure-MPC baseline · **≥1** strong hybrid (Strategy C is the flagship & prototyped in exp03; Strategy A is near-free after M1) · nominal comparison · basic robustness (1–2 cases).
2. **Should-have / 最好有:** the second hybrid; pure RL baseline; multi-seed statistics.
3. **Drop/shorten first / 先砍:** Strategy B (safety filter, most self-contained to defer); extra speed/track scenarios; extra perturbation cases. Pure RL is already last → trim to a single trained policy.

---

## 7. Strategy → leap-c mapping (proposals A–D) / 策略到 leap-c 的映射

**Decision (2026-06-08):** mapped the four proposal categories to leap-c by inspecting `external/leap-c/leap_c/`.
**结论(2026-06-08):** 通过审阅源码把四类提案映射到 leap-c。

Verified facts / 已核实:
- leap-c ships only these RL trainers: `sac`, `sac_fop`, `sac_zop`, `crossq`, `crossq_zop`. / 只有这几个 RL trainer。
- **No** safety-filter/shield/projection code → Strategy B is custom. / 无安全滤波代码 → B 需自写。
- **No** turnkey terminal-value trainer, but OCP exposes a parametric terminal cost (`cost_expr_ext_cost_e` + `p_global`) → Strategy D is partial reuse + custom loop. / 无现成终端价值 trainer,但 OCP 有参数化终端代价 → D 半复用 + 自写训练循环。

**Key insight / 关键洞察:** A and C are the two ends of leap-c's own **ZOP-vs-FOP axis** — its signature comparison. Treat them as that axis (both turnkey).
A 和 C 正是 leap-c 自家的 **ZOP–FOP 轴**(招牌对比)。当作这条轴处理,两者都是现成的。

| Proposal | Mechanism / 机制 | leap-c? | Reuse / Write | Effort |
|----------|------------------|---------|---------------|--------|
| **C** end-to-end diff. MPC + actor-critic / 端到端可微 MPC | gradient flows **through** MPC (First-Order Policy) / 梯度穿过 MPC | ✅ `SacFopTrainer` (exp03 proven) | full reuse, swap env | low |
| **A** MPC as diff. function approximator / MPC 当可微近似器 | NN **sets** MPC params (Zero-Order Policy; Gros & Zanon) / 网络设权重 | ✅ `SacZopTrainer` | reuse, mark weights `learnable` | low |
| **B** MPC as safety filter / MPC 当安全滤波 | RL acts → MPC projects to safe set (Wabersich & Zeilinger) / RL 出动作,MPC 投影到安全集 | ❌ | reuse `diff_mpc` QP + `sac.py`; write integration | med–high |
| **D** RL terminal value fn for MPC / RL 学终端价值 | RL-learned V(x) as terminal cost + warm-start / 学到的 V(x) 当终端代价 | ⚠️ partial | reuse param. terminal cost + critic as V; write loop | high (most novel) |

**Landing order / 落地顺序:** C (flagship, first) → A (near-free, second) → B (custom, deferrable) → D (novelty stretch, last).
C(旗舰,先)→ A(近乎免费,次)→ B(自写,可延)→ D(新颖,stretch,最后)。

---

## 8. Risk register / 风险登记

| Risk / 风险 | Impact / 影响 | Mitigation / 缓解 |
|-------------|---------------|-------------------|
| **CPU-bound MPC solves** (acados, not GPU) make 500k-step training infeasible on laptop / 训练受限于 CPU 解 MPC,笔记本跑不动 50 万步 | Training too slow / 训练过慢 | **Recompile acados with `-DACADOS_WITH_OPENMP=ON -DACADOS_NUM_THREADS=1`** (currently single-thread → batch solver serial); use **many-core cluster CPU nodes** (GPU node has 32–64+ cores); prefer cheaper **ZOP** for bulk; cap `train_steps` at val-curve convergence; checkpoint + SLURM multi-seed / 用 OpenMP 重编 acados、上多核集群节点、大批量用 ZOP、按验证曲线收敛截断步数、checkpoint+多种子 |
| M1 port: exp05 CasADi → acados OCP mismatch (Frenet dynamics, soft constraints, slacks) / 移植失配 | Keystone slips / keystone 拖延 | Follow race_car structure; validate MPC-only vs exp05 before RL; keep exp05 as ground truth / 照 race_car 结构;先 MPC-only 对齐 exp05 再加 RL |
| Differentiable MPC (FOP sensitivities) unstable on the vehicle model / FOP 灵敏度不稳 | Strategy C blocked / C 受阻 | exp03 proves pipeline on cartpole; if unstable, fall back to Strategy A as main hybrid / 不稳就退守策略 A 为主 |
| Cluster queue / access delay / 集群排队或开通延迟 | Heavy runs stall / 重训练受阻 | Apply for access **W9**; develop on laptop meanwhile; run overnight; reserve W13 buffer / W9 就申请;同时本机开发;过夜跑;留 W13 缓冲 |
| Writing left too late / 写作太晚 | Rushed draft / 草稿仓促 | Draft each method in its build week (W10–W13) / 当周写当周的方法 |
| Course + relocation eat September / 9 月被课程和搬迁占满 | No revision time / 没时间修订 | Full draft by Aug 31, only polish after / 8 月底交初稿,之后只润色 |

---

## 9. Weekly log / 周志

> Template / 模板:
> ```
> ### Wn (YYYY-MM-DD – YYYY-MM-DD)
> - Done / 完成:
> - Next / 下一步:
> - Blockers / 阻碍:
> - Notes / 备注:
> ```

### W6 (2026-06-02 – 2026-06-08)
- **Done / 完成:** Created tracker + W6→W18 schedule. Supervisor scope change (bicycle only, MPC+RL focus, pure RL last). Identified framework gap: exp05 is CasADi, leap-c needs an acados `ParameterizedController`. / 建立跟踪表与日程;导师改范围;识别框架缺口。
- **Next / 下一步:** Build the keystone (bicycle MPC as a leap-c example). / 搭 keystone。
- **Notes / 备注:** Target = full draft by 2026-08-31; writing interleaved. / 目标 8-31 交初稿。

### W7–W8 (2026-06-09 – 2026-06-22)
- **Done / 完成:** Built **exp06** (race_car reproduction driver: OCP build + planner↔env closed loop). Completed a **7-phase bottom-up study of leap-c** (2026-06-21): hand-verified bicycle dynamics, solved/plotted open-loop MPC, ran closed-loop lap + hand-tuned weights, **proved gradient flows through MPC** (analytic ≈ finite-difference), ran a SAC-FOP smoke (machinery verified: critic/actor learn, checkpoints written). Clarified architecture (acados/PyTorch/leap-c), numpy-vs-tensor, FOP-vs-ZOP, critic TD learning. **Compute bottleneck identified:** CPU MPC solves, not GPU; acados built without OpenMP. / 建好 exp06;完成 leap-c 七阶段学习(亲手验证动力学、解并画开环 MPC、闭环整圈+手调权重、**证明梯度穿过 MPC**、跑通 SAC-FOP 冒烟);厘清架构、张量、FOP/ZOP、critic;**发现算力瓶颈在 CPU 解 MPC、acados 未开 OpenMP**。
- **Next / 下一步:** Start **M1** (port exp05 → leap-c example). / 启动 M1。
- **Blockers / 阻碍:** none. / 无。
- **Notes / 备注:** Framework now fully understood → de-risks all hybrids. Refined plan into M1–M6 roadmap (§3–4). / 框架已通,拆掉混合策略风险;计划细化为 M1–M6。

### W9 (2026-06-23 – 2026-06-29)
- **Done / 完成:** _(fill in / 待填)_
- **Next / 下一步:** M1 Steps 0–2 (decide task/model, scaffold example package, port dynamics, verify `dx/dt`). Apply for cluster; recompile acados with OpenMP. / M1 的 Step 0–2;申请集群;OpenMP 重编 acados。
- **Blockers / 阻碍:**
- **Notes / 备注:**
