# 回归原 Proposal：EV Torque Vectoring DLC 逐步执行手册

> **状态：已暂停（2026-09-03）**  
> 除非 Shuyan 明确指定“恢复第 X 步”，否则不修改代码、不运行测试、不启动训练、
> 不生成正式结果、不继续改论文。当前没有后台训练或实验进程。  
> 科学协议见 [`EV_TV_DLC_PROTOCOL.md`](EV_TV_DLC_PROTOCOL.md)；本文负责执行顺序、
> 工时、输入、操作、输出、验收和记录。

## 0. 如何使用这份文档

每次只恢复一个编号步骤。开始前读该步的“输入”，结束后逐项检查“验收”，再把状态从
`[ ]` 改成 `[x]`，并填写末尾的单次工作记录。没有通过验收就不能进入下一步。

状态含义：

- `[x]`：实现和该阶段的针对性 smoke 已完成。
- `[~]`：只完成了部分实现或 smoke，不能当作正式结果。
- `[ ]`：尚未执行。
- `BLOCKED`：写清阻塞证据，不用“继续调参”掩盖问题。

三类产物必须分开：

1. **正式产物**：固定协议、正式 seeds、正式 checkpoint，可写进主结果。
2. **预备产物**：用于验证物理方向和接口，只能帮助决策。
3. **临时产物**：位于 `/tmp`，随时可能消失，绝不能引用进论文。

实验输出目录命名规则（2026-09-08 确认）：每个正式或预备实验的默认输出目录必须以该脚本的
实验编号开头。例如 exp10 写入 `output/exp10_ev_dlc_mpc/`，exp11 写入
`output/exp11_ev_dlc_sac/`。不得再把多个实验混放进 `output/ev_tv_dlc/`。本规则只改变今后运行
的默认位置；已经存在的旧输出不自动移动或删除，以免破坏记录。

## 1. 不再改变的论文问题

题目暂定为：

> Comparative Evaluation of MPC, Reinforcement Learning, and Residual MPC--RL for
> Torque-Vectoring Control of an Over-Actuated Electric Vehicle in a
> Double-Lane-Change Manoeuvre

- **RQ1**：Pure MPC、Pure SAC、Residual SAC+MPC 的完成率、跟踪、安全和计算开销有何差异？
- **RQ2**：Torque vectoring 开启后，各方法的误差、侧偏、横摆稳定性和轮胎利用率改变多少？
- **RQ3**：未见过的低摩擦和轮胎侧偏刚度失配会造成多大零样本性能退化？

停止条件是完整结果矩阵，不是 Hybrid 必须赢。永久不加入 CarMaker、第二种 hybrid、
23 状态整车、能耗优化、真实车辆部署或新的 LEAP-C mini-car 实验。

## 2. 当前停点：已经发生了什么

### 2.1 仓库状态

- 当前代码仓库：`/home/shuyan/thesis`
- 当前分支：`ev-tv-dlc`
- 论文仓库：`/home/shuyan/thesis-paper`，仍在 `main`
- **两个仓库都有未提交改动。没有为本轮工作创建 commit。**
- 分支只能保护后续 commit；未提交改动从 `master` 一起带到了新分支，不能把当前状态误认为
  已有可恢复快照。
- `external/acados` 和 `external/leap-c` 也显示非干净状态。恢复时先审计，不能批量提交或回滚。

### 2.2 已实现代码及作用

| 状态 | 文件 | 做了什么 | 应产生什么 |
|---|---|---|---|
| `[x]` | `src/ev_tv/vehicle/params.py` | 新增全尺寸 `VehicleParams`，含几何、质量、轮胎、电机、摩擦和限制 | 单一车辆参数源 |
| `[x]` | `src/ev_tv/reference/dlc.py` | 五次平滑的 ISO 3888-1-inspired DLC、航向/曲率、车辆包络、12 维观测 | 可画中心线并查询 reference |
| `[x]` | `src/ev_tv/vehicle/tyre.py` | combined-slip brush/Fiala 饱和 | 每轮 `Fx/Fy/utilization` |
| `[x]` | `src/ev_tv/vehicle/double_track.py` | 7 状态四轮双轨 plant、接地点速度和 RK4 | 下一状态及轮胎诊断 |
| `[x]` | `src/ev_tv/vehicle/torque_allocator.py` | `Fx/Mz` 到四轮扭矩的有界最小范数分配；TV-off 左右等扭矩 | commanded/achieved force 和扭矩 |
| `[x]` | `src/ev_tv/controllers/speed.py` | 所有方法共用的纵向速度 PI | 总纵向力请求 |
| `[x]` | `src/ev_tv/vehicle/dynamic_bicycle.py` | MPC 使用的 7 状态动态单轨预测模型 | NumPy/CasADi 动力学 |
| `[x]` | `src/ev_tv/controllers/dlc_mpc.py` | acados NMPC，输入为转向速率和直接横摆力矩 | `ControlResult` 和求解时延 |
| `[x]` | `src/ev_tv/envs/dlc_env.py` | 共用 Gym 环境及 residual wrapper | 相同 plant/reward/终止规则 |
| `[x]` | `src/ev_tv/metrics/dlc.py` | rollout 与 episode KPI 汇总 | 一行 KPI 字典及轨迹 |
| `[~]` | `src/ev_tv/controllers/sac.py` | 从 checkpoint 加载 Pure/Residual SAC actor 的推理适配器 | 与 MPC 相同的控制器接口 |
| `[~]` | `experiments/exp11_ev_dlc_sac.py` | SAC 课程、训练、validation、best/last checkpoint | 每个方法/TV/seed 的训练目录 |
| `[~]` | `experiments/exp12_ev_dlc_evaluate.py` | 固定三种 plant 条件和配对 seeds 的正式矩阵入口 | `episodes.csv`、manifest、轨迹 NPZ |
| `[~]` | `experiments/exp13_ev_dlc_analyze.py` | 聚合、bootstrap 配对差值和核心图 | 主表、TV/mismatch 表和 PNG |
| `[x]` | `pyproject.toml` | 将 pytest 收集范围限定到 `tests` | 避免收集 `external/acados` 测试 |

`[~]` 表示入口跑通过，但还没有经历正式 20k smoke、完整课程、三 seeds 训练和正式矩阵。

### 2.3 已做验证，哪些数字可以相信到什么程度

#### Plant 预备验证

`experiments/exp09_ev_plant_smoke.py` 已运行，产物在：

- `output/ev_tv_dlc/plant_smoke/plant_smoke.npz`
- `output/ev_tv_dlc/plant_smoke/plant_smoke.png`

图已人工查看：正转向和正差动横摆力矩方向一致，轮胎利用率未超过模型上限。它是物理方向
smoke，不是论文对比实验。

#### MPC 预备 baseline

`experiments/exp10_ev_dlc_mpc.py` 已在 50、60、70 km/h 运行，产物在
`output/ev_tv_dlc/mpc_baseline/`。只有 **70 km/h CSV 是横摆力矩归一化修正后的当前结果**；
50/60 km/h 文件产生于修正前，恢复时必须重跑或明确归档，不能混用。

70 km/h、nominal、单一 seed 的预备结果：

| 模式 | 成功 | 时间 | 横向 RMS | 最大横向误差 | 最大侧偏角 | 横摆违约率 | 最大轮胎利用率 | solver fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TV-off | 是 | 6.55 s | 0.1226 m | 0.2751 m | 0.0571 rad | 0.1679 | 0.7801 | 0 |
| TV-on | 是 | 6.55 s | 0.1023 m | 0.2345 m | 0.0504 rad | 0.0076 | 0.8646 | 0 |

这只能说明“实现值得继续”，不能支持统计结论，也没有完成一次预定义 MPC 小网格调参。

#### SAC/Residual 接口 smoke

- Pure SAC：仅运行 8 steps，seed 99，TV-on。
- Residual SAC：仅运行 2 steps，seed 98/97，TV-off/on。
- 它们验证了 reset、action shape、validation、日志和 best/last checkpoint 能贯通。
- steps 太少，没有验证学习效果；不能叫“训练完成”。
- 临时产物位于 `/tmp/ev_tv_sac_smoke/`，会消失。
- 当前 8-step pure smoke 测得约 9.7 steps/s，但没有进入正常 batch update，不能用于估算正式训练。

#### 评估与统计链 smoke

仅用 Pure MPC、1 个 evaluation seed 跑了 `2 TV x 3 plant = 6` 个 episode。
临时产物位于 `/tmp/ev_tv_formal_smoke/`：

- `episodes.csv`
- `manifest.json`
- `analysis/main_results.csv`
- `analysis/paired_tv_effects.csv`
- `analysis/mismatch_degradation.csv`
- 四张 smoke 图

该单 seed smoke 中 TV-off 在两个 mismatch 条件失败、TV-on 完成，但这仍不是正式结果。

#### 测试状态

- reference/env/SAC adapter 针对性测试：10 passed。
- MPC 针对性测试：2 passed。
- acados runtime 已验证可在未预先 source 的 Python 进程中加载。
- **所有最终修改之后尚未运行完整 `pytest tests -q`，所以全套测试状态未知。**

### 2.4 论文当前状态

本轮中只开始修改了：

- `include/frontmatter/Titlepage.tex`：换成 EV--DLC 标题，并指向新封面图。
- `include/frontmatter/Abstract.tex`：换成 EV--DLC 的工作版摘要。

执行被暂停时，以下情况仍存在：

- Introduction/Theory/Methods/Results/Discussion/Conclusion 主体仍主要是旧的诊断型研究内容。
- `figure/ev_dlc/mpc_70kmh.png` **尚不存在**，但 Titlepage 已引用它。
- `Main.pdf` 尚未按新标题重新构建。
- 因此当前论文源文件处于“部分切题、预计无法完整构建”的中间状态。
- 论文仓库原本就有大量未提交改动；不得把它们全部归为本轮改动或直接覆盖。

## 3. 恢复后的唯一执行顺序

### Step 0 — 建立真正可恢复的工作快照

**状态：** `[ ]`  
**专注工时：** 1.5--2 h  
**目的：** 先分清旧改动、本轮 EV 改动和临时产物，再继续研究。

输入：两个 dirty worktree、当前分支 `ev-tv-dlc`。

操作：

1. 分别保存两个仓库的 `git status`、`git diff --stat` 和完整 patch。
2. 逐文件审查，不使用 `git add -A`，不删除未知文件。
3. 将本轮 EV 文件和用户原有改动分组记录。
4. 用户确认后，才创建一个有意义的 checkpoint commit；论文仓库单独处理。

建议只读命令：

```bash
cd /home/shuyan/thesis
git status --short --branch
git diff --stat
git diff > /tmp/thesis_before_resume.patch

cd /home/shuyan/thesis-paper
git status --short --branch
git diff --stat
git diff > /tmp/thesis_paper_before_resume.patch
```

输出：一份变更归属清单、两个 patch、经确认的恢复点。

验收：

- [ ] 能回答每个 tracked 删除/修改来自哪里。
- [ ] EV 新文件列表明确。
- [ ] 没有误提交大型输出、`/tmp` 文件或第三方 build artifact。
- [ ] 用户明确批准 commit 范围后才提交。

### Step 1 — 恢复绿色测试基线

**状态：** `[ ]`  
**专注工时：** 1.5--3 h

操作：

```bash
cd /home/shuyan/thesis
source activate.sh
pytest tests -q
```

若失败，只修复与 EV 主线直接有关的回归；先记录失败命令、traceback 和根因，再改代码。

输出：完整 pytest 日志和通过数量。

验收：

- [ ] `pytest tests -q` 零失败。
- [ ] 不通过跳过大量测试来获得绿色结果。
- [ ] `external/acados` 测试未被收集。

### Step 2 — 重新确认 M1 物理闸门

**状态：** `[~]`（已有 smoke，尚未形成正式闸门记录）  
**专注工时：** 3--4 h

操作：

```bash
python experiments/exp09_ev_plant_smoke.py
```

补充或确认自动测试：等扭矩无附加 TV 横摆力矩、左右差动方向正确、摩擦椭圆不超限、积分步长
减半后轨迹无明显漂移。

输出：更新的 NPZ/PNG、四项闸门表和测试日志。

验收：

- [ ] 四项物理闸门全部有数值证据。
- [ ] 符号、单位、轮序 FL/FR/RL/RR 被写入 Methods 草稿。
- [ ] 若失败，停在本步，不进入 MPC 调参。

### Step 3 — 固定 reference 与实验语义

**状态：** `[~]`  
**专注工时：** 2 h

操作：确认是否拥有可合法引用的 ISO 3888-1 正式几何。没有正式尺寸时，不再查找或猜测，
全文固定称为 **ISO 3888-1-inspired DLC**，并冻结当前五次曲线、125 m 路长、3.5 m 横移和
车辆包络。

输出：reference 图、参数表、Methods 一段定义。

验收：

- [ ] 代码、图题、摘要、Methods 使用同一名称。
- [ ] 车辆 footprint 而非 CoG 单点用于出界判定。
- [ ] 此后不改 DLC 几何。

### Step 4 — MPC 唯一一次小网格与权重冻结

**状态：** `[ ]`  
**专注工时：** 8--10 h  
**机器时间：** 2--6 h

当前只有手调预备 baseline；恢复时先实现一个固定、小规模、可枚举的权重网格入口。网格必须在
运行前写入 manifest，排序规则固定为：成功/安全第一，RMS 横向误差第二，计算时延用于报告而不
反复追逐。

输出：每组权重一行 CSV、选择理由、冻结后的权重和 commit。

验收：

- [ ] 网格定义在运行前固定。
- [ ] 同一组 paired seeds 比较所有候选。
- [ ] 选定权重写入协议，不再进行第二轮网格。
- [ ] 不因为 TV-on/off 某一方好看而使用不同的隐藏规则。

### Step 5 — 主速度选择与 Pure MPC 正式 baseline

**状态：** `[~]`（70 km/h 单 seed 已成功）  
**专注工时：** 4--5 h

速度规则不变：从 70、60、50 km/h 依次选择 nominal TV-on MPC 成功率至少 95% 的最高速度。
重跑 50/60 km/h 以消除旧控制缩放产生的过期文件，但只有速度选择所需的数据进入记录。

```bash
python experiments/exp10_ev_dlc_mpc.py --speed-kmh 70
python experiments/exp10_ev_dlc_mpc.py --speed-kmh 60
python experiments/exp10_ev_dlc_mpc.py --speed-kmh 50
```

输出：主速度决策、TV-on/off baseline CSV/NPZ/PNG。

验收：

- [ ] 主速度由预先定义规则决定。
- [ ] 50/60 旧结果被标为 obsolete 或被当前版本重跑覆盖。
- [ ] 两个 TV 模式 solver exception 为零。
- [ ] MPC 权重和主速度冻结。

### Step 6 — 四个 20k 学习 smoke

**状态：** `[ ]`  
**专注工时：** 4--6 h  
**机器时间：** 由实测 steps/s 决定

每个组合只用 seed 0 做 20k smoke，并为避免课程因素干扰速度测量使用 `--single-stage`：

```bash
python experiments/exp11_ev_dlc_sac.py --method pure_sac     --tv off --seed 0 --train-steps 20000 --single-stage
python experiments/exp11_ev_dlc_sac.py --method pure_sac     --tv on  --seed 0 --train-steps 20000 --single-stage
python experiments/exp11_ev_dlc_sac.py --method residual_sac --tv off --seed 0 --train-steps 20000 --single-stage
python experiments/exp11_ev_dlc_sac.py --method residual_sac --tv on  --seed 0 --train-steps 20000 --single-stage
```

一次最多并行两个，且必须是不同输出目录。记录每个组合的 wall time、steps/s、显存/CPU、validation
成功率、return、最大误差和 checkpoint 是否可重新加载。

输出：四个 20k smoke 目录和一张 go/no-go 表。

验收：

- [ ] 训练确实跨过 batch size 256 并发生 actor/critic update。
- [ ] observation/action/reward 无 NaN/Inf。
- [ ] best 和 last policy 都能独立加载并 rollout。
- [ ] Residual 每一步不超过执行器范围 20% 的 residual。
- [ ] 用实测 steps/s 更新 12 个正式 run 的结束时间。

### Step 7 — 唯一一次 RL 修正窗口

**状态：** `[ ]`  
**专注工时上限：** 6 h

只允许根据 Step 6 的明确证据修改一次 reward 或训练超参数。不能同时大改 observation、reward、
网络和 MPC。修改前写假设，修改后重复最小 smoke。若没有明确 bug，保持冻结配置：3x256 ReLU、
batch 256、learning rate `3e-4`。

本步还必须审查两个当前未完全验证的点：

1. 课程阶段间 actor/critic/checkpoint transfer 是否正确。
2. “安全优先 best checkpoint”目前主要依靠成功/失败约 100 分的 reward 排序，是否需要实现显式的
   lexicographic success/safety 排序。正式训练前必须做出并记录决定。

输出：一页修正记录；若无修改，也要写“无修改及理由”。

验收：

- [ ] 只有一次修正机会。
- [ ] 修改前后用相同 seed 和评价方式。
- [ ] 最终配置写入 manifest 并冻结。

### Step 8 — 12 个正式训练 run

**状态：** `[ ]`  
**专注工时：** 6 h 启动与监控  
**机器时间预算：** 40--100 h

矩阵为 `2 methods x 2 TV modes x 3 seeds = 12 runs`：

- Pure SAC：每个 run 上限 300k steps。
- Residual SAC：每个 run 上限 200k steps。
- seeds 固定为 0、1、2。
- 默认三阶段课程：lane keeping -> 50 km/h DLC -> 主速度 DLC。
- 只在 nominal plant 上训练。

每次运行只改变命令中的 `method/tv/seed`；输出目录自动隔离。完成一个 run 就核对 manifest、训练
曲线、best/last checkpoint 和 wall time。机器跑时做论文，不盯终端。

验收：

- [ ] 12 个 manifest 齐全且 git commit 一致。
- [ ] 12 组 best/last actor 都存在并能加载。
- [ ] 没有用 mismatch plant 训练。
- [ ] 没有超过步数上限补训“直到赢”。

### Step 9 — 正式 420-episode 评估矩阵

**状态：** `[ ]`  
**专注工时：** 5--7 h  
**机器时间：** 3--8 h

完整行数预期：

- Pure MPC：`2 TV x 3 plant x 10 eval seeds = 60`。
- 每个学习方法：`2 TV x 3 train seeds x 3 plant x 10 eval seeds = 180`。
- 两个学习方法共 360，加 MPC 共 **420 行**。

```bash
python experiments/exp12_ev_dlc_evaluate.py
```

评估 controller 始终保留 nominal 模型；变化只发生在仿真 plant。10 个 evaluation seeds 在所有
方法、TV 和 plant 条件间配对。

输出：`episodes.csv`、`manifest.json`、checkpoint SHA-256、420 个压缩轨迹文件。

验收：

- [ ] CSV 恰好 420 行且组合无缺失/重复。
- [ ] 每行有 method、TV、plant、train/eval seed、KPI、时延、commit。
- [ ] mismatch 没有被用于再训练或挑 checkpoint。
- [ ] 实验冻结；之后只修明确数据/代码 bug。

### Step 10 — 统计、核心图和结果冻结

**状态：** `[ ]`  
**专注工时：** 6 h

```bash
python experiments/exp13_ev_dlc_analyze.py
```

输出必须包括：

1. `main_results.csv`：方法 x TV x plant 的主表和 95% bootstrap CI。
2. `paired_tv_effects.csv`：同一 train/eval seed 下 TV-on 减 TV-off。
3. `mismatch_degradation.csv`：同一策略下 mismatch 减 nominal。
4. DLC 轨迹/车辆包络图。
5. 成功率、跟踪、稳定性和时延图。
6. Pure/Residual SAC 训练曲线。

验收：

- [ ] 配对比较的 key 正确。
- [ ] NaN 仅出现在失败 episode 的完成时间等合理位置。
- [ ] 图中单位、样本数、TV/plant 标签完整。
- [ ] 随机抽取 5 个表格数字追溯到 episode CSV。
- [ ] 即使 Residual 没有赢，也停止实验并照实报告。

### Step 11 — 论文恢复和并行写作

**状态：** `[~]`（仅标题与工作版摘要开始切换）  
**总专注工时：** 64--68 h，其中前五周每天保留 1.5 h

恢复后的第一件论文工作是解除当前中间状态：生成/复制新的 EV-DLC 封面图，或暂时取消不存在的
图引用，然后确认 `Main.pdf` 可构建。接着按顺序彻底移除旧诊断型主线：

| 写作块 | 工时 | 完成定义 |
|---|---:|---|
| Introduction + RQ + scope | 8 h | 三个 RQ、贡献、边界与代码协议一致 |
| Theory | 12 h | 双轨/单轨、轮胎、TV/分配、NMPC、SAC、residual |
| Methods | 14 h | 参数、方程、环境、训练、seeds、KPI、统计可复现 |
| Results | 10 h | 只引用正式 CSV 和固定脚本产生的图 |
| Discussion | 7 h | 公平性、模型简化、负结果、局限性 |
| Conclusion + Abstract | 5 h | 逐项回答 RQ，摘要数字全部可追溯 |
| 引用、图表、语言、构建 | 8--12 h | 零 todo/lorem，引用与交叉引用无错误 |

页数里程碑仍作为防止只写代码的约束：8、16、25、35、45 页，然后完整初稿。页数不是质量指标，
但每周必须同时有代码产物和可读正文。

验收：

- [ ] 主章节不再把 mini-car/gradient diagnostic 当论文主问题。
- [ ] 零 `lorem ipsum`，零 `\todo{}`。
- [ ] 所有结果数字可回到正式 CSV。
- [ ] 所有图可回到脚本和 manifest。
- [ ] `Main.pdf` 从标题到参考文献连续可读。

### Step 12 — 复现抽查、答辩和最终缓冲

**状态：** `[ ]`  
**专注工时：** 24--36 h

- 从空输出目录抽查一个 MPC、一个 Pure SAC、一个 Residual episode。
- 核对 checkpoint hash、seed 和主表中的对应行。
- 制作 15--20 分钟幻灯片。
- 准备模型简化、TV 定义、公平性、低附着失败、negative result 和局限性的问答。
- 不增加控制器、plant 条件或新研究问题。

验收：可交付 PDF、可复现抽查记录、幻灯片和问答提纲齐全。

## 4. 恢复后的建议日历与专注小时

日期从实际恢复日顺延；不要再绑定 2026-09-04。每天最多 6 个专注小时，6 天工作、1 天休息。

| 周 | 技术/实验 | 论文 | 总专注小时 | 目标 |
|---|---:|---:|---:|---|
| 恢复周 1 | 27 h | 9 h | 36 h | Step 0--3，M1 闸门和可构建论文骨架 |
| 恢复周 2 | 27 h | 9 h | 36 h | Step 4--5，MPC 权重/主速度冻结 |
| 恢复周 3 | 27 h | 9 h | 36 h | Step 6--7，四个 20k smoke、RL 配置冻结 |
| 恢复周 4 | 18 h | 18 h | 36 h | Step 8，12 个训练在后台运行，Methods 成稿 |
| 恢复周 5 | 18 h | 18 h | 36 h | Step 9--10，420 行实验和 Results |
| 恢复周 6 | 0--6 h | 30--36 h | 36 h | 完整初稿 |
| 恢复周 7 | 0 h | 24--36 h | 24--36 h | 返修、复现抽查、答辩版本 |

每天建议固定两个块：4.5 h 技术/数据 + 1.5 h 正文。机器等待不计专注小时；训练启动后立即转写作。

工程专注时间累计上限仍为 150 h。达到上限后冻结代码，把剩余时间全部投入论文。

## 5. 每次工作的记录模板

每完成一次 1--6 h 工作块，在本文件末尾复制并填写：

```markdown
### YYYY-MM-DD — Step X — 简短名称

- 开始/结束：HH:MM--HH:MM
- 专注时间：X.X h
- 本次唯一目标：
- 开始前 git commit/status：
- 执行命令：
- 修改文件：
- 生成文件：
- 关键数值：
- 验收项：通过 / 未通过
- 失败或异常及原始证据：
- 做出的决定及理由：
- 下一步（只能写一个编号）：
```

训练 run 额外记录：method、TV、training seed、步数、设备、开始/结束时间、steps/s、输出目录、
best/last checkpoint、validation success 和 manifest commit。

## 6. 恢复口令

为了避免一次又展开整份计划，恢复时只需明确说：

> 恢复执行 Step 0。只做该步，完成后汇报输入、改动、产物和验收，不自动进入 Step 1。

后续每一步使用同样格式。除非用户另行授权，不自动串行执行下一步，也不自动启动长训练。

## 7. 工作记录

### 2026-09-03 — 暂停点记录

- 专注时间：未重新估算；本条只记录已经发生的实施。
- 本次目标：将 EV-DLC 主线从概念推进到可运行的平台和实验入口。
- 分支：`ev-tv-dlc`，HEAD `2a48a4755aa0c986b164722e0d5f4e2f73365a80`，未提交改动很多。
- 完成：M1 核心代码、70 km/h MPC 预备闭环、SAC/Residual 接口 smoke、MPC-only 评估/分析 smoke。
- 未完成：全量测试、MPC 小网格、20k smoke、正式训练、420 行矩阵、完整论文切题和 PDF 构建。
- 风险：50/60 km/h 是旧缩放结果；临时 smoke 位于 `/tmp`；论文封面引用尚不存在；两个仓库均 dirty。
- 决定：按用户要求暂停。下一步只能是 Step 0，且需用户明确恢复。

## 8. 本次对话的完整实施审计

本节记录从用户提出“回归原 Proposal”到要求暂停为止，本对话中实际执行过的操作。
它不是根据当前工作树猜测出来的，而是按本对话中的工具调用、测试输出和生成产物整理。

### 8.1 对话开始时的背景和约束确认

首先检查了原 Proposal、现有代码、诊断计划和论文仓库，确认当时存在两条互相冲突的路线：

- 原 Proposal 路线：全尺寸过驱动 EV、DLC、MPC/RL/Hybrid、Torque Vectoring 和 mismatch。
- 后来的诊断路线：LEAP-C mini-car、Frenet/MPCC、SAC-FOP 和梯度诊断。

本对话接受用户给出的新计划，将主线固定为：

- 全尺寸 7 状态平面 EV。
- 动态单轨 MPC 预测模型和非线性四轮双轨 plant。
- Pure MPC、Pure SAC、Residual SAC+MPC 三种方法。
- TV-on/off、nominal、`mu=0.7`、侧偏刚度 80% 三类评估条件。
- Hybrid 不必胜过 MPC；完成矩阵即停止。

同时遵守了以下边界：没有继续启动 mini-car/SAC-FOP 实验，没有引入 CarMaker、第二个 hybrid、
23 状态模型、能耗优化或真实车辆部署。

### 8.2 Git 和计划层面的操作

实际操作：

1. 尝试创建 EV 专用分支时，因为 `.git` 写权限限制第一次失败。
2. 经权限批准后成功建立并切换到分支 `ev-tv-dlc`。
3. 没有创建 commit，也没有执行 `git reset`、`git checkout --`、删除文件或清理用户改动。
4. 新建科学协议 `EV_TV_DLC_PROTOCOL.md`。
5. 在 `PLAN_2026-09-03_diagnostic.md` 顶部加入归档说明，没有删除其历史内容。
6. 更新 `README.md`，把项目说明从旧 Phase 1/SAC-FOP 语义改成当前 EV-DLC 入口和状态。
7. 用户要求暂停后，将协议状态改为 `PAUSED`，并新建本逐步执行手册。

对应文件：

| Git 视角 | 文件 | 本对话的变更 |
|---|---|---|
| 新增 | `EV_TV_DLC_PROTOCOL.md` | 固定研究问题、模型接口、实验矩阵、停止条件、工时预算、运行命令；随后标为暂停 |
| 新增 | `PLAN_2026-09-03_EV_TV_DLC_STEP_BY_STEP.md` | 记录停点、Step 0--12、工时、命令、产物、验收和恢复口令 |
| 修改 | `PLAN_2026-09-03_diagnostic.md` | 顶部加入 `ARCHIVED -- DO NOT EXECUTE` 和新协议链接 |
| 修改 | `README.md` | 更新研究目标、完成状态、目录说明和常用命令 |

### 8.3 车辆参数、reference 和 plant

#### `src/ev_tv/vehicle/params.py` — 修改

保留原有 `FrenetKinematicParams`，新增冻结的 `VehicleParams`：

- 质量 `2287.2 kg`、横摆惯量 `3499.319 kg m^2`。
- 前后轴距 `lf=1.357 m`、`lr=1.380 m`、轮距 `1.609 m`。
- 车长/车宽、前后轮侧偏刚度、纵向刚度、轮胎摩擦系数和轮半径。
- 四电机扭矩/功率/传动比、空气阻力和滚阻。
- 转向角、转向速率、直接横摆力矩和侧偏角限制。
- 静态四轮法向载荷、轮端扭矩/力、空气阻力因子和安全参数覆盖接口。

目的：让 plant、MPC、allocator 和评估只从一个参数对象取值，避免不同方法使用不同车辆。

#### `src/ev_tv/reference/dlc.py` — 修改

实现/补充：

- `DLCReference` 和 `DLCReferenceSample`。
- 125 m 路段、3.5 m 横移、两段五次 smoothstep lane change。
- 中心线、航向、曲率、速度 reference 和 horizon preview。
- 车辆矩形 footprint 对道路 corridor 的 signed clearance。
- 12 维学习观测：横向/航向/速度误差、`vy`、`r`、转角、进度、三点曲率预瞄和前一控制。
- 固定 `DLC_OBSERVATION_SCALE`，确保训练和离线推理使用同一归一化。
- 将 `lane_offset=0` 设为合法值，用于课程第一阶段 lane keeping。

因为没有在本对话中取得可引用的正式 ISO 尺寸，代码和协议有意使用
`ISO 3888-1-inspired`，没有宣称严格 ISO 3888-1。

#### `src/ev_tv/vehicle/tyre.py` — 修改

实现 `BrushTyre` 和 `TyreForceResult`，根据侧偏角、纵向力请求、法向载荷、摩擦和侧偏刚度计算
combined-slip 轮胎力，并在摩擦极限处饱和。由于计划明确不加入轮速状态，纵向输入采用接地点力
请求，而不是从 wheel slip dynamics 反算。

#### `src/ev_tv/vehicle/double_track.py` — 新增

实现非线性四轮双轨仿真 plant：

- 状态顺序固定为 `[X, Y, psi, vx, vy, r, delta]`。
- 轮序固定为 `FL, FR, RL, RR`。
- 根据每个轮位和车身速度计算接地点速度、侧偏角和轮胎力。
- 前轮力根据转角旋转回车身坐标。
- 汇总纵向力、横向力和横摆力矩，加入空气阻力和滚阻。
- 使用 RK4 和可选 substeps 积分。
- 返回每轮力、利用率、侧偏角、总横摆力矩等 `PlantDiagnostics`。

#### `src/ev_tv/vehicle/torque_allocator.py` — 新增

实现 `TorqueAllocator`：

- TV-on：把速度 PI 给出的总 `Fx` 和横向控制器给出的 `Mz` 映射为四轮纵向力/扭矩。
- 使用确定性的 active-set、有界最小范数分配。
- 同时考虑电机接地点力上限和摩擦余量。
- TV-off：强制 `Mz=0`，同一车轴左右轮等扭矩。
- 记录 requested/achieved `Fx/Mz`、四轮扭矩和是否饱和。

#### `src/ev_tv/controllers/speed.py` — 新增

实现所有三种横向控制方法共用的 `LongitudinalSpeedPI`，包含道路负载前馈和 anti-windup。
这样论文比较的差异集中在转向和横摆控制，而不是各自的纵向控制器。

#### 包导出文件 — 修改

- `src/ev_tv/vehicle/__init__.py`
- `src/ev_tv/reference/__init__.py`

把上述新类型加入包级导出，便于测试和实验脚本使用。

### 8.4 Pure MPC 的实现和关键修正

#### `src/ev_tv/vehicle/dynamic_bicycle.py` — 新增

实现 MPC 的低阶预测模型：

- 与 plant 共用 7 状态定义。
- 控制为 `[steering_rate, direct_yaw_moment]`。
- 线性前后轴侧向轮胎力。
- 目标速度处的道路负载前馈。
- 同时提供 NumPy 和 CasADi 后端，以及 sideslip 表达式。

预测模型故意比双轨 plant 简单；这个层级差异是正常的 model mismatch，而不是不同方法使用不同
评估 plant。

#### `src/ev_tv/controllers/dlc_mpc.py` — 新增

实现 `export_dlc_ocp` 和 `DLCMPCController`：

- acados 离散 NMPC，默认 `N=30`、`T=1.5 s`、控制周期 `0.05 s`。
- 代价覆盖 `Y`、航向、`vx`、侧偏角、横摆率、转角、转向速率和横摆力矩。
- 转角硬约束、侧偏角和 `vx*r` 软稳定性约束。
- SQP-RTI、Gauss--Newton、HPIPM、cold start reference guess 和 horizon warm shift。
- TV-off 将第二控制维度约束到零，统一仍返回二元素物理控制。
- 通过 `BaseController.act(...) -> ControlResult` 输出状态、cost、solver status 和 solve time。

本对话中发现一个重要的数值尺度问题：最初直接以 N m 为 OCP 第二控制量时，acados 的正则化会
让 `Mz` 几乎不动作。修正为：

- OCP 内部使用 `[-1,1]` 的归一化 yaw-moment fraction。
- 动力学内部乘 `yaw_moment_max`。
- 控制器边界再转回物理 N m。

修正后，70 km/h TV-on 会实际请求约 `3.9 kN m RMS` 横摆力矩，而不是近零输出。

随后还加入 `_ensure_acados_runtime()`：显式全局加载本地 qpOASES、BLASFEO 和 HPIPM 共享库，
使 DLC MPC 测试/脚本不再完全依赖启动 Python 前设置 `LD_LIBRARY_PATH`。

#### `experiments/exp10_ev_dlc_mpc.py` — 新增

功能：在同一速度下依次运行 TV-off 和 TV-on MPC，输出：

- 两个轨迹 `NPZ`。
- 一份 episode summary CSV。
- 一张中心线/走廊/轨迹和横摆力矩图。

它目前是 baseline runner，不是计划中尚未实现的 MPC 小网格调参器。

### 8.5 公共环境、reward 和 KPI

#### `src/ev_tv/envs/dlc_env.py` — 修改

实现/补充 `DLCEnv`：

- 内部组合 reference、双轨 plant、纵向 PI 和 torque allocator。
- TV-on action 为 `[steering_rate, Mz]`；TV-off 学习 action 只有转向速率。
- 将 12 维物理观测按固定 scale 归一化。
- reward 是归一化 MPC-like stage cost，另有完成奖励和出界/失稳惩罚。
- success、off-road、unstable、低速和时间上限使用统一终止规则。
- `info` 保存状态、控制、分配结果、plant 诊断、误差和 clearance。

实现 `ResidualDLCEnv`：

- 先调用冻结 MPC。
- SAC action 只作为物理执行器范围 20% 的 residual。
- 相加后再次裁剪到执行器限制。
- TV-off 不允许任何 `Mz` residual。
- 日志保留 baseline、residual、combined action 和 MPC 时间/状态。

此文件在对话中修复过两个实际 bug：

1. LEAP-C reset 会传 `{"mode":"train"}`，旧判断 `not options` 因此意外关闭初始状态随机化；
   改为只有用户显式给定初始状态字段时才停止随机化。
2. 环境自己写 `info["episode"]` 与 Gymnasium `RecordEpisodeStatistics` 冲突并触发 assertion；
   改为 episode 统计交给标准 wrapper，DLC 特有指标保留在 `info["task"]`。

#### `src/ev_tv/metrics/dlc.py` — 新增

实现：

- `DLCEpisodeSummary`
- `DLCRollout`
- `summarize_dlc_episode(...)`
- `rollout_controller(...)`

记录完成率/时间、横向和航向误差、最大侧偏角、横摆违约、footprint 出界、轮胎利用率、
requested/achieved `Mz`、车辆总横摆力矩、allocator 饱和、控制时延和 solver failure。

#### 包导出文件 — 修改

- `src/ev_tv/envs/__init__.py`
- `src/ev_tv/metrics/__init__.py`

### 8.6 Pure SAC 和 Residual SAC+MPC

#### `src/ev_tv/controllers/sac.py` — 新增

实现 `DLCSACController`，用于把 LEAP-C 的 SAC actor checkpoint 接到公共控制器接口：

- 重建固定的 3x256 ReLU `SacActor`。
- 加载 `best_pi.ckpt` 或 `last_pi.ckpt`。
- Pure SAC 直接产生物理动作。
- Residual SAC 先求 MPC，再添加 actor residual。
- TV-off 返回 `[steering_rate, 0]`。
- 记录神经网络推理时间、MPC 时间和端到端时间。
- reset 时清空 previous action，并重置 baseline MPC。

#### `experiments/exp11_ev_dlc_sac.py` — 新增

实现训练入口：

- `--method pure_sac|residual_sac`
- `--tv on|off`
- 默认 Pure SAC 300k、Residual SAC 200k。
- 固定 3x256 ReLU、batch 256、learning rate `3e-4`。
- 三阶段课程：lane keeping、50 km/h DLC、主速度 DLC。
- 每阶段使用独立 train/validation env；residual 使用冻结 MPC。
- 阶段间传递 best actor/critic/target/temperature 状态。
- 每个 run 写 `manifest.json`、LEAP-C CSV/TensorBoard log、best/last checkpoints。
- manifest 记录方法、TV、seed、总步数、速度、课程、git commit、wall time 和 steps/s。

checkpoint transfer 中专门处理了 `torch.nn.Parameter`，避免直接替换 `log_alpha` 后 optimizer 仍
引用旧 Parameter。

这里尚未完整验证：跨三个正式课程阶段的 transfer，以及严格“安全优先”而不是 reward 近似排序
的 best-checkpoint 规则。两点已列入 Step 7，正式训练前必须处理。

### 8.7 正式评估和统计入口

#### `experiments/exp12_ev_dlc_evaluate.py` — 新增

实现预注册矩阵 runner：

- plant 条件：nominal、`mu=0.7`、前后侧偏刚度 80%。
- 学习 checkpoint 路径固定为 `method/tv/seed/best_pi.ckpt` 或 `last_pi.ckpt`。
- mismatch 时只改变评估 plant，MPC 模型和 learned policy 保持 nominal。
- training seeds 和 evaluation seeds 分开记录。
- 每个 episode 写结构化 summary，并保存压缩轨迹。
- manifest 保存协议、commit、seeds、条件、行数、checkpoint 路径和 SHA-256。

完整默认运行应产生 420 行；本对话没有运行完整矩阵。

#### `experiments/exp13_ev_dlc_analyze.py` — 新增

不增加 pandas 依赖，使用标准 CSV、NumPy 和 Matplotlib 实现：

- 方法 x TV x plant 聚合及 95% bootstrap 区间。
- 按相同 method/plant/train seed/eval seed 配对的 TV-on 减 TV-off。
- 按相同 method/TV/train seed/eval seed 配对的 mismatch 减 nominal。
- nominal 主对比图、mismatch degradation 图、代表轨迹图和训练曲线图。

输出文件名固定为：

- `main_results.csv`
- `paired_tv_effects.csv`
- `mismatch_degradation.csv`
- `main_comparison.png`
- `mismatch_degradation.png`
- `dlc_trajectories.png`
- `training_curves.png`

### 8.8 新增和修改的测试

本对话新增以下测试文件：

| 文件 | 覆盖内容 |
|---|---|
| `tests/test_dlc_reference.py` | 两段平滑 lane change、曲率、horizon、footprint 和观测 |
| `tests/test_ev_vehicle.py` | 静态载荷、参数覆盖、brush tyre、allocator 和 double-track 基本物理 |
| `tests/test_dynamic_bicycle.py` | 动态单轨 NumPy/CasADi 一致性和基本动力学 |
| `tests/test_dlc_mpc.py` | OCP 构建、动作边界和 TV-off 零 `Mz` |
| `tests/test_dlc_env.py` | reset/step、TV-off、随机初态复现、training-mode 随机化、residual 裁剪 |
| `tests/test_dlc_sac_controller.py` | SAC 物理动作形状、TV-off、residual 合成后的执行器边界 |

修改 `pyproject.toml`，加入：

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
```

本对话实际观察到的测试过程：

1. 第一轮新增模块的针对性集合曾得到 `19 passed`。
2. 修改 observation/reset/SAC adapter 后，相关集合得到 `10 passed`。
3. 单独运行 MPC 测试时第一次因 `libqpOASES_e.so` 找不到而出现 2 errors。
4. 加入 acados runtime preload 后，同一 MPC 测试得到 `2 passed`。
5. 暂停前没有再运行包含所有最终修改的完整 `pytest tests -q`。

因此不能把当前状态描述成“全量测试已通过”。

### 8.9 实际运行的实验与输出

#### A. 持久的项目内预备输出

运行 `experiments/exp09_ev_plant_smoke.py` 后新增：

```text
output/ev_tv_dlc/plant_smoke/plant_smoke.npz
output/ev_tv_dlc/plant_smoke/plant_smoke.png
```

运行 `experiments/exp10_ev_dlc_mpc.py` 后新增：

```text
output/ev_tv_dlc/mpc_baseline/mpc_50kmh.png
output/ev_tv_dlc/mpc_baseline/mpc_60kmh.png
output/ev_tv_dlc/mpc_baseline/mpc_70kmh.png
output/ev_tv_dlc/mpc_baseline/summary_50kmh.csv
output/ev_tv_dlc/mpc_baseline/summary_60kmh.csv
output/ev_tv_dlc/mpc_baseline/summary_70kmh.csv
output/ev_tv_dlc/mpc_baseline/tv_off_50kmh.npz
output/ev_tv_dlc/mpc_baseline/tv_off_60kmh.npz
output/ev_tv_dlc/mpc_baseline/tv_off_70kmh.npz
output/ev_tv_dlc/mpc_baseline/tv_on_50kmh.npz
output/ev_tv_dlc/mpc_baseline/tv_on_60kmh.npz
output/ev_tv_dlc/mpc_baseline/tv_on_70kmh.npz
```

注意：50/60 km/h 文件是在 yaw-moment normalization 修正前生成；70 km/h 是修正后的当前结果。

#### B. `/tmp` 下的 SAC 接口 smoke

Pure SAC 首次 smoke 因 `info["episode"]` 冲突失败；修复后运行了：

- method `pure_sac`
- TV-on
- seed 99
- 8 steps
- validation 在 step 0/4/8 完成
- 产生 best/last actor、critic、target、temperature 和 trainer-state checkpoint

Residual SAC 第一次直接运行因动态库搜索失败；使用 `source activate.sh` 后 TV-off 2-step smoke
成功，加入 runtime preload 后 TV-on 2-step smoke 可直接运行。两个 residual smoke 的未训练 residual
均被 MPC baseline 限制在 20%，所以完成 70 km/h episode；这只证明接口安全，不证明 RL 学会了控制。

目录：

```text
/tmp/ev_tv_sac_smoke/pure_sac/tv_on/seed_99/
/tmp/ev_tv_sac_smoke/residual_sac/tv_off/seed_98/
/tmp/ev_tv_sac_smoke/residual_sac/tv_on/seed_97/
```

这些都是临时文件，可被系统清理。

#### C. `/tmp` 下的评估/分析 smoke

运行了 Pure MPC-only、evaluation seed 0 的六格矩阵：

```text
2 TV modes x 3 plant conditions x 1 evaluation seed = 6 episodes
```

输出：

```text
/tmp/ev_tv_formal_smoke/episodes.csv
/tmp/ev_tv_formal_smoke/manifest.json
/tmp/ev_tv_formal_smoke/trajectories/*.npz
/tmp/ev_tv_formal_smoke/analysis/main_results.csv
/tmp/ev_tv_formal_smoke/analysis/paired_tv_effects.csv
/tmp/ev_tv_formal_smoke/analysis/mismatch_degradation.csv
/tmp/ev_tv_formal_smoke/analysis/main_comparison.png
/tmp/ev_tv_formal_smoke/analysis/mismatch_degradation.png
/tmp/ev_tv_formal_smoke/analysis/dlc_trajectories.png
/tmp/ev_tv_formal_smoke/analysis/training_curves.png
```

该 smoke 的观察值：nominal 下 TV-off/on 都成功；`mu=0.7` 和刚度 80% 下 TV-off 失败，TV-on
成功。因为只有一个 seed，它只能证明评估和统计链能工作，不能作为正式论文结论。

### 8.10 论文仓库中本对话确实修改的文件

论文仓库在本对话前已经是 dirty 状态。虽然当前 `git status` 还列出 Main、六个章节、Appendix、
Acknowledgements、experiment log、图片等大量变化，本对话只确认修改了以下两个文件：

| 文件 | 本对话的修改 |
|---|---|
| `/home/shuyan/thesis-paper/include/frontmatter/Titlepage.tex` | 将封面、title page 和 imprint 的诊断型标题换成 EV-DLC 比较标题；封面图引用改为 `figure/ev_dlc/mpc_70kmh.png` |
| `/home/shuyan/thesis-paper/include/frontmatter/Abstract.tex` | 用 EV-DLC 研究对象、三种方法、TV/mismatch 矩阵和停止条件替换旧诊断型摘要/关键词 |

没有在本对话中完成六个主章节的重写，也没有重新构建 PDF。暂停发生时目标封面图片还未复制到
论文仓库，所以当前 Titlepage 引用的 `figure/ev_dlc/mpc_70kmh.png` 不存在。

### 8.11 当前 `git status` 中不能归因于本对话的内容

以下类型在对话开始时已经存在或没有被本对话编辑，不能因为它们现在出现在 status 中就记作
本对话产出：

- 代码仓库中已删除的 `configs/*`、旧 `pure_mpc.py`、`planar_dt.py`、`simulator.py`、旧测试等。
- `data_from_group/DefaultVehicle.m` 的已有修改。
- `external/acados`、`external/leap-c` 的已有 dirty/submodule 状态。
- `MPCC_V2_WORK_LOG.md`、`PLAN_2026-08-23_reframe.md`、exp07/exp08、Frenet/MPCC/SAC-FOP 文件、
  LMS track 资产以及 `leapc-bundle.tar.gz`。
- `controllers/base.py`、旧 Frenet/circle 模块、`metrics/kpi.py`、`utils/*` 等没有在本对话工具中
  修改的既有工作树内容。
- 论文仓库中除 Titlepage 和 Abstract 之外的章节、PDF、notes 和图片改动。

本对话没有擅自清理这些内容，因为无法安全判断哪些是用户要保留的工作。

### 8.12 暂停时准确的完成度

| 阶段 | 准确状态 | 不能夸大的部分 |
|---|---|---|
| M0 协议/分支 | 已完成但未 commit | 新分支不是干净快照 |
| M1 plant/reference/allocator | 核心实现和针对性 smoke 完成 | 全量回归测试待跑，物理闸门记录待正式化 |
| M2 MPC | 70 km/h 单 seed 预备闭环完成 | 小网格、权重冻结、正式多 seed baseline 未完成 |
| M3 env/KPI | 核心接口和六格 smoke 完成 | 420 行正式矩阵未运行 |
| M4 SAC/Residual | 接口和极短 smoke 完成 | 20k smoke、真实网络更新、课程、正式训练未验证 |
| M5 统计 | 脚本和单 seed MPC smoke 完成 | 不能得出方法比较结论 |
| 论文 | 标题和摘要部分切题 | 正文章节仍旧，封面资源缺失，PDF 未构建 |

### 8.13 本对话没有做的事情

- 没有运行任何 20k、200k 或 300k 学习任务。
- 没有正式训练 seed 0/1/2。
- 没有运行 420-episode 正式矩阵。
- 没有做 MPC 预定义权重网格。
- 没有冻结正式 checkpoint、数据或图表。
- 没有声称 Residual SAC 优于 MPC。
- 没有完成论文正文或答辩材料。
- 没有 commit、push、创建 PR 或删除用户数据。
- 用户要求暂停后，没有继续执行代码、测试、训练或论文改写；只增加和完善了记录文档。

### 2026-09-08 — 用户确认输出命名与撤回论文 frontmatter

- 核对发现：顶层 `output/` 当前没有名为 exp01--exp05 的目录，但本对话没有执行任何删除命令。
- 旧 exp01--exp05 输出仍可在 `data/`、`logs/` 和 `external/leap-c/output/exp01_*` 至
  `external/leap-c/output/exp05_*` 找到。
- 将 exp09--exp13 的默认输出目录改为 `output/exp09_*` 至 `output/exp13_*`。
- 没有移动或删除已有的 `output/ev_tv_dlc/`，其中现有结果仍保留原位。
- 只反向撤销本对话对论文 `Titlepage.tex` 和 `Abstract.tex` 的改动；没有使用 `git restore`，
  因而没有覆盖这两个文件中用户在对话前已有的其他改动。
- 2026-09-08 再次检查时，`/tmp/ev_tv_sac_smoke/` 和 `/tmp/ev_tv_formal_smoke/` 已被系统清理，
  包括原来的临时 `episodes.csv`。`/tmp` 不是持久实验存储；这些文件是接口 smoke，不是正式数据。
- exp11--exp13 尚未在新的持久默认目录下正式运行，因此当前没有可保留的 exp11--exp13 结果。
