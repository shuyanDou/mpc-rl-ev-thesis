# MPCC v2 固定权重闭环开发工作日志

> 更新时间：2026-08-30（Europe/Berlin）  
> 工作区：`/home/shuyan/thesis`  
> leap-c 仓库：`/home/shuyan/thesis/external/leap-c`  
> 用途：供后续新对话、其他 AI 或人工接手时快速恢复本次工作的完整上下文。

## 1. 本次任务目标

用户要求严格按以下顺序完成：

1. 先做 Frenet 最小可工作版本。
2. 统一虚拟进度定义为 `theta` 状态、`v_theta` 直接作为控制。
3. 先验证原始进度代价；失败后尝试 `-mu * theta_N` 或积分进度代价，并删除终端 `v_theta-v_target` 追踪。
4. 为首次求解构造满足动力学、持续前进的初始轨迹。
5. 先用完整 SQP 跑通一圈，所有 solver status 必须正常。
6. 再实现真正的 horizon-shift warm-start，并切换到 SQP-RTI。
7. 修正 Cartesian 负进度路径扩展后验证 Cartesian。
8. 增加完整闭环测试：600 步内 `terminated=True`、`s > pathlength`、无 solver failure。
9. 最后才向 SAC-FOP 暴露权重。

额外约束：若需要修改原始 `mpcc_planner.py`、`mpcc_acados_ocp.py` 等基础文件，应创建带区分命名的新文件，不直接修改原文件。

## 2. 初始问题与诊断结论

最初检查的旧输出目录：

- `/home/shuyan/thesis/external/leap-c/output/race_car_mpcc_closed_loop_frenet`
- `/home/shuyan/thesis/external/leap-c/output/race_car_mpcc_closed_loop_cartesian`

初始观察：

- 旧 Frenet MPCC 在起步后停滞，进度约停在 `s=-0.346`。
- 旧 Cartesian MPCC 约停在 `s=-1.782`。
- solver status 可以为 0，但闭环仍不前进，说明“求解器返回成功”不等于“闭环控制逻辑正确”。
- 将旧实现切换为完整 SQP 也不能解决停滞。

核心原因：

1. 旧虚拟进度使用了 `theta` 和 `v_theta` 两个状态，再用 `dv_theta` 作为控制；但环境只执行物理控制的前两维，虚拟进度状态没有从真实系统获得一致闭环更新。
2. 上一轮 OCP 解直接作为下一轮上下文，但没有真正将 horizon 向前移动一格。
3. 首次求解从几乎全零 iterate 开始，对 MPCC 冷启动很差。
4. 原始 `v_theta-v_target` 形式的进度残差把目标设在控制边界之外，且会引入并非真正 MPCC 进度奖励的二次追踪行为。
5. Cartesian 的负进度样条扩展中，负向 `s` 切片与 x/y/psi/kappa 切片存在一个样本的错位。
6. Cartesian external cost 对样条参数 `theta` 使用精确二阶导时，急弯处 Hessian 可能不定，导致 RTI QP `ACADOS_MINSTEP`。

## 3. 最终 MPCC v2 数学定义

### 3.1 Frenet 状态和控制

状态：

```text
x = [s, n, alpha, v, D, delta, theta]
```

控制：

```text
u = [derD, derDelta, v_theta]
```

虚拟进度动力学：

```text
theta_dot = v_theta
```

因此不再存在需要从环境闭环更新的 `v_theta` 状态，也不再使用 `dv_theta` 控制。

Frenet contour/lag error：

```text
e_c = n
e_l = s - theta
```

### 3.2 最终采用的进度代价

验证过三种形式：

1. 原始 running velocity residual：失败。
2. 终端 `-mu * theta_N`：数值条件差，失败。
3. 积分进度代价：成功并作为最终版本。

最终 stage cost：

```text
l_k = q_c * e_c^2
    + q_l * e_l^2
    + 0.5 * r_D * derD^2
    + 0.5 * r_delta * derDelta^2
    - mu * v_theta
```

因为 `theta_dot=v_theta` 且 `theta_0` 固定：

```text
-mu * integral(v_theta dt)
```

与最大化终端 `theta_N` 只差一个常数，但梯度分布在整个 horizon 上，数值条件明显更好。

终端只保留 contour/lag：

```text
l_N = q_e_c * e_c_N^2 + q_e_l * e_l_N^2
```

没有重新引入终端 `v_theta-v_target`。

### 3.3 固定权重与数值缩放

原始相对权重整体乘以公共因子 `COST_SCALE=1e-3`。公共缩放不改变优化问题的 argmin，但改善 KKT 数值尺度。

```text
q_c       = 10
q_l       = 1
mu        = 0.1
r_D       = 1e-6
r_delta   = 5e-6
q_e_c     = 20
q_e_l     = 2
```

软约束罚也使用相同公共缩放。

最终 SQP 停止容差：

```text
stationarity    2e-2
equality        1e-3
inequality      1e-3
complementarity 1e-3
```

这里仅驻点容差相对宽一些；所有约束可行性判据仍保持 `1e-3`。

完整 SQP 使用：

```text
globalization = FUNNEL_L1PEN_LINESEARCH
max_iter = 200
```

## 4. 按任务顺序的操作记录

### 步骤 1：隔离 Frenet v2 最小版本

创建独立文件和运行入口，不修改原始 MPCC 基础实现：

- `leap_c/examples/race_car/mpcc_planner_v2.py`
- `scripts/race_car/run_mpcc_v2_closed_loop.py`

最初先以完整 SQP 和 Frenet frame 为开发入口。

### 步骤 2：统一为 theta 状态、v_theta 直接控制

创建：

- `leap_c/examples/race_car/mpcc_model_v2.py`
- `leap_c/examples/race_car/mpcc_acados_ocp_v2.py`

维度从旧版 `nx=8, nu=3` 改为：

```text
nx=7
nu=3
```

物理环境仍只执行 `u[:2]`，但第三维 `v_theta` 只负责 OCP 内部虚拟进度，不需要真实系统执行。

由于 `AcadosDiffMpcTorch` 会创建灵敏度 solver，固定权重版本暂时放置了一个不参与表达式的 dummy `p_global`；它不是学习权重。

### 步骤 3：进度代价实验

#### 原始 `v_theta-v_target` running residual

结果：

```text
steps = 75
terminated = False
s_end = -0.6593
nonzero_statuses = 39
```

小车出界，失败。

#### 终端 `-mu * theta_N`

输出：

```text
output/race_car_mpcc_v2_frenet_terminal_theta.npz
```

结果：

```text
steps = 94
s_end = -2.1590
max_abs_n = 0.1779
nonzero_statuses = 80
status values = [0, 4]
```

求解中大量出现 HPIPM `ACADOS_MINSTEP`，失败。

#### 积分 `-mu * v_theta`

切换到积分形式后继续开发，最终成为稳定版本。

### 步骤 4：动力学可行初始化轨迹

创建：

- `leap_c/examples/race_car/mpcc_initializer_v2.py`

初始化器行为：

1. 从真实 `x0` 开始。
2. 用与 OCP 完全相同的离散 RK4 dynamics 逐 stage rollout。
3. throttle 使用速度反馈和阻力前馈。
4. steering 使用局部曲率、横向误差和航向误差反馈。
5. 使用未来最多约 1 m 的曲率预览降低急弯初始目标速度。
6. `v_theta` 与当前物理 Frenet 前进速度匹配。
7. 根据每个 stage 的 `h(x,u)` 显式填充 `sl/su`，让带软约束的完整 primal iterate 可行。

第一次初始化轨迹检查：

```text
s:       -2.0 -> -1.3147
theta_N: -1.3251
v_N:      1.0394 m/s
max |n|:  0.0349 m
```

所有输入均在边界内。

过程中发现一个 acados 模板生成问题：在 solver 生成之前调用 `ocp.create_default_initial_iterate()` 会提前触发 `make_consistent()`，之后 solver 再处理一次会导致模板渲染失败。修复方式是延迟到第一次真正调用 initializer 时再创建默认 iterate。

初期首次求解仍出现 status 2。进一步发现：

- 使用精确 NLP Hessian 时，非线性动力学二阶项使 QP Hessian 不定。
- 改为 Gauss-Newton 后约束残差很小，但未缩放代价使驻点残差无法达到绝对容差。
- 所有代价统一乘 `1e-3` 后，首次求解 status 变为 0。

中间输出：

- `output/race_car_mpcc_v2_initializer_first_solve.npz`
  - status 2，属于修复前结果。
- `output/race_car_mpcc_v2_initializer_first_solve_integral.npz`
  - status 0，属于积分代价和统一缩放后的结果。

### 步骤 5：完整 SQP 整圈

第一次完整 SQP 已能完成一圈：

```text
steps = 370
terminated = True
s_end = 8.7331
```

但在第 232 步仍有 1 次 status 2，因此没有当作通过。

该失败点残差：

```text
stationarity    0.001905
equality        0.000522
inequality      0.014120
complementarity 0.000025
```

尝试简单放宽统一容差后，闭环轨迹发生变化并产生更多失败，因此撤销。

进一步诊断发现重试 initializer 虽满足 shooting dynamics，却没有给软约束设置 slack，在急弯处初始 lateral acceleration violation 可达 `8.7–18.8 m/s^2`。填充 slack 并加入曲率预览后，大部分问题状态恢复。

剩余急弯状态在 500 次 SQP 下仍循环不收敛；将全局化从 merit backtracking 改为 funnel L1 penalty 后，同一状态在 19 次迭代收敛：

```text
status = 0
residuals = [7.6e-4, 1.4e-6, 0, 3.3e-5]
```

最终完整 SQP：

```text
steps = 400
terminated = True
truncated = False
s_end = 8.7192904876
max_abs_n = 0.0623217440
nonzero_statuses = 0
```

输出：

```text
output/race_car_mpcc_v2_frenet_sqp_full_lap.npz
```

### 步骤 6：真正 horizon shift 与 SQP-RTI

创建：

- `leap_c/examples/race_car/mpcc_warmstart_v2.py`

shift 内容：

- `x[k] <- x[k+1]`
- `u[k] <- u[k+1]`
- `sl/su` 按 stage 移动，新末端 slack 由路径约束重新计算。
- `pi` 按 dynamics stage 移动。
- `lam` 根据 stage 0 / interior 的不同维度正确重排。
- 新终端状态不是简单复制，而是用最后一个控制和离散动力学向前 rollout 一步。
- 新 stage 0 状态替换为下一次真实环境观测。

Frenet SQP-RTI 最终结果：

```text
steps = 370
terminated = True
truncated = False
s_end = 8.7400715483
max_abs_n = 0.0683899407
nonzero_statuses = 0
```

输出：

```text
output/race_car_mpcc_v2_frenet_sqp_rti_shift_full_lap.npz
```

### 步骤 7：Cartesian 修复与验证

创建：

- `leap_c/examples/race_car/mpcc_cartesian_model_v2.py`
- `leap_c/examples/race_car/mpcc_cartesian_acados_ocp_v2.py`
- `leap_c/examples/race_car/mpcc_cartesian_initializer_v2.py`
- `leap_c/examples/race_car/mpcc_cartesian_planner_v2.py`

#### 负进度样条修复

原实现负进度 `s` 和 geometry value 切片错一个样本。新实现对每个原始样本 `j` 严格使用：

```text
previous lap: s[j] - pathlength  <-> x[j], y[j], psi[j]-2pi, kappa[j]
current lap:  s[j]               <-> x[j], y[j], psi[j],     kappa[j]
next lap:     s[j] + pathlength  <-> x[j], y[j], psi[j]+2pi, kappa[j]
```

相邻圈排除重复的起终点样本，保证 spline grid 严格递增。

几何检查：

```text
pathlength = 8.7104967
theta=-2 的 reference x/y 与其模一圈位置误差 = 0
初始 contour seed error = 0
航向分支相差一圈 = 2pi
```

#### Cartesian 完整 SQP

```text
steps = 407
terminated = True
s_end = 8.7107679008
max_abs_n = 0.0630351735
nonzero_statuses = 0
```

输出：

```text
output/race_car_mpcc_v2_cartesian_sqp_full_lap.npz
```

#### Cartesian RTI Hessian 问题

初始 Cartesian RTI 在 46 步出界；加入首次固定 `x0` 多次 RTI bootstrap 后推迟到 127 步，但仍失败。

最终根因：Cartesian external cost 的 `e_c/e_l` 通过样条依赖 `theta`。acados 对 EXTERNAL cost 即使配置 `GAUSS_NEWTON`，若没有 custom Hessian，仍会使用 cost 的精确 Hessian；其样条二阶项可能使急弯处 QP Hessian 不定。

修复：显式提供 residual Jacobian 的 Gauss-Newton Hessian：

```text
H_custom = J.T @ J
```

线性进度项 `-mu*v_theta` 的 Hessian 为 0。

最终 Cartesian SQP-RTI：

```text
steps = 377
terminated = True
truncated = False
s_end = 8.7257915119
max_abs_n = 0.1681338371
nonzero_statuses = 0
```

输出：

```text
output/race_car_mpcc_v2_cartesian_sqp_rti_shift_full_lap.npz
```

注意：Cartesian RTI 的 `max_abs_n=0.1681 m`，非常接近环境出界阈值 `n_max + margin = 0.17 m`。它在 nominal 环境中通过，但鲁棒性明显弱于 Cartesian 完整 SQP 和 Frenet RTI。在模型失配、初始状态随机化或 SAC 探索下，应优先重新调权重/限速，或先使用完整 SQP。

### 步骤 8：完整闭环测试

创建：

- `tests/leap_c/examples/test_mpcc_v2_race_car.py`

测试包括：

1. Cartesian previous-lap spline sample alignment。
2. Frenet SQP-RTI 在 600 步内完成一圈。
3. `terminated is True`。
4. `truncated is False`。
5. `s > pathlength`。
6. 每一步 solver status 都为 0。
7. SAC-FOP 参数空间和权重梯度为有限值。

最终测试命令与结果：

```bash
LD_LIBRARY_PATH=/home/shuyan/thesis/external/acados/lib \
PYTHONPATH=. \
MPLCONFIGDIR=/tmp/mplconfig \
/home/shuyan/thesis/.venv/bin/python -m pytest -q \
tests/leap_c/examples/test_mpcc_v2_race_car.py
```

```text
3 passed in 35.52s
```

测试中仍有较多来自当前 acados API 的 deprecation warning，以及固定权重 planner 的空参数列表提示；没有测试失败。

### 步骤 9：最后接入 SAC-FOP

创建：

- `leap_c/examples/race_car/mpcc_weights_v2.py`
- `leap_c/examples/race_car/mpcc_learnable_acados_ocp_v2.py`
- `leap_c/examples/race_car/mpcc_learnable_planner_v2.py`

并修改 registry/CLI：

- `leap_c/examples/__init__.py`
- `scripts/race_car/run_sac_fop.py`

新 controller 名称：

```text
race_car_mpcc_v2
```

旧 MPCC 所谓 9 维权重包括：

- `q_c`
- `q_l`
- `mu`
- 三个输入权重，其中第三个对应 `dv_theta`
- `q_e_c`
- `q_e_l`
- 终端 `mu_e`，对应终端 `v_theta-v_target`

v2 已按步骤 2/3 删除 `dv_theta` 控制和终端 `v_theta-v_target`，因此不能为了凑 9 维把这两个已确认有问题的权重重新引入。

最终向 SAC-FOP 暴露 7 个有效维度：

```text
q_c_sqrt
q_l_sqrt
mu
r_diag_sqrt[0]  # derD
r_diag_sqrt[1]  # derDelta
q_e_c_sqrt
q_e_l_sqrt
```

默认 flattened 参数：

```text
[3.1622776602,
 1.0,
 0.1,
 0.001,
 0.0022360680,
 4.4721359550,
 1.4142135624]
```

默认参数范围暂设为各自默认值的 `±20%`。

SAC-FOP 接口验证：

```text
param shape = (1, 7)
param_space shape = (7,)
solver status = 0
default parameter in space = True
du0/dweights 全部有限
```

一次实测 action gradient：

```text
[-0.4049494,
 -0.00029315,
 -51.375599,
  0.01727515,
 -298.589597,
 -0.00075866,
  0.00291687]
```

默认 learnable weights 闭环再次验证：

```text
steps = 370
terminated = True
truncated = False
s_end = 8.7400707821
nonzero_statuses = 0
```

这与固定权重 Frenet RTI 结果一致。

本次没有正式启动长时间 SAC-FOP 训练，只完成了 controller 注册、参数空间、求解和一阶梯度验证。

## 5. 最终输出文件位置

所有本次 `.npz` 输出位于：

```text
/home/shuyan/thesis/external/leap-c/output/
```

### 最终有效整圈结果

| 配置 | 输出文件 | steps | s_end | max_abs_n | nonzero status |
|---|---|---:|---:|---:|---:|
| Frenet 完整 SQP | `race_car_mpcc_v2_frenet_sqp_full_lap.npz` | 400 | 8.719290 | 0.062322 | 0 |
| Frenet SQP-RTI + shift | `race_car_mpcc_v2_frenet_sqp_rti_shift_full_lap.npz` | 370 | 8.740072 | 0.068390 | 0 |
| Cartesian 完整 SQP | `race_car_mpcc_v2_cartesian_sqp_full_lap.npz` | 407 | 8.710768 | 0.063035 | 0 |
| Cartesian SQP-RTI + shift | `race_car_mpcc_v2_cartesian_sqp_rti_shift_full_lap.npz` | 377 | 8.725792 | 0.168134 | 0 |

当前默认 runner 是 Frenet + SQP-RTI + horizon shift，因此最主要的输出是：

```text
/home/shuyan/thesis/external/leap-c/output/
race_car_mpcc_v2_frenet_sqp_rti_shift_full_lap.npz
```

### 中间失败/单步实验结果

```text
race_car_mpcc_v2_frenet_terminal_theta.npz
race_car_mpcc_v2_initializer_first_solve.npz
race_car_mpcc_v2_initializer_first_solve_integral.npz
```

这些文件用于保留诊断过程，不应误认为最终基线。

`.npz` 中主要字段：

```text
states    # 环境 Frenet 状态，长度 steps+1
actions   # 实际发送给环境的 [derD, derDelta]
statuses  # 每次最终 acados solve status
```

## 6. 关键源文件清单

### Frenet fixed-weight v2

```text
leap_c/examples/race_car/mpcc_model_v2.py
leap_c/examples/race_car/mpcc_acados_ocp_v2.py
leap_c/examples/race_car/mpcc_initializer_v2.py
leap_c/examples/race_car/mpcc_warmstart_v2.py
leap_c/examples/race_car/mpcc_planner_v2.py
```

### Cartesian v2

```text
leap_c/examples/race_car/mpcc_cartesian_model_v2.py
leap_c/examples/race_car/mpcc_cartesian_acados_ocp_v2.py
leap_c/examples/race_car/mpcc_cartesian_initializer_v2.py
leap_c/examples/race_car/mpcc_cartesian_planner_v2.py
```

### Learnable / SAC-FOP v2

```text
leap_c/examples/race_car/mpcc_weights_v2.py
leap_c/examples/race_car/mpcc_learnable_acados_ocp_v2.py
leap_c/examples/race_car/mpcc_learnable_planner_v2.py
```

### 运行与测试

```text
scripts/race_car/run_mpcc_v2_closed_loop.py
tests/leap_c/examples/test_mpcc_v2_race_car.py
```

### Registry / SAC CLI

```text
leap_c/examples/__init__.py
scripts/race_car/run_sac_fop.py
```

原始以下三个文件本次没有修改：

```text
leap_c/examples/race_car/mpcc_model.py
leap_c/examples/race_car/mpcc_acados_ocp.py
leap_c/examples/race_car/mpcc_planner.py
```

工作树在本次开始前已经包含大量用户改动和新增文件；不要通过 reset/checkout 清理整个工作树。

## 7. 常用运行命令

先进入仓库：

```bash
cd /home/shuyan/thesis/external/leap-c
```

建议环境变量：

```bash
export LD_LIBRARY_PATH=/home/shuyan/thesis/external/acados/lib
export PYTHONPATH=.
export MPLCONFIGDIR=/tmp/mplconfig
```

### 默认 Frenet SQP-RTI

```bash
/home/shuyan/thesis/.venv/bin/python \
scripts/race_car/run_mpcc_v2_closed_loop.py \
--frame frenet \
--nlp-solver SQP_RTI \
--max-steps 600 \
--output output/race_car_mpcc_v2_frenet_sqp_rti_shift_full_lap.npz
```

### Frenet 完整 SQP

```bash
/home/shuyan/thesis/.venv/bin/python \
scripts/race_car/run_mpcc_v2_closed_loop.py \
--frame frenet \
--nlp-solver SQP \
--no-shift-warm-start \
--max-steps 600 \
--output output/race_car_mpcc_v2_frenet_sqp_full_lap.npz
```

### Cartesian SQP-RTI

```bash
/home/shuyan/thesis/.venv/bin/python \
scripts/race_car/run_mpcc_v2_closed_loop.py \
--frame cartesian \
--nlp-solver SQP_RTI \
--max-steps 600 \
--output output/race_car_mpcc_v2_cartesian_sqp_rti_shift_full_lap.npz
```

### 测试

```bash
/home/shuyan/thesis/.venv/bin/python -m pytest -q \
tests/leap_c/examples/test_mpcc_v2_race_car.py
```

### SAC-FOP

```bash
/home/shuyan/thesis/.venv/bin/python \
scripts/race_car/run_sac_fop.py \
--controller race_car_mpcc_v2 \
--variant fop \
--output-path output/race_car_mpcc_v2_sac_fop
```

CLI 已验证能够显示：

```text
--controller {race_car,race_car_stagewise,race_car_mpcc_v2}
```

## 8. 后续工作建议与风险

1. **优先使用 Frenet SQP-RTI 作为 SAC-FOP 初始基线。** 它的 nominal 最大横向偏差约 `0.068 m`，明显比 Cartesian RTI 的 `0.168 m` 更有安全余量。
2. **不要把旧的 `dv_theta` 和终端 `v_theta-v_target` 权重重新加入。** 这会违背已经验证的 v2 进度定义，并重新引入之前的失败机制。
3. **SAC 初期探索范围应保守。** 当前为默认权重 ±20%；其中 action 对 `r_delta` 和 `mu` 的局部灵敏度较大，应监控 solver failure 和出界率。
4. **模型失配训练前先做 deterministic mismatch sweep。** 至少对 `Cm1/Cr0/Cr2` 和初始横向/航向扰动分别测试固定默认参数闭环。
5. **Cartesian RTI 需要额外鲁棒性工作。** nominal 虽完成一圈，但横向偏差距离环境截断阈值仅约 `0.002 m`。
6. **固定权重输出文件会被同名运行覆盖。** 若要保留比较，应使用带实验编号的新输出名。
7. **acados warnings 尚未清理。** 当前警告主要是 deprecated API 和未设置 `ACADOS_SOURCE_DIR`；不影响本次结果。
8. **ruff 未安装。** 已通过 `py_compile` 和 pytest，但本次无法运行 Ruff 静态检查。

## 9. 最终结论

本次工作已经实现：

- 固定权重 Frenet MPCC v2 可稳定完成一圈。
- 完整 SQP 和真正 horizon-shift SQP-RTI 均为全程 status 0。
- Cartesian 负进度路径扩展和 RTI Hessian 问题已修复，nominal 环境可完成一圈。
- 已有完整闭环回归测试。
- 在固定权重基线通过之后，才建立 SAC-FOP 的 7 维有效权重接口。
- 原始 MPCC 基础文件保持不变，所有新逻辑以 `v2` 命名隔离。

