# 课题组数据文件说明

来源：Nikolce Murgovski，Chalmers University of Technology，2021–2022  
用途：电动车辆动力学仿真框架，面向 MPC/优化场景，基于 MATLAB + CasADi

---

## 文件概览

| 文件 | 类型 | 作用 |
|------|------|------|
| `DefaultVehicle.m` | MATLAB 类 | 车辆物理参数 + 状态定义 + 可视化 |
| `init_drivetrain.m` | MATLAB 脚本 | 初始化传动系统配置与控制输入 |
| `tireForcesBrush.m` | MATLAB 函数 | 刷子（Brush）轮胎力模型 |
| `tireForcesLinear.m` | MATLAB 函数 | 线性轮胎力模型（最简） |
| `tireForcesPacejka.m` | MATLAB 函数 | Pacejka 魔法公式轮胎力模型（最精确） |

---

## 1. DefaultVehicle.m

**MATLAB classdef**，继承 `matlab.mixin.Copyable`（可深拷贝的句柄类）。

### 状态向量（共 23 维，实际用前 `numStates` 维）

| 索引 | 符号 | 单位 | 含义 |
|------|------|------|------|
| x(1) | x_I | m | 惯性系纵向位置 |
| x(2) | y_I | m | 惯性系横向位置 |
| x(3) | ẋ_V | m/s | 车体系纵向速度 |
| x(4) | ẏ_V | m/s | 车体系横向速度 |
| x(5) | ψ | rad | 偏航角 |
| x(6) | ψ̇ | rad/s | 偏航角速率 |
| x(7) | δ | rad | 转向角 |
| x(8)–x(11) | ω_fl/fr/rl/rr | rad/s | 四轮角速度 |
| x(12)–x(15) | M_fl/fr/rl/rr | Nm | 四轮力矩 |
| x(16)–x(19) | α_fl/fr/rl/rr | — | 四轮侧偏角 |
| x(20) | φ | rad | 侧倾角 |
| x(21) | φ̇ | rad/s | 侧倾角速率 |
| x(22) | θ | rad | 纵倾角 |
| x(23) | θ̇ | rad/s | 纵倾角速率 |

### 关键物理参数

| 参数 | 值 | 含义 |
|------|----|------|
| mass | 2287.2 kg | 整车质量 |
| lenCoG2frontAxle | 1.357 m | 质心到前轴距离 |
| lenCoG2rearAxle | 1.380 m | 质心到后轴距离 |
| trackWidth | 1.609 m | 轮距 |
| heightCoG | 0.5 m | 质心高度 |
| Izz | 3499.319 kg·m² | 偏航转动惯量 |
| wheelRadius | 0.340 m | 轮胎半径 |
| dragCoeff | 0.304 | 空气阻力系数 |
| maxSteerAngle | 40° | 最大转向角 |

### 函数指针（可替换）

```matlab
V.tireForces      = @tireForcesLinear;   % 默认线性模型，可换为 Brush/Pacejka
V.verticalForces  = @verticalForcesSS;   % 垂向力（稳态，非此包内）
V.rollResistForce = @tireRollResistBasic; % 滚动阻力（非此包内）
```

### 方法

- `DefaultVehicle()` — 构造函数，初始化状态向量
- `dynamics(V, x, u, ~, opts)` — 动力学方程（定义在外部文件中，未包含在此包内）
- `plot(obj)` — 绘制车辆俯视图（含车身轮廓、车窗、车灯、转向轮旋转）

---

## 2. init_drivetrain.m

**脚本**（非函数），需要在工作区中存在 `V`（DefaultVehicle 对象）和 `simOpts.drvtrainConfig` 字符串才能运行。

运行后会：
1. 为 `V.EM` 结构体数组填充电机参数
2. 用 CasADi 符号变量定义控制输入 `u`、电机转速 `w_EM`、车轮力矩 `M_W`

### 支持的传动配置

| 配置名 | 电机数 | 说明 |
|--------|--------|------|
| `motorOnEachWheel` | 2 或 4（每轮一台）| 每轮独立驱动，67 kW / 125 Nm |
| `openDiffFront` | 1（前轴）| 前开放差速，213 kW / 400 Nm |
| `openDiffFrontOpenDiffRear` | 2（前+后轴）| 双开放差速，各 133 kW / 250 Nm |
| `openDiffFrontETVRear` | 3（前+后+ETV）| 前开放差速 + 后电动扭矩矢量（ETV），ETV 8 kW / 40 Nm |
| `openDiffFrontTVDCRear` | 2（前+后）| 前开放差速 + 后 TVDC 差速 |

### 电机功率模型（`el_power_mdl = 2`，默认）

```matlab
P_el = c1*sqrt(w²+100) + c2*sqrt(M²+10) + c3*w² + c4*M² + c5*(wM)² + wM
```

### 辅助差速函数（内嵌）

- `openDiffAxle(diffGear, M_EM, w)` — 开放差速：力矩平均分配
- `etvDiffAxle(diffGear, etvGear, M_EM, M_ETV, w)` — ETV 差速：扭矩矢量分配
- `tvdcDiffAxle(diffGear, M_EM, r)` — TVDC 差速：按比例 r 分配

---

## 3. 轮胎力模型

三个模型共享相同接口：

```matlab
[Fx, Fy] = tireForces(V, alpha, kappa, mu, Fz)
```

| 参数 | 含义 | 单位 |
|------|------|------|
| `alpha` | 侧偏角（滑移角） | rad |
| `kappa` | 纵向滑移率 | — |
| `mu` | 路面摩擦系数 | — |
| `Fz` | 垂向载荷 | N |

共享刚度参数（前轴/后轴）：

| 参数 | 前轴 | 后轴 | 含义 |
|------|------|------|------|
| Ca | 86845 N/rad | 79003 N/rad | 侧偏刚度 |
| Ck | 114680 N | 94294 N | 纵向刚度 |

### tireForcesLinear.m — 线性模型

```
Fx = Cx * kappa
Fy = Cy * tan(alpha)
```

- 优点：计算最快，CasADi 友好，适合 MPC 内嵌
- 缺点：不考虑摩擦饱和，小滑移角线性区才准确
- **适用场景**：MPC 预测模型（默认配置）

### tireForcesBrush.m — 刷子模型

基于物理刷子模型的合并滑移公式，包含摩擦饱和（min(F, μFz)）。

- 优点：物理意义明确，处理联合滑移，精度介于线性和 Pacejka 之间
- 缺点：参数来自 Pacejka 标定，假设无联合滑移
- **适用场景**：仿真验证，对精度有一定要求但不需要全 Pacejka

### tireForcesPacejka.m — Pacejka 魔法公式（含联合滑移）

实现完整的 Pacejka 公式，包含联合滑移耦合项（Gx_alpha, Gy_kappa）：

```
Fx0 = μx·Fz·sin(Cx·atan(Bx·κ - Ex·(Bx·κ - atan(Bx·κ))))
Fx  = Fx0 · cos(Cxα·atan(Bx1·cos(atan(Bx2·κ))·α))   ← 横向耦合
```

- 优点：最精确，完整处理纵横向耦合
- 缺点：非线性强，MPC 内嵌计算代价高
- **适用场景**：参考轨迹生成、离线仿真、模型验证

---

## 使用方式

### 典型初始化流程

```matlab
% 1. 创建车辆对象
V = DefaultVehicle();

% 2. 选择轮胎模型（可选）
V.tireForces = @tireForcesPacejka;  % 或 Brush / Linear

% 3. 配置传动系统
simOpts.drvtrainConfig = 'motorOnEachWheel';  % 选择配置
init_drivetrain;  % 运行脚本，填充 V.EM 并生成 CasADi 符号变量

% 4. 调用动力学（需外部 dynamics 函数）
[dot_x, y] = V.dynamics(V, x0, u0, [], opts);
```

### MPC 集成建议

- 预测模型：`tireForcesLinear`（线性，CasADi 可微）
- 仿真/验证：`tireForcesPacejka`（精度最高）
- 传动配置选择取决于研究的控制策略：
  - 研究扭矩矢量控制 → `motorOnEachWheel` 或 `openDiffFrontETVRear`
  - 研究前后轴能量分配 → `openDiffFrontOpenDiffRear`

---

## 依赖项

- MATLAB（含面向对象支持）
- CasADi（`init_drivetrain.m` 中使用 `casadi.SX.sym`）
- 外部函数（未包含在本包中）：
  - `DefaultVehicle.dynamics` — 车辆动力学方程
  - `verticalForcesSS` — 稳态垂向力
  - `tireRollResistBasic` — 滚动阻力
  - `openDiffAxle` / `etvDiffAxle` / `tvdcDiffAxle` — 差速器函数（已内嵌于 `init_drivetrain.m`）

---

*Created by Nikolce Murgovski, Chalmers University of Technology, 2021–2022*  
