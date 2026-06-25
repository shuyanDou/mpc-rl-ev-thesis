"""exp06 — 复现 leap-c race_car example(PR #295)的薄驱动器。

本文件【不实现任何模型/算法】,只负责"组装并运行"。所有重代码都住在
external/leap-c 的例子包里(由 PR #295 提供):

    leap_c/examples/race_car/
    ├── dynamics.py       车辆参数(质量、电机、滚阻…)的数据结构
    ├── bicycle_model.py  连续动力学 dx/dt + 赛道曲率 κ(s)。env 和 OCP 共用它
    ├── acados_ocp.py     参数化 MPC 问题(代价/约束/可学习权重)
    ├── planner.py        把 OCP 包成"可微策略":喂状态 → 解 MPC → 出控制
    └── env.py            Gymnasium 仿真环境(plant):走一步物理 + 给 reward

============================  文件怎么协作  ============================

闭环一拍(one step)里,零件这样接力:

    env.reset() ──► obs=[s,n,alpha,v,D,delta]          (env 给出当前状态)
                         │
                         ▼
    planner(obs) ──► 内部:① 用 obs[0]=s 在车前方 lookahead 处放一个移动的
                          s_ref 参考(planner.py 的 forward 干的)
                          ② 调 acados 解 MPC(acados_ocp.py 定义的问题,
                             动力学来自 bicycle_model.py)
                          ③ 返回最优控制序列,取第一个 u0=[derD,derDelta]
                         │
                         ▼
    env.step(u0) ──► 用 bicycle_model 的【同一套】动力学积一步 RK4,
                     得到下一个 obs,并算 reward / 判断是否跑完一圈
                         │
                         └──► 回到 planner(obs),循环……

关键点(也是为什么必须拆成多文件):
  - env 和 OCP 必须共用 bicycle_model 的动力学,否则"被控对象"和"控制器
    心里的模型"对不齐 —— 这里它们只差积分精度(env 1 步 RK4,OCP 3 子步)。
  - planner 继承 leap-c 的 AcadosPlanner 接口;env 实现 Gymnasium 接口。
    两个不同接口,所以是两个文件。
  - 本驱动器只做"组装" → 这就是为什么它能是一个小文件,而例子是一个包。

============================  怎么跑  ============================

    source ~/thesis/activate.sh           # 必须:设 ACADOS_SOURCE_DIR / LD_LIBRARY_PATH
    # 阶段 1:只构建 MPC 问题,确认符号结构(最快的成败信号)
    python experiments/exp06_race_car_repro.py --stage build
    # 阶段 2:planner 驱动 env 跑一段闭环,打印 s/n/v 的演化
    python experiments/exp06_race_car_repro.py --stage loop --steps 200

参考:scripts/race_car/run_planner_closed_loop.py 是功能更全(带绘图)的版本。
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from leap_c.examples.race_car.acados_ocp import (
    create_race_car_params,
    export_parametric_ocp,
)
from leap_c.examples.race_car.env import RaceCarEnv, RaceCarEnvConfig
from leap_c.examples.race_car.planner import RaceCarPlanner, RaceCarPlannerConfig
from leap_c.ocp.acados.parameters import AcadosParameterManager


def stage_build() -> None:
    """阶段 1:只把 MPC 问题(OCP)搭出来,打印它的结构。

    这一步不涉及仿真,纯粹验证 acados_ocp.py 能在你的 leap-c 版本上构建成功。
    如果 PR(旧版 API)和你的 #301 有漂移,最可能在这里第一时间暴露。
    """
    N = 50  # MPC horizon:向前看 50 个 0.02s = 1s
    # AcadosParameterManager 管理"可学习权重"(q/r/q_e)和"非学习参数"(s_ref)。
    params = create_race_car_params(param_interface="global", N_horizon=N)
    pm = AcadosParameterManager(parameters=params, N_horizon=N)
    # export_parametric_ocp 把动力学(bicycle_model)、代价、约束装进一个 AcadosOcp。
    ocp = export_parametric_ocp(pm, N_horizon=N, T_horizon=1.0)

    print("=== OCP 构建成功 ===")
    print(f"  状态维度 nx = {ocp.dims.nx}  (s, n, alpha, v, D, delta)")
    print(f"  控制维度 nu = {ocp.dims.nu}  (derD, derDelta)")
    print(f"  积分器        = {ocp.solver_options.integrator_type}")
    print(f"  代价类型      = {ocp.cost.cost_type} / {ocp.cost.cost_type_e}")
    print(f"  离散动力学维度 = {ocp.model.disc_dyn_expr.shape}")
    print(f"  路径约束维度   = {ocp.model.con_h_expr.shape}  (a_long, a_lat, n, D, delta)")


def stage_loop(steps: int, seed: int) -> None:
    """阶段 2:planner 驱动 env 跑一段闭环,看状态怎么演化。

    这一步真正把"env ↔ planner"的接力跑起来(见文件顶部的协作图)。
    """
    # plant(被控对象):一个 Gymnasium 环境。
    env = RaceCarEnv(cfg=RaceCarEnvConfig(max_steps=steps))
    # controller(控制器):把 MPC 包成可微策略。
    planner = RaceCarPlanner(cfg=RaceCarPlannerConfig(sref_lookahead=3.0))

    obs, _ = env.reset(seed=seed)
    ctx = None  # acados 的求解上下文,用来热启动下一拍
    print(f"=== 闭环开始:dt={env.cfg.dt}s, 最多 {steps} 步 ===")

    for step in range(steps):
        # obs(numpy)→ torch tensor,加 batch 维度 (1, 6)
        obs_t = torch.tensor(obs, dtype=torch.float64).unsqueeze(0)
        with torch.no_grad():
            # planner 内部:放 s_ref → 解 MPC → 返回控制序列
            ctx, _u_init, _x_plan, u_plan, _value = planner(obs_t, ctx=ctx)
        # 取最优控制序列的第一个动作 u0,送给 env
        action = u_plan[0, 0, :].cpu().numpy().astype(np.float64)

        obs, reward, terminated, truncated, info = env.step(action)
        if step % 25 == 0:
            print(
                f"  step {step:4d}  s={obs[0]:+.3f}m  n={obs[1] * 100:+5.1f}cm  "
                f"v={obs[3]:.3f}m/s  reward={reward:+.4f}"
            )
        if terminated or truncated:
            kind = "跑完一圈(成功)" if terminated else "中止(出界/超步数)"
            print(f"  -> {kind},在第 {step + 1} 步;info={info}")
            break

    print("=== 闭环结束 ===")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["build", "loop"], default="build",
                   help="build=只搭 OCP;loop=跑闭环")
    p.add_argument("--steps", type=int, default=200, help="loop 阶段的最大步数")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.stage == "build":
        stage_build()
    else:
        stage_loop(args.steps, args.seed)


if __name__ == "__main__":
    main()
