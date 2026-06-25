"""https://github.com/casadi/casadi/blob/main/docs/examples/python/race_car.py

问题描述（一维赛车）：
  - 状态  x = [pos, speed]   （位置、速度）
  - 控制  u = throttle ∈ [0, 1]（油门）
  - 动力学 dx/dt = [speed, u - speed]   （u 加速，speed 自然阻尼）
  - 目标：用最短的总时间 T 从 pos=0（静止）跑到 pos=1
  - 约束：每个位置有一个“速度上限”（弯道限速），油门 ∈ [0,1]

数值方法：direct multiple-shooting（直接多重打靶）
  把连续时间轨迹离散成 N 段，每段端点的状态都是决策变量，
  再用 RK4 把相邻两点的动力学“缝合”起来（等式约束），交给 IPOPT 求解 NLP。

运行：
  python experiments/learn_casadi_race_car.py
  python experiments/learn_casadi_race_car.py --show
"""

from __future__ import annotations

import argparse

from casadi import Opti, vertcat, sin, pi


N = 100  # 控制区间数（轨迹被切成 N 段，N+1 个节点）


def solve_race_car():
    """构建并求解赛车 OCP，返回 (opti, sol, 关键变量)。"""
    opti = Opti()  # 创建一个优化问题对象，后面所有变量/约束都挂在它上面

    # ---- decision variables ----
    # X 是 2 x (N+1) 的矩阵：每一列是某个节点的状态 [pos; speed]
    X = opti.variable(2, N + 1)  # 状态轨迹
    pos = X[0, :]                # 第 0 行：位置序列
    speed = X[1, :]              # 第 1 行：速度序列
    U = opti.variable(1, N)      # 控制轨迹（油门），每段一个值
    T = opti.variable()          # 总时间（标量），也是要优化的未知量

    # ---- objective ----
    opti.minimize(T)  # 最小化总时间 = 跑得最快

    # ---- dynamic constraints ----
    # dx/dt = f(x, u)
    f = lambda x, u: vertcat(x[1], u - x[1])  # [d(pos)=speed, d(speed)=u-speed]

    dt = T / N  # 每个控制区间的时长（注意 T 是变量，所以 dt 也是符号表达式）
    for k in range(N):
        # 用经典 4 阶 Runge-Kutta 在一个 dt 内积分，得到下一个节点的状态预测
        k1 = f(X[:, k], U[:, k])
        k2 = f(X[:, k] + dt / 2 * k1, U[:, k])
        k3 = f(X[:, k] + dt / 2 * k2, U[:, k])
        k4 = f(X[:, k] + dt * k3, U[:, k])
        x_next = X[:, k] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # 关键：要求“积分预测出来的下一点”等于“决策变量里的下一点”
        # 这就是 multiple-shooting 的“缝合”等式约束，把离散点连成一条合法轨迹
        opti.subject_to(X[:, k + 1] == x_next)

    # ---- path constraints ----
    # 限速曲线随位置变化（模拟弯道），speed 不能超过它
    limit = lambda p: 1 - sin(2 * pi * p) / 2
    opti.subject_to(speed <= limit(pos))      # 速度上限
    opti.subject_to(opti.bounded(0, U, 1))    # 油门 0 ≤ u ≤ 1

    # ---- boundary conditions ----
    opti.subject_to(pos[0] == 0)    # 起点位置 0
    opti.subject_to(speed[0] == 0)  # 起步静止
    opti.subject_to(pos[-1] == 1)   # 终点位置 1（冲线）

    # ---- other constraints ----
    opti.subject_to(T >= 0)  # 时间必须为正

    # ----warm start ----
    # 非凸/非线性问题对初值敏感，给个合理猜测能帮助收敛
    opti.set_initial(speed, 1)
    opti.set_initial(T, 1)

    # ---- solve NLP ----
    opti.solver("ipopt")  # 选用 IPOPT 作为非线性求解后端
    sol = opti.solve()    # 真正开始求解

    return opti, sol, dict(pos=pos, speed=speed, U=U, T=T, limit=limit)


def main() -> None:
    args = _parse_args()

    opti, sol, v = solve_race_car()
    print(f"最短总时间 T = {sol.value(v['T']):.4f} s")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")  # 无显示环境（如 WSL/服务器）下用非交互后端
    import matplotlib.pyplot as plt

    pos = sol.value(v["pos"])
    speed = sol.value(v["speed"])
    U = sol.value(v["U"])

    plt.figure()
    plt.plot(speed, label="speed")
    plt.plot(pos, label="pos")
    plt.plot(v["limit"](pos), "r--", label="speed limit")
    plt.step(range(N), U, "k", label="throttle")
    plt.legend(loc="upper left")
    plt.xlabel("control interval k")
    plt.title(f"CasADi race car — minimal (T={sol.value(v['T']):.3f}s)")

    if args.show:
        plt.show()
    else:
        plt.savefig(args.out, dpi=120, bbox_inches="tight")
        print(f"图已保存到 {args.out}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--show", action="store_true", help="弹出交互窗口（需图形界面）")
    p.add_argument("--out", default="data/race_car_minimal.png", help="保存图片路径")
    return p.parse_args()


if __name__ == "__main__":
    main()
