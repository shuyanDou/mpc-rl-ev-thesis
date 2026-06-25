"""josipkh/dimensionless-learning-mpc race_car model。

https://github.com/josipkh/dimensionless-learning-mpc/tree/main/race_car
Verschueren et al. 2016, "Towards time-optimal race car driving
using NMPC in real-time"(经典 acados race car 例子)。

================================  核心原理  ================================

原仓库的研究贡献是 "dimensionless learning"(用量纲分析得到尺度无关的控制
策略,再用贝叶斯优化调参)。但**模型本身**的核心只有两件事,本文件只复现这两件:

1) Frenet(曲线坐标)下的运动学自行车模型 —— "贴着赛道描述车"
   不在全局 xy 里描述车,而是相对**赛道中心线**来描述:
     s     : 沿中心线已经跑了多远(进度 / progress)
     n     : 偏离中心线多少(横向偏差,左右)
     alpha : 车头相对中心线切线的夹角
     v     : 车速
     D     : 油门 / 占空比 (throttle, ∈[-1,1],负=刹车)
     delta : 前轮转角
   这样做的好处:赛道弯曲信息全部塞进一个曲率函数 κ(s),"留在赛道里" 这个
   约束就变成简单的 n ∈ [n_min, n_max] 盒约束。

   控制量用的是 "变化率"(control-rate formulation):
     u = [dD, ddelta]  —— 油门变化率、转角变化率
   把 D、delta 提升为状态、对它们的变化率施加代价/约束,可以得到平滑的指令。

   动力学(对应原仓库 model.py 的 car_model_ocp):
     c1 = lr/l,  c2 = 1/l
     Fxd  = (cm1 - cm2 v) D - cr2 v^2 - cr0 tanh(cr3 v)   # 纵向驱动/阻力
     ṡ      = v cos(alpha + c1 delta) / (1 - κ(s) n)       # 沿中心线推进速度
     ṅ      = v sin(alpha + c1 delta)
     α̇      = v c2 delta - κ(s) ṡ
     v̇      = Fxd/m cos(c1 delta)
     Ḋ      = dD
     δ̇      = ddelta

2) "进度最大化" 的 MPC(本质是最短圈速)
   每个控制周期,把一个 "胡萝卜"(carrot)放在车前方 sref_N 米处,让代价函数去
   "追" 这个不断前移的 s 参考。追得越狠 → 车跑得越快 → 圈速越短。
   摩擦极限通过对 **横/纵向加速度** 的(软)约束体现:车不能超过抓地力上限。

================================  与原仓库的差异  ================================
  - 去掉了 dimensionless 缩放 + 贝叶斯优化(那是论文novelty,不是模型核心)。
  - 用纯 CasADi(Opti + IPOPT)代替 acados 代码生成,零编译、可逐行读懂。
  - 加速度/横向位置约束用简单的松弛变量(slack)软化,保证整圈可解。

用法:
  python experiments/exp05_josipkh_race_car.py
  python experiments/exp05_josipkh_race_car.py --show
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import yaml
import casadi as ca


# ----------------------------------------------------------------------------
# 配置与赛道加载
# ----------------------------------------------------------------------------
_DEFAULT_VEHICLE = "configs/vehicle/josipkh_race_car.yaml"
_DEFAULT_MPC = "configs/controllers/josipkh_race_car_mpc.yaml"
_DEFAULT_TRACK = "data/josipkh_race_car/track.txt"


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_track(path: str):
    """读取赛道:每行 [s, x, y, psi, kappa](中心线弧长、全局坐标、切线朝向、曲率)。"""
    arr = np.loadtxt(path)
    return dict(s=arr[:, 0], x=arr[:, 1], y=arr[:, 2], psi=arr[:, 3], kappa=arr[:, 4])


def build_curvature_spline(track: dict) -> ca.Function:
    """把离散的 κ(s) 拟合成 CasADi B-样条插值函数,并向前延拓一圈(赛道是闭环)。

    延拓的目的:MPC 的预测窗口 / 胡萝卜可能看到 s > 单圈长度,需要曲率仍然有定义。
    """
    s = track["s"]
    kappa = track["kappa"]
    s_max = s[-1]
    # 把第二圈接到后面(s 严格递增,直到 2*s_max)
    s_ext = np.concatenate([s, s[1:] + s_max])
    kappa_ext = np.concatenate([kappa, kappa[1:]])
    return ca.interpolant("kappa_s", "bspline", [s_ext], kappa_ext)


# ----------------------------------------------------------------------------
# 动力学:构建一个 CasADi 函数 f(x, u) -> dx/dt
# ----------------------------------------------------------------------------
def build_dynamics(veh: dict, kappa_s: ca.Function):
    """返回 (f, a_expr_fn):f 是显式 ODE,a_expr_fn 给出 [a_long, a_lat]。"""
    m = veh["m"]
    l = veh["l"]
    lr = veh["lr"]
    c1 = lr / l            # 转角对车头朝向的几何耦合系数
    c2 = 1.0 / l
    cm1, cm2 = veh["cm1"], veh["cm2"]
    cr0, cr2, cr3 = veh["cr0"], veh["cr2"], veh["cr3"]

    # --- 符号变量 ---
    s = ca.SX.sym("s")
    n = ca.SX.sym("n")
    alpha = ca.SX.sym("alpha")
    v = ca.SX.sym("v")
    D = ca.SX.sym("D")
    delta = ca.SX.sym("delta")
    x = ca.vertcat(s, n, alpha, v, D, delta)

    dD = ca.SX.sym("dD")
    ddelta = ca.SX.sym("ddelta")
    u = ca.vertcat(dD, ddelta)

    # --- 纵向力 ---
    Fxd = (cm1 - cm2 * v) * D - cr2 * v * v - cr0 * ca.tanh(cr3 * v)

    # --- Frenet 运动学 ---
    sdot = (v * ca.cos(alpha + c1 * delta)) / (1 - kappa_s(s) * n)
    f_expl = ca.vertcat(
        sdot,                                   # ṡ
        v * ca.sin(alpha + c1 * delta),         # ṅ
        v * c2 * delta - kappa_s(s) * sdot,     # α̇
        Fxd / m * ca.cos(c1 * delta),           # v̇
        dD,                                     # Ḋ
        ddelta,                                 # δ̇
    )
    f = ca.Function("f", [x, u], [f_expl])

    # --- 加速度(摩擦椭圆 / 抓地力极限) ---
    a_long = Fxd / m
    a_lat = c2 * v * v * delta + Fxd * ca.sin(c1 * delta) / m
    a_fn = ca.Function("a_fn", [x], [ca.vertcat(a_long, a_lat)])
    return f, a_fn
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          

# ----------------------------------------------------------------------------
# 构建一次 OCP(用 Opti),之后每个 MPC 步只更新参数 + 重解(热启动)
# ----------------------------------------------------------------------------
def build_ocp(veh: dict, mpc: dict, f: ca.Function, a_fn: ca.Function):
    """返回 (opti, handles)。代价 = 追前方 sref_N 处的 "胡萝卜" + 平滑输入。"""
    N = int(mpc["N"])
    dt = float(mpc["dt"])
    # YAML 把部分 "1.0e3" 这类指数写法解析成字符串,这里统一转成 float
    Q = np.diag(np.asarray(mpc["Q"], dtype=float))
    R = np.diag(np.asarray(mpc["R"], dtype=float))
    Qe = np.diag(np.asarray(mpc["Qe"], dtype=float))
    sref_N = float(mpc["sref_N"])
    sw = float(mpc["slack_weight"])

    opti = ca.Opti()
    X = opti.variable(6, N + 1)   # 状态轨迹
    U = opti.variable(2, N)       # 控制(变化率)轨迹
    Sa = opti.variable(2, N + 1)  # 加速度约束松弛(纵/横)
    Sn = opti.variable(1, N + 1)  # 横向位置约束松弛
    p_x0 = opti.parameter(6)      # 当前实测状态(每步更新)
    s0 = p_x0[0]                  # 当前进度,胡萝卜从这里往前放

    # ---- 多重打靶 + RK4 把相邻节点缝起来 ----
    for k in range(N):
        k1 = f(X[:, k], U[:, k])
        k2 = f(X[:, k] + dt / 2 * k1, U[:, k])
        k3 = f(X[:, k] + dt / 2 * k2, U[:, k])
        k4 = f(X[:, k] + dt * k3, U[:, k])
        opti.subject_to(X[:, k + 1] == X[:, k] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))

    opti.subject_to(X[:, 0] == p_x0)  # 初值条件

    # ---- 代价 ----
    J = 0
    for k in range(N + 1):
        # 第 k 个节点的 s 参考:线性插到前方 sref_N(终端正好到 s0 + sref_N)
        s_ref = s0 + sref_N * (k / N)
        if k == 0:
            pass  # 起点状态被 p_x0 钉死,不计状态代价(对应原例 cost_type_0)
        elif k < N:
            y_err = X[:, k] - ca.vertcat(s_ref, 0, 0, 0, 0, 0)
            J += ca.mtimes([y_err.T, Q, y_err])
        else:  # 终端
            y_err = X[:, k] - ca.vertcat(s_ref, 0, 0, 0, 0, 0)
            J += ca.mtimes([y_err.T, Qe, y_err])
        if k < N:  # 输入(变化率)代价
            J += ca.mtimes([U[:, k].T, R, U[:, k]])
    J += sw * (ca.sum2(Sa[0, :]) + ca.sum2(Sa[1, :]) + ca.sum2(Sn))  # 松弛 L1 惩罚
    opti.minimize(J)

    # ---- 盒约束(硬) ----
    opti.subject_to(opti.bounded(mpc["D_min"], X[4, :], mpc["D_max"]))
    opti.subject_to(opti.bounded(mpc["delta_min"], X[5, :], mpc["delta_max"]))
    opti.subject_to(opti.bounded(mpc["dD_min"], U[0, :], mpc["dD_max"]))
    opti.subject_to(opti.bounded(mpc["ddelta_min"], U[1, :], mpc["ddelta_max"]))

    # ---- 软约束:留在赛道内 + 不超过抓地力 ----
    opti.subject_to(Sa[:] >= 0)
    opti.subject_to(Sn[:] >= 0)
    for k in range(N + 1):
        # 横向位置 n ∈ [n_min, n_max](软)
        opti.subject_to(X[1, k] <= mpc["n_max"] + Sn[0, k])
        opti.subject_to(X[1, k] >= mpc["n_min"] - Sn[0, k])
        # 加速度极限(软)
        a = a_fn(X[:, k])
        opti.subject_to(a[0] <= mpc["a_long_max"] + Sa[0, k])
        opti.subject_to(a[0] >= mpc["a_long_min"] - Sa[0, k])
        opti.subject_to(a[1] <= mpc["a_lat_max"] + Sa[1, k])
        opti.subject_to(a[1] >= mpc["a_lat_min"] - Sa[1, k])

    opti.solver(
        "ipopt",
        {"print_time": 0, "ipopt.print_level": 0, "ipopt.max_iter": 200, "ipopt.tol": 1e-4},
    )
    return opti, dict(X=X, U=U, p_x0=p_x0, N=N, dt=dt)


# ----------------------------------------------------------------------------
# 闭环仿真:跑完一圈
# ----------------------------------------------------------------------------
def run_closed_loop(opti, h, f, a_fn, track: dict, nsim_max: int = 600):
    """每步:更新初值 → 解 OCP → 取第一个控制率 → RK4 推进 "真车" 一步。"""
    N, dt = h["N"], h["dt"]
    X, U, p_x0 = h["X"], h["U"], h["p_x0"]
    s_max = track["s"][-1]

    x_cur = np.zeros(6)  # 起步:原点、静止
    X_prev = U_prev = None
    log_x, log_u, log_a = [], [], []

    def rk4(xc, uc):
        k1 = f(xc, uc); k2 = f(xc + dt / 2 * k1, uc)
        k3 = f(xc + dt / 2 * k2, uc); k4 = f(xc + dt * k3, uc)
        return np.array(xc + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)).flatten()

    n_fail = 0
    for i in range(nsim_max):
        opti.set_value(p_x0, x_cur)
        if X_prev is not None:                 # 热启动:用上一步解的右移
            opti.set_initial(X, X_prev)
            opti.set_initial(U, U_prev)
        else:
            opti.set_initial(X[3, :], 1.0)     # 初猜:给个非零车速帮助收敛

        try:
            sol = opti.solve()
            Xs, Us = sol.value(X), sol.value(U)
        except RuntimeError:                   # 解失败:沿用 debug 值,继续
            Xs, Us = opti.debug.value(X), opti.debug.value(U)
            n_fail += 1

        u0 = Us[:, 0]
        log_x.append(x_cur.copy())
        log_u.append(u0.copy())
        log_a.append(np.array(a_fn(x_cur)).flatten())

        x_cur = rk4(x_cur, u0)                  # 推进 "真车"
        X_prev = np.hstack([Xs[:, 1:], Xs[:, -1:]])  # 右移热启动
        U_prev = np.hstack([Us[:, 1:], Us[:, -1:]])

        if x_cur[0] > s_max:                    # 跑完一圈
            break

    return (
        np.array(log_x),
        np.array(log_u),
        np.array(log_a),
        dict(steps=len(log_x), lap_time=len(log_x) * dt, solver_fails=n_fail),
    )


# ----------------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------------
def _interp_periodic(s_query, s_ref, vals):
    return np.interp(np.mod(s_query, s_ref[-1]), s_ref, vals)


def plot_track(simX, track, mpc, out_path):
    import matplotlib.pyplot as plt

    xr, yr, pr = track["x"], track["y"], track["psi"]
    n_hw = mpc["n_max"]
    # 赛道左右边界 = 中心线沿法向偏移 ±n_max
    xl, yl = xr - (+n_hw) * np.sin(pr), yr + (+n_hw) * np.cos(pr)
    xR, yR = xr - (-n_hw) * np.sin(pr), yr + (-n_hw) * np.cos(pr)

    # 驾驶轨迹:Frenet (s, n) -> 全局 xy
    s, n = simX[:, 0], simX[:, 1]
    x0 = _interp_periodic(s, track["s"], xr)
    y0 = _interp_periodic(s, track["s"], yr)
    psi0 = _interp_periodic(s, track["s"], pr)
    xd = x0 - n * np.sin(psi0)
    yd = y0 + n * np.cos(psi0)
    v = simX[:, 3]

    plt.figure(figsize=(7, 6))
    plt.plot(xr, yr, "k--", lw=0.8, alpha=0.5, label="centerline")
    plt.plot(xl, yl, "k-", lw=1.0)
    plt.plot(xR, yR, "k-", lw=1.0, label="track edge")
    sc = plt.scatter(xd, yd, c=v, cmap="viridis", s=12, label="driven line")
    plt.colorbar(sc, label="speed v [m/s]")
    plt.axis("equal")
    plt.legend(loc="best", fontsize=8)
    plt.title("exp05 — minimum-time race car (Frenet NMPC)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")


def plot_states(simX, simU, simA, mpc, out_path):
    import matplotlib.pyplot as plt

    dt = float(mpc["dt"])
    t = np.arange(simX.shape[0]) * dt
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(8, 9))
    ax[0].plot(t, simX[:, 3]); ax[0].set_ylabel("v [m/s]"); ax[0].grid()
    ax[1].plot(t, simX[:, 1], label="n")
    ax[1].axhline(mpc["n_max"], color="r", ls="--", lw=0.8)
    ax[1].axhline(mpc["n_min"], color="r", ls="--", lw=0.8)
    ax[1].set_ylabel("n [m]"); ax[1].grid()
    ax[2].plot(t, simX[:, 4], label="D (throttle)")
    ax[2].plot(t, simX[:, 5], label=r"$\delta$ (steer)")
    ax[2].legend(fontsize=8); ax[2].set_ylabel("input"); ax[2].grid()
    ax[3].plot(t, simA[:, 0], label="a_long")
    ax[3].plot(t, simA[:, 1], label="a_lat")
    for lim in (mpc["a_lat_max"], mpc["a_lat_min"]):
        ax[3].axhline(lim, color="r", ls="--", lw=0.8)
    ax[3].legend(fontsize=8); ax[3].set_ylabel("accel [m/s^2]")
    ax[3].set_xlabel("t [s]"); ax[3].grid()
    fig.align_ylabels(ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    args = _parse_args()

    veh = _load_yaml(args.vehicle)
    mpc = _load_yaml(args.mpc)
    track = load_track(args.track)

    kappa_s = build_curvature_spline(track)
    f, a_fn = build_dynamics(veh, kappa_s)
    opti, h = build_ocp(veh, mpc, f, a_fn)

    print("Running closed-loop lap...")
    simX, simU, simA, stats = run_closed_loop(opti, h, f, a_fn, track)
    print(f"  steps        : {stats['steps']}")
    print(f"  lap time     : {stats['lap_time']:.3f} s")
    print(f"  avg speed    : {simX[:, 3].mean():.3f} m/s")
    print(f"  max speed    : {simX[:, 3].max():.3f} m/s")
    print(f"  solver fails : {stats['solver_fails']}")

    os.makedirs(args.output_dir, exist_ok=True)
    track_png = os.path.join(args.output_dir, "exp05_track.png")
    states_png = os.path.join(args.output_dir, "exp05_states.png")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    plot_track(simX, track, mpc, track_png)
    plot_states(simX, simU, simA, mpc, states_png)

    with open(os.path.join(args.output_dir, "exp05_kpi.json"), "w") as fp:
        json.dump(
            {**stats, "avg_speed": float(simX[:, 3].mean()), "max_speed": float(simX[:, 3].max())},
            fp,
            indent=2,
        )

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
    else:
        print(f"Saved: {track_png}\n       {states_png}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vehicle", default=_DEFAULT_VEHICLE)
    p.add_argument("--mpc", default=_DEFAULT_MPC)
    p.add_argument("--track", default=_DEFAULT_TRACK)
    p.add_argument("--output-dir", default="data/josipkh_race_car/")
    p.add_argument("--show", action="store_true", help="弹出交互窗口(需图形界面)")
    return p.parse_args()


if __name__ == "__main__":
    main()
