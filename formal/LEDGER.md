# 正式实验清单 / Formal experiment ledger

本清单记录 `formal/` 下的每一个正式实验和每一次运行（包括停掉的、失败的和只用于对照的运行）：
配置、参数、代码版本、机器、结果放在哪里、主要结果和中途改动。新的正式实验或新的运行开始时就在
这里加一条，结束后补全结果，不删除旧条目。论文附录的实验设置表以本清单为准。

This ledger records every formal experiment under `formal/` and every run of it, including runs
that were stopped, failed or kept only for comparison: configuration, parameters, code version,
machine, where the results are, the headline results and every change made along the way. A new
formal experiment or run is added here when it starts and completed when it ends; entries are
never deleted. The experimental-setup tables of the thesis appendix are taken from this ledger.

| # | 实验 Experiment | 文件夹 Folder | 状态 Status | 论文位置 Thesis section |
|---|---|---|---|---|
| 1 | CartPole 正对照 / CartPole positive control | `formal/cartpole_control/` | seeds 0、1 跑完，未分析 / seeds 0 and 1 finished, not analysed | Results §6.1 `sec:r_control` (placeholders) |
| 2 | 跟踪 NMPC 的 Q[0] 扫描 / Q[0] sweeps on the tracking NMPC | `formal/nmpc_q0_sweeps/` | 完成并已分析 / finished and analysed | Results §6.2.1 `sec:r_prize_nmpc` |
| 3 | MPCC 名义车 SAC-FOP 训练 / MPCC nominal-car SAC-FOP training | `formal/mpcc_nominal_training/` | 运行中（另一个会话）/ running (another session) | tbd |

---

## 0. 通用约定 / Conventions

**中文。** 规则见 `formal/README.md`：每次运行写 `manifest.json`（代码版本、命令、配置、软件版本、
机器、墙钟时间、主要结果）；代码有未提交改动时拒绝启动；输出目录已存在时拒绝启动，从不续跑或覆盖；
互相比较的运行在同一机型上、每个任务一个 OpenMP 线程。被手动停掉或崩溃的运行，manifest 里的状态会
停在 `running`，因为最后一次写入没有发生，本清单会注明。

**English.** Rules are in `formal/README.md`: every run writes `manifest.json` (code version,
command, config, package versions, machine, wall time, headline results); a run refuses to start
from uncommitted code or into an existing output directory, and is never resumed or overwritten;
runs that are compared with each other use the same machine type and one OpenMP thread per job.
A run that was stopped by hand or crashed keeps the status `running` in its manifest, because the
final write never happened; this ledger says so where it applies.

| 项目 Item | 位置 Location |
|---|---|
| 代码 Code | `~/thesis/formal/<experiment>/`; shared platform code `~/thesis/formal/common/` |
| 代码版本 Code version | laptop: git commit in `manifest.json` → `code.commit`; VM: `code.stamp` line `thesis HEAD:` (written by `gce/push_code.sh`) |
| 笔记本输出 Laptop output | `~/thesis/output/formal/<experiment>/<run>/` and `<run>.log` (gitignored) |
| 虚拟机输出 VM output | `~/thesis/output/formal/<experiment>/<run>/` on the VM |
| 取回的输出 Pulled VM output | `~/thesis/gce_results/<VM>/formal/<experiment>/` (`bash gce/pull_results.sh --formal <experiment>`) |
| 提交的最终文件 Committed final files | `~/thesis/results/<experiment>/` |
| 论文 Thesis | `~/thesis-paper/include/*.tex`, figures in `~/thesis-paper/figure/results/` |

| 机器 Machine | 说明 Description |
|---|---|
| laptop | `DESKTOP-LI4N3MT`, Intel i7-8750H (6 cores, 12 threads), WSL2 |
| `thesis-vm` | GCE, project `thesis-510422`, zone `europe-north1-a`, AMD T2D; t2d-standard-8 (8 cores) on 2026-10-04 until the CartPole runs, t2d-standard-16 (16 cores, 62 GB) from the NMPC sweeps on |
| `thesis-vm2` | GCE t2d-standard-8 made from an image of `thesis-vm` (MPCC training, see §3) |

---

## 1. CartPole 正对照 / CartPole positive control (`formal/cartpole_control/`)

**目的。** 在参数确实有用的任务上，检验训练流程和评估方法能否发现随状态变化的参数收益。CartPole
上 SAC-FOP 学习 MPC 的摆角参考 `xref1`（一个全局可学参数，由随状态变化的策略给出）。

**Purpose.** Show that the training pipeline and the evaluation methods find a state-dependent
parameter gain where one exists: on CartPole, SAC-FOP learns the MPC's pole-angle reference
`xref1` (one global learnable parameter set by a state-dependent policy).

**状态 Status.** Seeds 0 and 1 finished on 2026-10-04; seeds 2-4 were stopped (see runs). Pulled,
not analysed. 本条目根据 `formal/cartpole_control/README.md` 和各运行的 manifest 整理（该实验在
另一个会话中完成）。/ This entry is compiled from `formal/cartpole_control/README.md` and the
run manifests (the experiment was run in another session).

**代码 Code.** `train.py`, `reconcile.py`, `launch_seeds.sh`; commits `3057174`, `815913e`.

| 参数 Parameter | 设置 Setting |
|---|---|
| Env / controller | leap-c `cartpole` / `cartpole` (pole-angle reference `xref1` learnable) |
| Algorithm | SAC-FOP, variant `fop`: parameter noise, no entropy correction; settings identical to leap-c `scripts/run_sac_fop.py --env cartpole --with-val` except `ckpt_modus="all"` and no replay-buffer checkpoint |
| Steps | 200 000, `train_start` 0, validation every 10 000 steps, 20 deterministic validation episodes |
| SAC | gamma 0.99, tau 0.005, soft update every step, batch 64, buffer 1 000 000, `update_freq` 4, 2 critics |
| Learning rates | lr_q 1e-3, lr_pi 1e-3, lr_alpha 1e-3, initial alpha 0.02, `target_entropy` None, entropy reward bonus on |
| Networks | critic and actor MLP 3 x 256, ReLU, orthogonal init; actor: identity extractor, squashed Gaussian, `residual=False` |
| Seeds | 0-4 launched |
| Threads | `OMP_NUM_THREADS=1`; leap-c batch solver 4 threads (default) |

| 运行 Run | 机器 Machine | 代码 Code | 开始 Start (UTC) | 墙钟 Wall [s] | 状态 Status | 结果 Result |
|---|---|---|---|---|---|---|
| `reconcile_july_seed0_ompdefault` | laptop | `3057174` | 2026-10-04 13:02 | 802 | finished | 10 000 steps; val scores at 0 and 10 000 bitwise equal to the July run (0.8373414278030396, 9.41877555847168) |
| `reconcile_july_seed0` | laptop | `3057174` | 2026-10-04 12:48 | 811 | finished | same with one OpenMP thread: 0.8373443 and 9.6518383 (thread count changes rounding) |
| `seed0` | thesis-vm (8 cores) | `815913e` | 2026-10-04 14:09 | 10 535 | finished | final val 19.466, best 19.472 (of 20) |
| `seed1` | thesis-vm (8 cores) | `815913e` | 2026-10-04 14:09 | 9 731 | finished | final val 19.325, best 19.473 |
| `seed2`, `seed3`, `seed4` | thesis-vm (8 cores) | `815913e` | 2026-10-04 14:09 | — | stopped ~15:10-15:14 UTC (manifest says `running`) | 5 jobs on 8 cores ran 3.5 times slower; Shuyan kept 2 seeds |

**结果在哪里 Where the results are.** VM `~/thesis/output/formal/cartpole_control/`; pulled to
`~/thesis/gce_results/thesis-vm/formal/cartpole_control/` (all five seed folders, 244 MB);
reconcile runs in `~/thesis/output/formal/cartpole_control/`. Not yet in `results/`.

---

## 2. 跟踪 NMPC 的 Q[0] 扫描 / Q[0] sweeps on the tracking NMPC (`formal/nmpc_q0_sweeps/`)

**目的。** 不经训练，测量 leap-c Frenet NMPC 的弧长权重 Q[0] 能带来多少收益：作为一个选好的常数、
作为圈内"直道一个值、弯道一个值"的调度、作为按车调的常数。它们是这个平台上两个 SAC-FOP 学习器的
参考策略，也用来决定学习器的 box 和初值。

**Purpose.** Without training, measure what the arc-length weight Q[0] of leap-c's Frenet NMPC
can buy: as one well-chosen constant, as a within-lap "straight / corner" schedule, and as a
constant tuned per vehicle. These are the reference policies for the two SAC-FOP learners on this
platform and decide their box and initial value.

**状态 Status.** Finished 2026-10-04 and analysed. 正式结果是迭代上限 50 的四个运行。/ The formal
results are the four runs with the SQP iteration limit of 50.

**协议 Protocol.** `formal/nmpc_q0_sweeps/PROTOCOL.md` (written before the runs, with a change log).

**代码 Code.** Platform `formal/common/nmpc.py` (shared with the later NMPC learners);
`sweep.py`, `analyze.py`, `reconcile.py`, `launch_sweeps.sh`; leap-c option
`nlp_solver_max_iter` in `leap_c/examples/race_car/{planner,acados_ocp}.py` (default 200).

| 提交 Commit | 内容 Content |
|---|---|
| `3ad955e` | platform, three sweeps, protocol (30 val / 30 test starts, 10 vehicles x 10 starts, 200 iterations) |
| `86e8afe` | reconcile: parse fix |
| `dbe9d6d` | reconcile: deterministic reference lap |
| `9e3b148` | sizes cut to 5 / 5 starts, 3 vehicles x 5 starts (Shuyan) |
| `656d004` | SQP iteration limit 50 (Shuyan); **formal runs** |
| `2b7c85c` | committed results, PDF figure |

### 2.1 平台 / Platform

| 参数 Parameter | 设置 Setting |
|---|---|
| 控制器 Controller | leap-c `race_car_q0` (`param_interface="q0_only"`): only Q[0] learnable/set from outside, all other weights fixed |
| 时域 Horizon | N = 50 stages, T = 1.0 s (0.02 s per stage); terminal arc-length target 3 m ahead (`sref_lookahead`), s_ref linear over the horizon |
| 代价 Cost | NONLINEAR_LS, **Gauss-Newton Hessian**; W = (N/T) diag(Q, R), W_e = Qe/(N/T); Q = [Q[0], 1e-8, 1e-8, 1e-8, 1e-3, 5e-3], R = [1e-3, 5e-3], Qe = [5, 10, 1e-8, 1e-8, 5e-3, 2e-3] |
| Q[0] 传入 How Q[0] is set | parameter `q_diag_sqrt_0 = sqrt(Q[0] * 50)`, float32; not clipped to the box in sweeps |
| 可学 box Learnable box | [0.01, 0.17]; race_car_q0 default (residual anchor) 0.02; leap-c / acados example value 0.10 |
| OCP 动力学 OCP dynamics | Frenet bicycle model, DISCRETE integrator = ERK4 with 3 substeps per stage |
| 约束 Constraints | derD in [-10, 10], derDelta in [-2, 2] (hard); a_long in [-4, 4] (soft), a_lat in [-4, 4], n in [-0.12, 0.12] (soft), D in [-1, 1], delta in [-0.40, 0.40]; soft weights zl = zu = 100, Zl = Zu = 1; loose soft box n in [-12, 12] |
| NLP 求解器 NLP solver | SQP, tol 1e-4, **at most 50 iterations** in the formal runs (200 in the comparison runs and in leap-c) |
| QP 求解器 QP solver | PARTIAL_CONDENSING_HPIPM, `qp_solver_ric_alg = 1` |
| 热启动 Warm start | previous step's solution; first solve from leap-c's zero initializer; a failed solve is retried once from the initializer |
| 批量求解器 Batch solver | 1 thread, 1 pre-allocated solver (leap-c defaults 4 and 256 give bitwise identical laps, `reconcile.py`) |
| 被控对象 Plant | `RaceCarEnv`, MPC's own vehicle (curriculum stage 2): m 0.043, C1 0.5, C2 15.5, Cm1 0.28, Cm2 0.05, Cr0 0.011, Cr2 0.006; one RK4 step per control step |
| 控制步 Control step | dt = 0.02 s, at most 1000 steps (20 s) |
| 赛道 Track | leap-c default, length 8.710 m; start at s = -2 m, standing (v = 0) |
| 出界 Off track | \|n\| > 0.12 + 0.05 = 0.17 m at a control step ends the episode |
| 奖励 Reward | 120 per metre of progress (only while v > 0) - 186 per second + 30 on completion - 150 on leaving the track |
| 线程 Threads | `OMP_NUM_THREADS=1`, one single-threaded worker process per lap |

### 2.2 起点和车辆 / Starts and vehicles

| 项目 Item | 设置 Setting |
|---|---|
| 起点抖动 Start jitter | s fixed at -2 m; n ~ U[-0.02, 0.02] m, alpha ~ U[-0.05, 0.05] rad (same as the MPCC platform), env generator seeded with the start seed |
| 验证起点 Validation starts | seeds 1000-1004 (5), used only to select |
| 测试起点 Test starts | seeds 2000-2004 (5), used only to report |
| 车辆起点 Vehicle starts | seeds 3000-3004 (5), the same on every vehicle |
| 原始起点 Un-jittered start | leap-c start [-2, 0, 0, 0, 0, 0], run for every fixed Q[0]; link to old numbers, never used to select or report |
| 车辆 Vehicles | Cm1, Cr0, Cr2 scales ~ U[0.90, 1.10], seed 20261004, first 3 of the draw: car00 (0.909807, 0.981272, 1.024592), car01 (1.086593, 0.917450, 1.090120), car02 (0.951183, 1.091276, 1.095662) |

### 2.3 合格、挑选、统计 / Admissibility, selection, statistics

| 规则 Rule | 定义 Definition |
|---|---|
| `pass_track`（挑选用 / used for selection） | completed, never off the track, no step with v < 0, finished within 20 s |
| `pass_no_qp_fail` | `pass_track` and no solver status other than 0 and 2 (iteration limit) |
| `pass_strict` | `pass_track` and every solve returned status 0 |
| 圈时 Lap time | interpolated time at which s passes the finish line, from the standing start; line-to-line time recorded as `flying_time` |
| 挑选 Selection | higher pass rate first, then lower mean lap time over passing laps; ties to the smaller mean Q[0] |
| 统计 Statistics | Wilson 95 % intervals for pass rates; paired lap-time differences by start with bootstrap 95 % interval (10 000 resamples, seed 0) |

**中文。** 求解器条款在这个平台上不可用：每一圈都有约 12% 的步不收敛（多数是到了迭代上限，少数是
QP 失败），车照样跑完，所以严格规则会判所有圈不合格。三种规则都记录，挑选用 `pass_track`。论文里
求解器条款怎么写还没定。

**English.** The solver clause cannot be used on this platform: about 12 % of the steps of every
lap do not converge (mostly the iteration limit, a few QP failures) while the laps still complete,
so the strict rule rejects every lap. All three rules are recorded and `pass_track` is used for
selection. How the thesis states the solver clause is still open.

### 2.4 三个扫描 / The three sweeps

| 扫描 Sweep | 设置 Setting | 圈数 Laps |
|---|---|---|
| 固定 Q[0] / Fixed (`fixed`) | Q[0] = 0.010, 0.015, ..., 0.170 (33 values), nominal vehicle, 5 val + 5 test starts + un-jittered start | 363 |
| box 以上补充 / Above the box (`fixed_above_box`) | Q[0] = 0.175, ..., 0.250 (16 values), same starts; added by Claude, not in Shuyan's list | 176 |
| 直道/弯道调度 / Schedule (`schedule`) | Q[0] = q_straight when \|kappa(s + lead)\| < 0.5, else q_corner, one-step switch. Round 1 (val): q_s, q_c in {0.01, 0.03, ..., 0.17}, q_s != q_c (72), lead 0.2 m. Round 2 (val): +-0.02 around the round-1 winner in steps of 0.01 inside the box, leads 0 / 0.2 / 0.4 m, constants and repeats excluded. Winner over both rounds on the test starts, plus the round-1 winner if different | 555 (72 + 37 schedules x 5, + 10 test) |
| 逐车常数 / Per vehicle (`per_vehicle`) | the 33 fixed values on each of 3 vehicles x 5 starts; per-vehicle best chosen on all 5 starts (in-sample) and on 3000-3001, reported on 3002-3004 (out-of-sample) | 495 |

### 2.5 运行 / Runs

| 运行 Run | 用途 Role | 机器 Machine | 代码 Code | Workers | 圈数 Laps | 开始 Start (UTC) | 墙钟 Wall [s] | 状态 Status |
|---|---|---|---|---|---|---|---|---|
| `fixed` | **formal** | thesis-vm 16 cores | `656d004` | 3 | 363 | 2026-10-04 21:26 | 1221 | finished |
| `fixed_above_box` | **formal** (supplement) | thesis-vm 16 cores | `656d004` | 1 | 176 | 2026-10-04 21:26 | 1213 | finished |
| `schedule` | **formal** | thesis-vm 16 cores | `656d004` | 7 | 555 | 2026-10-04 21:26 | 811 | finished |
| `per_vehicle` | **formal** | thesis-vm 16 cores | `656d004` | 5 | 495 | 2026-10-04 21:26 | 1033 | finished |
| `fixed_maxiter200` | comparison: 200 iterations | thesis-vm 16 cores | `9e3b148` | 3 | 363 | 2026-10-04 20:10 | 3115 | finished |
| `fixed_above_box_maxiter200` | comparison | thesis-vm 16 cores | `9e3b148` | 1 | 176 | 2026-10-04 20:10 | 3370 | finished |
| `schedule_maxiter200` | comparison | thesis-vm 16 cores | `9e3b148` | 7 | 665 | 2026-10-04 20:10 | 2396 | finished |
| `per_vehicle_maxiter200` | comparison | thesis-vm 16 cores | `9e3b148` | 5 | 495 | 2026-10-04 20:10 | 2666 | finished |
| `fixed_30starts_stopped` | stopped, not analysed (30 / 30 starts, 200 iterations) | thesis-vm 16 cores | `86e8afe` | 3 | 153 partial | 2026-10-04 19:44 | ~10 min | stopped by hand (manifest `running`) |
| `fixed_above_box_30starts_stopped` | stopped, not analysed | thesis-vm 16 cores | `86e8afe` | 1 | 71 partial | 2026-10-04 19:44 | ~10 min | stopped by hand |
| `schedule_30starts_stopped` | stopped, not analysed | thesis-vm 16 cores | `86e8afe` | 7 | 374 partial | 2026-10-04 19:44 | ~10 min | stopped by hand |
| `per_vehicle_30starts_stopped` | stopped, not analysed (10 vehicles x 10 starts) | thesis-vm 16 cores | `86e8afe` | 5 | 236 partial | 2026-10-04 19:44 | ~10 min | stopped by hand |
| `reconcile` | platform check at 200 iterations | laptop | `dbe9d6d` | 1 | 7 | 2026-10-04 19:49 | 192 | finished, all match |
| `reconcile_maxiter50` | same + 50-vs-200 record | laptop | `656d004` | 1 | 13 | 2026-10-04 21:25 | 261 | finished, all match |
| `reconcile_training_lap_reference` | superseded (wrong reference lap) | laptop | `86e8afe` | 1 | 7 | 2026-10-04 19:43 | 199 | finished, 1 mismatch (reference was a training lap) |
| `reconcile_crashed_parse` | superseded | laptop | `3ad955e` | 1 | — | 2026-10-04 19:42 | — | crashed on a CSV parse bug (manifest `running`) |

**中文。** 每个扫描进程用 `formal/launch.sh` 作为 systemd 任务启动，内存上限 = workers + 2 GB。启动命令：
`bash formal/nmpc_q0_sweeps/launch_sweeps.sh 16`；补充扫描的网格参数是 `--q0-grid 0.175:0.25:0.005`。
单圈耗时：200 次迭代约 25 s，50 次约 10 s（单核）。

**English.** Each sweep process is a systemd job started through `formal/launch.sh`, memory cap
= workers + 2 GB. Launch command: `bash formal/nmpc_q0_sweeps/launch_sweeps.sh 16`; the supplement
uses `--q0-grid 0.175:0.25:0.005`. One lap costs about 25 s of one core at 200 iterations and
about 10 s at 50.

### 2.6 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录、manifest、日志 Lap records, manifests, logs (all runs above) | VM `~/thesis/output/formal/nmpc_q0_sweeps/<run>/` (`laps.csv`, `manifest.json`, `vehicles.csv`) and `<run>.log`; pulled to `~/thesis/gce_results/thesis-vm/formal/nmpc_q0_sweeps/` |
| 正式结果分析 Analysis of the formal runs | `~/thesis/gce_results/thesis-vm/formal/nmpc_q0_sweeps/analysis/`: `summary.md`, `summary.json`, `fixed_q0.png/.pdf`, `per_vehicle_q0.png` |
| 200 次对照分析 Analysis of the 200-iteration runs | same folder, `analysis_maxiter200/` |
| 提交的最终文件 Committed final files (commit `2b7c85c`) | `~/thesis/results/nmpc_q0_sweeps/`: `summary.md/json`, `fixed_q0.pdf/png`, `per_vehicle_q0.png`, `laps/{fixed,fixed_above_box,schedule,per_vehicle,vehicles}.csv`, `manifests/` (all 8 finished sweep runs), `maxiter200/summary.md/json`, `reconcile.json` |
| 校核 Reconciliation | `~/thesis/output/formal/nmpc_q0_sweeps/reconcile*/reconcile.json` (laptop) |
| 论文 Thesis | `thesis-paper/include/Results.tex` §`sec:r_prize_nmpc`, Figure `fig:r_nmpc_fixed` (`figure/results/nmpc_fixed_q0.pdf`), Table `tab:r_nmpc_prize`; RQ1 answer and Table `tab:r_ladder` |
| 重新分析 Re-run the analysis | `python -m formal.nmpc_q0_sweeps.analyze --root gce_results/thesis-vm/formal/nmpc_q0_sweeps` |

### 2.7 主要结果 / Headline results (formal runs, 50 iterations)

| Q[0] | 验证 Val pass, lap [s] | 测试 Test pass, lap [s] |
|---|---|---|
| 0.010 | 5/5, 7.102 | 5/5, 7.140 |
| 0.100 (leap-c default) | 5/5, 6.519 | 5/5, 6.528 |
| 0.150 | 5/5, 6.409 | 5/5, 6.398 |
| **0.160 (selected)** | **5/5, 6.362** | **5/5, 6.369** |
| 0.165 | 4/5, 6.354 | 3/5, 6.339 |
| 0.170 | 2/5, 6.340 | 3/5, 6.331 |
| 0.175-0.250 | 8 of 160 laps pass (val + test) | |

**中文。**
- 圈时随 Q[0] 单调下降；0.160 以下 310 圈只有 8 圈零散失败（6 圈出界、2 圈部分倒车），0.160 以上
  合格率急剧下降。验证常数 0.160，比 leap-c 默认 0.10 每圈快 0.16 s（约 8 个控制步）。
- 零散失败的位置随求解器设置变化（200 次迭代时选出 0.155，测试 6.384 s），0.160 以上的下降在两种
  设置下相同。不抖动的原始起点在 0.155、0.160 出界，在 0.165、0.170 跑完。
- 调度：选出直道 0.17、弯道 0.15、不前瞻（整圈平均 0.160）；测试 4/5 合格，配对比验证常数慢 0.005 s
  （95% 区间 -0.014 到 +0.034 s）。200 次迭代时快 0.023 s（-0.049 到 +0.002 s）。
- 逐车：3 辆车最好的常数都是 0.160，逐车调参没有收益（200 次迭代时 0.016 s）。
- 求解器：所有步中 12.7% 状态非零（12.2% 迭代上限，0.57% QP 失败），1589 圈每圈都有。
- 结论：跟踪 NMPC 上的收益只在 Q[0] 的水平。

**English.**
- Lap time falls monotonically with Q[0]; up to 0.160 only 8 of 310 laps fail (6 off track, 2
  partly backwards), above 0.160 the pass rate drops sharply. The validation constant 0.160 is
  0.16 s per lap (about 8 control steps) faster than leap-c's default 0.10.
- The isolated failures move with the solver setting (at 200 iterations the selected constant is
  0.155, 6.384 s on test); the drop above 0.160 is the same under both. The un-jittered start
  leaves the track at 0.155 and 0.160 and completes at 0.165 and 0.170.
- Schedule: selected 0.17 on straights, 0.15 in corners, no look-ahead (lap mean 0.160); 4/5 on
  test, 0.005 s slower than the validation constant on paired starts (95 % interval -0.014 to
  +0.034 s); at 200 iterations 0.023 s faster (-0.049 to +0.002 s).
- Per vehicle: the best constant is 0.160 on all three vehicles; no gain from per-vehicle tuning
  (0.016 s at 200 iterations).
- Solver: 12.7 % of all steps return a non-zero status (12.2 % iteration limit, 0.57 % QP
  failure); all 1589 laps contain such steps.
- Conclusion: on the tracking NMPC the prize lies only in the level of Q[0].

**校核结果 Reconciliation.** At 200 iterations the un-jittered laps reproduce the development runs
(schedule-sweep fixed laps at Q[0] = 0.10, 0.14, 0.15, 0.16, 0.17: same steps, score within
0.05; lap-constant smoke step-0 validation lap at 0.02001298: 346 steps, 32.385), and the sweep
controller is bitwise identical to leap-c's default solver resources. At 50 iterations completed
laps change by at most 0.012 s; Q[0] = 0.16 now leaves the track from that start and 0.17
completes.

**求解器测量 Solver measurements** (4 laps, 1294 steps, 200 iterations): converged solves need 7
SQP iterations (median), 95 % within 18, 99 % within 37, at most 143; a non-converged step fails
both the warm-started solve and the cold retry (2 x 200 iterations, about 0.6 s vs 19 ms);
stationarity residual of its iterate median 2e-2 (tol 1e-4). At 50 iterations a SAC-FOP batch-64
update took 1.8 s instead of 4.9 s on the laptop, and 78.1 % instead of 80.4 % of batch samples
kept.

### 2.8 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-04 | Selection uses `pass_track`; all three rules recorded | strict solver clause rejects every lap |
| 2026-10-04 | `n_batch_init=1`, 1 batch thread in sweeps | leap-c default pre-allocates 256 solvers (1.65 GB per worker); bitwise identical |
| 2026-10-04 | Reconcile reference changed to the exp08 step-0 validation lap | the training lap first used is not a fixed-Q[0] rollout |
| 2026-10-04 | **Sizes: 30 / 30 starts, 10 vehicles x 10 starts → 5 / 5 starts, 3 vehicles x 5 starts** (Shuyan) | many starts and vehicles not needed now; reminder requested for later multi-start / multi-vehicle / multi-seed experiments |
| 2026-10-04 | **SQP iteration limit 200 → 50** (Shuyan) | converged solves need ≤ 37 iterations in 99 %; the 11 % non-converged steps took about 80 % of lap time |
| 2026-10-04 | Supplement `fixed_above_box` added (Claude) | to judge the box from above |

### 2.9 未决事项 / Open items

- 求解器条款在论文里怎么写 / how the solver clause is stated for this platform (`\todo` in Results.tex).
- 两个 NMPC 学习器的 box 和初值 / box and initial value of the two NMPC learners. Proposal: keep the
  top at 0.17; global actor [0.01, 0.17] starting at 0.10; state actor [0.15, 0.17] anchored at
  0.16 (the box centre in sqrt space). race_car_q0's box and default are hard-coded in
  `acados_ocp.py` (0.01 / 0.17 / 0.02) and must be passed per run.
- 第 5 章 NMPC 一列需要更新 / the NMPC column of Chapter 5 is out of date (200 steps, 20 vehicles,
  no training, solver clause, SQP limit).

---

## 3. MPCC 名义车 SAC-FOP 训练 / MPCC nominal-car SAC-FOP training (`formal/mpcc_nominal_training/`)

**状态 Status.** 代码和协议已提交（`f59a0ed`），据 `formal/README.md` 正在 GCE 上运行，由另一个会话
负责。本条目只摘录协议，运行表和结果由运行它的会话补全。/ Code and protocol committed (`f59a0ed`);
according to `formal/README.md` running on GCE, handled by another session. This entry only
summarises the protocol; the run table and results are to be completed by the session that runs it.

**协议 Protocol.** `formal/mpcc_nominal_training/PROTOCOL.md`; platform `formal/common/mpcc.py`.

| 参数 Parameter | 设置 Setting |
|---|---|
| MPC | learnable Frenet MPCC v2, cost -mu v_theta; mu the only learnable parameter; N = 20, T = 2 s |
| NLP / QP solver | full SQP, at most 200 iterations, exact Hessian, PROJECT regularisation 1e-6, funnel L1 line search; HPIPM partial condensing, tau_min 1e-3; all tolerances 1e-6 |
| mu box | [0.08, 0.14]; every actor starts at mu 0.10 |
| Plant | nominal vehicle, control step 0.1 s in 5 substeps, per-substep saturation, at most 200 steps (20 s); three-level fallback |
| Pass | completed; \|n\| <= 0.17 m at every substep; no solver failure; no fallback; no timeout; never v < 0 |
| Reward | 120 per metre, -186 per second, +30 on completion, -600 on violation or timeout |
| SAC | 100 000 steps, validation every 5 000; gamma 0.995, tau 0.02, batch 64, buffer 40 000, lr_q 3e-4, lr_pi 1e-4, lr_alpha 3e-4, 2 critics, 3 x 256 networks, update every 4 steps from step 200 |
| Configurations | `state_fixed_alpha` (main), `state_fixed_alpha_no_pair`, `state_alpha0`, `state_auto_alpha`, `global_mu_per_lap`; seeds 0 and 1 |
| Starts / vehicles | validation 7000-7004 on nominal + 8 vehicles (seed 20261005); nominal test 8000-8059; test vehicles 31 x starts 9000-9009 |
| Machines | thesis-vm (t2d-standard-16, 4 runs), thesis-vm2 (t2d-standard-8, 1 run) |

运行表和结果：待补。/ Runs and results: to be added.
