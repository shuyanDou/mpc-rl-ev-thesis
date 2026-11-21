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
| 3 | MPCC 名义车 SAC-FOP 训练 / MPCC nominal-car SAC-FOP training | `formal/mpcc_nominal_training/` | 两个 seed 共 10 个运行全部跑完并取回，未分析 / all 10 runs (5 configurations × seeds 0, 1) finished and pulled, not analysed | tbd |
| 4 | leap-c 原版赛车 SAC-FOP（14 个权重）/ leap-c's original race-car SAC-FOP (14 weights) | `formal/leapc_race_car_original/` | seed 0 在第 ~26 500 步停止（Shuyan，2026-10-06），已取回；没学到 / seed 0 stopped at step ~26 500 (Shuyan, 2026-10-06), pulled; did not learn | — (reference run) |
| 5 | MPCC 0.12 m 余量下的 μ 学习 / MPCC progress-weight learning under a 0.12 m margin | `formal/mpcc_margin_schedule/` | E1-E4、E5b、E6、E7 完成并取回；E5a 等决定 / E1-E4, E5b, E6, E7 finished and pulled; E5a awaiting decision | tbd |
| 7 | MPCC 滞后误差权重 q_l 扫描 / MPCC lag-weight q_l sweep | `formal/mpcc_lag_weight/` | 完成并已分析 / finished and analysed | Results §6.2 `tab:r_gauge` |
| 8 | MPCC 轮廓误差权重 q_c 扫描（μ 0 和 0.10）/ MPCC contouring-weight q_c sweep (μ 0 and 0.10) | `formal/mpcc_contour_weight/` | 完成并已分析 / finished and analysed | — |
| 9 | MPCC 常数 (μ, q_c) 二维图 / MPCC constant (μ, q_c) map | `formal/mpcc_mu_qc_map/` | 完成并已分析 / finished and analysed | Results §6.1 `sec:r_platform` (conventional penalty) |
| 10 | MPCC SAC-FOP 不带成对损失（赛道边界平台）/ MPCC SAC-FOP without the pair loss (track-bound platform) | `formal/mpcc_track_bound/`（阶段 3np / phase 3np）| 2026-10-18 第 ~2 500 步停止（Shuyan：先扫描 q_c 和 μ 再决定学什么），未重跑 / stopped at step ~2 500 (Shuyan: scan q_c and μ first), not rerun | — |
| 11 | MPCC 常数 (μ, q_c) 二维图，所有软约束线性罚款 100 / MPCC (μ, q_c) map, all soft-constraint linear slack weights 100 | `formal/mpcc_mu_qc_map_z100/` | 完成并已分析 / finished and analysed | Results §6.1-6.2 `sec:r_platform`, `sec:r_structure` |
| 12 | MPCC 同时学 (μ, q_c)：SAC-FOP / SAC-ZOP，名义车 / MPCC learning (μ, q_c) with SAC-FOP / SAC-ZOP, nominal car | `formal/mpcc_two_param/` | 完成并已分析 / finished and analysed (SAC-FOP 08:23 UTC) | Results §6.3-6.4 `sec:r_learning`, `sec:r_schedule`; Discussion §7.4 `sec:d_critic` |
| 13 | MPCC 学习前的设计扫描：松弛权重 z 与代价权重逐个扫描 / MPCC design scans: slack weight z and cost weights one at a time | `formal/mpcc_weight_screen/` | 完成并已汇总；z* 规则给出 10 000，待 Shuyan 决定 / finished and aggregated; z* rule gives 10 000, awaiting Shuyan | Results §6.1-6.2 (planned) |
| 14 | MPCC 常数 (μ, q_c) 二维图，五条软约束 z = 0.1 与 z = 100，μ 均匀网格 / MPCC (μ, q_c) map at z = 0.1 and z = 100 on all five soft constraints, uniform μ grid | `formal/mpcc_mu_qc_map_two_z/` | 完成并已汇总 / finished and aggregated | 论文图 fig:r_maps 的替换图（文本未改）/ replacement for fig:r_maps (text unchanged) |
| 15 | MPCC SAC-FOP 训练到 10 万步：随状态 actor 与每圈常数 actor / MPCC SAC-FOP to 100 000 steps: state-dependent and per-lap actor | `formal/mpcc_two_param/`（补充 / supplement） | 完成并已汇总 / finished and aggregated | Results §6.3-6.4（待 Shuyan 看数字后决定）/ Results §6.3-6.4 (Shuyan decides after the numbers) |
| 16 | MPCC 四个学习器的 seed 1、2 / seeds 1 and 2 of the four MPCC learners | `formal/mpcc_two_param/`（补充 / supplement） | 完成并已汇总 / finished and aggregated | Results §6.3-6.4 `tab:r_learning`, `fig:r_learning`, `fig:r_schedule`（待定 / tbd） |
| 17 | 12 个学习器运行与 13 个常数在 60 个新测试起点上的评估 / the twelve learner runs and 13 constants on 60 fresh test starts | `formal/mpcc_two_param/`（补充 b / supplement b） | 完成并已汇总 / finished and aggregated | Results §6.3-6.4、Appendix `tab:app_paired`（待定 / tbd） |
| 18 | 失配车上的常数 (μ, q_c) 图（不训练）：C2、Cm1、Cr2 各改一个 / constant (μ, q_c) maps on mismatched cars, no training: C2, Cm1, Cr2 one at a time | `formal/mpcc_mismatch_map/` | 完成并已汇总 / finished and aggregated | Discussion 7.7 / outlook（待定 / tbd） |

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
| `thesis-vm` | GCE, project `thesis-510422`, zone `europe-north1-a`, AMD T2D (AMD EPYC 7B13); t2d-standard-8 (8 cores) on 2026-10-04 until the CartPole runs, t2d-standard-16 (16 cores, 62 GB) from the NMPC sweeps on |
| `thesis-vm2` | GCE t2d-standard-8 (8 cores, AMD EPYC 7B13, 31 GB), same project and zone; created 2026-10-04 23:38 UTC from image `thesis-vm-img-20261005` of `thesis-vm`'s 50 GB disk, same default service-account scopes; runs `state_alpha0` of the MPCC training (§3); **deleted with its disk 2026-10-06 ~01:30 UTC** (Shuyan) after `state_alpha0_seed0/1` were checksum-verified against `gce_results/thesis-vm/formal/mpcc_nominal_training/` (277 files each + logs identical) and its smoke-test output was copied to `gce_results/thesis-vm2/` |
| `thesis-vm3` | GCE, same project, zone **`europe-west4-a`** (C2D is not offered in europe-north1), AMD C2D (AMD EPYC 7B13, 2 threads per core); created 2026-10-05 16:00 UTC from image `thesis-vm-img-20261005` as c2d-highcpu-16 for the thread benchmark, resized to c2d-highcpu-32 (16 cores, 32 threads, 64 GB) for the leap-c original race-car run (§4); its acados batch-solve loop uses `schedule(dynamic)` (§4 change log); **deleted with its disk 2026-10-06 ~01:30 UTC** (Shuyan); its own files were the §4 runs (pulled, file lists identical) and benchmark/smoke scratch files plus the original acados template (`gce_results/thesis-vm3/scratch_2026-10-05/`); everything else on it was a copy of thesis-vm's image |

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

**目的。** 在名义车上用 SAC-FOP 学习 MPCC 的进度权重 μ（MPC 中唯一可学的参数），看学到的策略能否比
常数 μ 跑得更快，以及收益来自随状态变化的 μ，还是只来自换了一个更好的常数。一个主方法加四个变体，
每个变体只改一处：去掉成对监督、去掉熵项、自动温度、每圈只用一个 μ 的全局 actor。

**Purpose.** Train SAC-FOP on the MPCC progress weight μ (the only learnable MPC parameter) on
the nominal car, and see whether the learned policy laps faster than a constant μ, and whether
a gain comes from a state-dependent μ or only from a better constant. One main method and four
variants that each change one thing: no pair supervision, no entropy term, automatic
temperature, and a global actor that uses one μ per lap.

**状态 Status (2026-10-05 17:20 UTC).** 五个配置的 seed 0 和 seed 1 都已跑完 100 000 步，并已取回本地，两台虚拟机已关机。目前只有 5 个验证起点上的结果。60 个名义测试起点上的评估、测试车辆上的
评估、常数 μ 扫描（最佳常数对照）都还没跑，所以下面的数字还不能和常数 μ 比较。/ Seeds 0 and 1 of all five
configurations have finished 100 000 steps and are pulled to the laptop; both VMs are stopped. Only the 5 validation starts have been driven so far. The evaluation on the 60
nominal test starts, on the test vehicles and the fixed-μ sweep (the best-constant reference)
have not been run, so the numbers below cannot yet be compared with a constant μ.

**协议 Protocol.** `formal/mpcc_nominal_training/PROTOCOL.md` (committed before the first formal
run, with a change log); platform constants in `formal/common/mpcc.py`.

**代码 Code.** `train.py`, `launch_runs.sh`, `chain_next_seed.sh`, `reconcile.py`; the trainer,
rollout, fallback and pair loss are imported from the development code
`external/leap-c/scripts/exp12/` (`common.py`, `pair_supervision.py`, `run_sac_fop.py`,
`smoke.py`); pair data in `formal/data/pairs_combined_multiscale_v1/`.

| 提交 Commit | 内容 Content |
|---|---|
| `f59a0ed` (2026-10-05 01:48 CEST) | platform `formal/common/mpcc.py`, protocol, the five configurations, launch and chain scripts, reconcile script, pair data; optional `nlp_solver_max_iter` in `scripts/exp12/common.py` (default unchanged for exp10-exp13) |

**中文。** 两台虚拟机上的代码是 `f59a0ed` 的 rsync 副本（2026-10-05 01:48 CEST 推送），每个
manifest 的 `code.stamp` 都记录了它；未提交的只有两个已删除的 `PLAN_*.md` 和代码目录以外的未跟踪
文件，manifest 里 `dirty: false`。

**English.** On both VMs the code is the rsync copy of `f59a0ed` pushed on 2026-10-05 at 01:48
CEST; every manifest records it in `code.stamp`. The only uncommitted entries were the two deleted
`PLAN_*.md` files and untracked files outside the code folders, so the manifests say
`dirty: false`.

### 3.1 平台 / Platform

| 参数 Parameter | 设置 Setting |
|---|---|
| 控制器 Controller | learnable Frenet MPCC v2 (`leap_c/examples/race_car/mpcc_learnable_acados_ocp_v2.py`), built by exp12 `make_controller`; states s, n, alpha, v, D, delta, theta; inputs dD, ddelta, v_theta |
| 时域 Horizon | N = 20 stages, T = 2 s (0.1 s per stage); discrete dynamics = ERK4 with 3 substeps per stage |
| 阶段代价 Stage cost | q_c e_c² + q_l e_l² + ½ r_D dD² + ½ r_δ dδ² − μ v_theta, with q_c = 10, q_l = 1, r_D = 1e-2, r_δ = 5e-2 (leap-c 1e-6, 5e-6 times `rate_scale` 1e4) |
| 终端代价 Terminal cost | q_e,c e_c² + q_e,l e_l², q_e,c = 20, q_e,l = 2 |
| 可学参数 Learnable parameter | μ only (acados global parameter); box [0.08, 0.14]; every actor starts at μ = 0.10; fallback μ = 0.10 |
| 硬约束 Hard constraints | dD in [-10, 10], ddelta in [-2, 2], v_theta in [0, 5], v in [0, 5] |
| 软约束 Soft constraints | a_long, a_lat in [-4, 4] m/s², e_c in [-0.12, 0.12] m, D in [-1, 1], delta in [-0.40, 0.40] rad; L1 weight 0.1, L2 weight 1e-3 |
| NLP 求解器 NLP solver | full SQP, **at most 200 iterations** (see change log), exact Hessian, `PROJECT` regularisation eps 1e-6, funnel L1 line search; tolerances stat / eq / ineq / comp all 1e-6 (`smooth` profile) |
| QP 求解器 QP solver | PARTIAL_CONDENSING_HPIPM, `qp_solver_ric_alg = 0`, QP tolerances 1e-6, `tau_min` 1e-3 |
| 热启动 Warm start | previous solution shifted by one stage; leap-c's feasible initializer for the first solve |
| 被控对象 Plant | the MPC's own vehicle model (nominal car, scales Cm1 = Cr0 = Cr2 = 1); control step 0.1 s in 5 substeps of 0.02 s; actuator saturation at every substep; at most 200 steps (20 s); a_lat limit 4 m/s² only recorded (`alat_mode = report`) |
| 回退 Fallback | 1. re-solve with μ = 0.10 on a separate solver; 2. next control of the last successful plan; 3. emergency brake and straighten. In training any fallback step is a violation and ends the episode |
| 赛道 Track | leap-c default track (8.710 m, as in §2); standing start at s = -2 m |
| 起点抖动 Start jitter | n ~ U[-0.02, 0.02] m, alpha ~ U[-0.05, 0.05] rad; training episodes, validation and test starts all use it; the un-jittered start (seed 0) is the "link" lap |
| 合格 Pass | lap completed; \|n\| ≤ 0.17 m at every substep; no solver failure; no fallback; no timeout; never v < 0. \|n\| ≤ 0.12 m and a_lat 4 m/s² are recorded only |
| 圈时 Lap time | interpolated time at which s crosses the finish line, from the standing start |
| 线程 Threads | `OMP_NUM_THREADS=1`, torch 1 thread; batch solver 4 threads per run (8 for `state_alpha0` on thesis-vm2). The step-0 validation file is byte-identical in all five runs, so the batch-thread count does not change these laps |

### 3.2 训练设置 / Training settings (all configurations)

| 参数 Parameter | 设置 Setting |
|---|---|
| 算法 Algorithm | leap-c SAC-FOP, variant `fop`: parameter noise, no entropy correction, residual actor around μ = 0.10, squashed Gaussian, entropy reward bonus on |
| 步数 Steps | 100 000 environment steps (10 000 s of driving, about 1 100 episodes); first update at step 200, one critic update every 4 steps (24 950 critic updates) |
| Actor 更新 Actor updates | every 2nd critic update, only from step 700 and after 75 critic updates (12 412 actor updates); alpha updated at the same times when automatic |
| SAC | gamma 0.995, tau 0.02 (soft update every step), batch 64, replay buffer 40 000 (not saved), 2 critics |
| 学习率 Learning rates | lr_q 3e-4, lr_pi 1e-4, lr_alpha 3e-4 (automatic alpha only) |
| Critic 网络 Critic network | `scaling` extractor on the 11 observations, MLP 3 × 256, ReLU, orthogonal init |
| Actor 网络 Actor network | `race_car_actor` extractor, 8 inputs: n, heading error, v and the track curvature 0, 0.2, 0.4, 0.8, 1.6 m ahead; MLP 3 × 256, ReLU, orthogonal init, output layer zeroed so that the initial mean is μ = 0.10 in every state, log std 0; 134 402 parameters. Global actor: no MLP, 2 parameters (mean and log std) |
| 奖励 Reward | 120 per metre, -186 per second, +30 on completion, -600 on violation, -600 on timeout; a substep beyond \|n\| = 0.17 m and any fallback are violations and end the episode |
| 成对监督 Pair supervision | same-state slope loss, batch 32, target scale 0.494; training data `formal/data/pairs_combined_multiscale_v1/smooth/train.jsonl` (869 records, sha256 `1dcb4820f9e7...`); hold-out pairs (146 records, read at h = 0.01) and cliff hold-out (31 records) evaluated at every validation, never trained on |
| 关闭的部分 Switched off | cliff ranking loss, online pair refresh, risk model, stratified replay, active-set mask |
| 检查点 Checkpoints | every 5 000 steps (`ckpt_modus = "all"`): `pi`, `q`, `q_target`, `log_alpha`, `optimizers`, `trainer_state`; no replay buffer |
| 日志 Logging | CSV every 500 steps, window 500 |
| 验证 Validation | step 0 and every 5 000 steps: deterministic policy, fresh solver, one lap from each validation start 7000-7004 on the nominal car, plus the link start 0 (not used to select) |
| 挑选 Selection | more passing laps first, then the lower mean lap time over the passing laps; ties go to the earlier step. The last checkpoint (100 000) is reported as well |
| 种子 Seeds | 0 and 1 per configuration; the training environment is seeded with the run seed, the pair samplers with seed + 71, + 73, + 83 |

### 3.3 五个配置 / The five configurations

| 运行名 Run name | Actor 输入 Actor input | alpha | 成对权重 Pair weight | 问题 Question |
|---|---|---|---|---|
| `state_fixed_alpha`（主方法 / main method） | 8 inputs (full) | fixed 0.0025 | 10 | state-dependent μ |
| `state_fixed_alpha_no_pair` | 8 inputs | fixed 0.0025 | 0 | effect of pair supervision |
| `state_alpha0` | 8 inputs | 0 | 10 | where μ goes without the entropy term |
| `state_auto_alpha` | 8 inputs | automatic, initial 0.05, target entropy -2 (in the pre-squash coordinate) | 10 | automatic temperature |
| `global_mu_per_lap` | none | fixed 0.0025 | 10 | global retuning only: one μ drawn per lap and held for the whole lap (`install_episode_latch`) |

### 3.4 起点和车辆 / Starts and vehicles

**中文。** 训练和验证只用名义车。下面的测试起点和车辆在看任何结果之前就写进了 `formal/common/mpcc.py`，
留给后面的评估；它们与开发阶段用过的种子（0、101、102、3000-3029、4000-4029、6000-6059）不重叠。

**English.** Training and validation use only the nominal car. The test starts and vehicles below
were fixed in `formal/common/mpcc.py` before any result was read, for the later evaluations; they
are disjoint from the development seeds (0, 101, 102, 3000-3029, 4000-4029, 6000-6059).

| 项目 Item | 设置 Setting |
|---|---|
| 验证起点 Validation starts | 7000-7004 (5), selection only |
| 名义测试起点 Nominal test starts | 8000-8059 (60), reports of the selected policies |
| 验证车辆 Validation vehicles | nominal + 8 vehicles with Cm1, Cr0, Cr2 scales drawn once from U[0.95, 1.05] (seed 20261005), starts 7000-7004 |
| 测试车辆 Test vehicles | 31: nominal; each of Cm1, Cr0, Cr2 alone at 0.90, 0.92, 0.95, 0.97, 1.03, 1.05, 1.08, 1.10 (24); (0.95, 1.05, 1.05), (1.05, 0.95, 0.95), (0.92, 1.08, 1.08), (1.08, 0.92, 0.92), (0.95, 1.05, 0.95), (1.05, 0.95, 1.05); starts 9000-9009, per-vehicle best constant chosen on 9000-9004 and reported on 9005-9009 |

### 3.5 运行 / Runs

**中文。** 每个运行用 `formal/launch.sh` 启动为 systemd 任务（内存上限 8 GB）：
`bash formal/mpcc_nominal_training/launch_runs.sh 0 <config>`。每个配置的 seed 1 由
`chain_next_seed.sh` 在 seed 0 的 manifest 写成 `finished` 后自动启动（单元 `exp-chain-<config>-seed1`），
所以同一配置的两个种子不会同时跑。两台机器都开着 `gce-autostop`，最后一个任务结束 20 分钟后自动关机。

**English.** Each run is a systemd job started through `formal/launch.sh` with an 8 GB memory cap:
`bash formal/mpcc_nominal_training/launch_runs.sh 0 <config>`. Each configuration's seed-1 run is
started by `chain_next_seed.sh` as soon as the seed-0 manifest says `finished` (unit
`exp-chain-<config>-seed1`), so the two seeds of one configuration never run at the same time.
Both machines run `gce-autostop` and shut down 20 minutes after their last job.

| 运行 Run | 用途 Role | 机器 Machine | 代码 Code | 批量线程 Batch threads | 步数 Steps | 开始 Start (UTC) | 墙钟 Wall | 状态 Status |
|---|---|---|---|---|---|---|---|---|
| `state_fixed_alpha_seed0` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-04 23:49 | 27 867 s (7.74 h, 0.279 s/step) | finished 2026-10-05 07:34 |
| `state_fixed_alpha_no_pair_seed0` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-04 23:49 | 24 379 s (6.77 h, 0.244 s/step) | finished 06:36 |
| `state_alpha0_seed0` | **formal** | thesis-vm2 8 cores | `f59a0ed` | 8 | 100 000 | 2026-10-04 23:54 | 19 781 s (5.49 h, 0.198 s/step) | finished 05:24 |
| `state_auto_alpha_seed0` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-04 23:49 | 29 496 s (8.19 h, 0.295 s/step) | finished 08:01 |
| `global_mu_per_lap_seed0` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-04 23:49 | 31 265 s (8.68 h, 0.313 s/step) | finished 08:30 |
| `state_fixed_alpha_no_pair_seed1` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-05 06:37 | 24 349 s (6.76 h, 0.243 s/step) | finished 13:22 |
| `state_fixed_alpha_seed1` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-05 07:35 | 27 372 s (7.60 h, 0.274 s/step) | finished 15:11 |
| `state_auto_alpha_seed1` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-05 08:02 | 29 172 s (8.10 h, 0.292 s/step) | finished 16:08 |
| `global_mu_per_lap_seed1` | **formal** | thesis-vm 16 cores | `f59a0ed` | 4 | 100 000 | 2026-10-05 08:31 | 31 461 s (8.74 h, 0.315 s/step) | finished 17:15 |
| `state_alpha0_seed1` | **formal** | thesis-vm2 8 cores | `f59a0ed` | 8 | 100 000 | 2026-10-05 05:25 | 18 347 s (5.10 h, 0.183 s/step) | finished 10:30 |
| `smoke_auto` | pre-launch check, not formal | laptop | `2b7c85c` + uncommitted diff (`ALLOW_DIRTY`) | 4 | 1 000, validation every 500 | 2026-10-04 23:35 | 633 s | finished; 0.63 s/step on the laptop |
| `smoke_global` | pre-launch check | laptop | same | 4 | 900 | 2026-10-04 23:39 | 507 s | finished; one μ per episode verified |
| `smoke_alpha0` | pre-launch check | laptop | same | 4 | 760 | 2026-10-04 23:48 | 379 s | finished; entropy gradient exactly 0, no NaN |
| `reconcile.py` | platform check against the development sweep | laptop | `f59a0ed` | 1 | 36 laps (μ 0.10, 0.105, 0.1169, 0.12, 0.125, 0.135 × starts 0, 3000, 3001, 3004, 3005, 3020) | 2026-10-05 | ~3 min | 36/36 bitwise identical (printed to the console only, not saved) |
| SQP limit probe | 50 vs 200 iterations, development sweep laps | laptop | scratch script on `2b7c85c` | 1 | 2 × 50 laps (μ 0.10, 0.115, 0.1169, 0.12, 0.1275 × starts 3000-3009) | 2026-10-05 ~01:30 CEST | — | at 50: 0/50 pass, every lap 3-11 solver failures; at 200: 50/50 bitwise identical to the sweep, 23/50 pass |
| 0.02 s setting probe | rejected platform (0.02 s, N = 50, T = 1 s, 1 substep) | laptop | scratch scripts | 1 | 1 lap per limit + batch timing | 2026-10-05 ~00:30 CEST | — | μ = 0.10: 116 of 446 steps status 2 at 50 iterations (50.8 s per lap), 48 of 441 at 200 (90.5 s); batch-64 forward + backward 2.7-3.6 s with 61-69 % of samples solved |

**中文。** 时间按 manifest 记录（`started_at`、`finished_at`）。seed 1 运行的结束时间按 seed 0 的墙钟估计：
`state_alpha0` 约 10:55，`no_pair` 约 13:25，`state_fixed_alpha` 约 15:20，`state_auto_alpha` 约 16:15，
`global_mu_per_lap` 约 17:10（UTC）。协议改动记录里写的是"49 圈，200 次时 22 圈合格"，保存下来的探测
日志是 50 圈、23 圈合格，以日志为准。

**English.** Times are from the manifests (`started_at`, `finished_at`). Expected end of the seed-1
runs, from the seed-0 wall times: `state_alpha0` about 10:55, `no_pair` about 13:25,
`state_fixed_alpha` about 15:20, `state_auto_alpha` about 16:15, `global_mu_per_lap` about 17:10
UTC. The protocol's change log says "49 laps, 22 pass at 200"; the saved probe log has 50 laps
with 23 passing, and the log is what this ledger reports.

### 3.6 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 虚拟机输出 VM output | thesis-vm `~/thesis/output/formal/mpcc_nominal_training/<run>/` and `<run>.log` (four configurations); thesis-vm2 same path (`state_alpha0_*`) |
| 取回的 seed 0 Pulled seed-0 runs (2026-10-05 10:20 UTC, 671 MB) | `~/thesis/gce_results/thesis-vm/formal/mpcc_nominal_training/<run>/` and `<run>.log`, all five seed-0 runs. `state_alpha0_seed0` comes from thesis-vm2 but is kept here so that the whole experiment is in one folder; each manifest's `host` names the machine. Code stamps: `gce_code_version_thesis-vm.txt`, `gce_code_version_thesis-vm2.txt` in the same folder |
| 每个运行的文件 Files of one run | `manifest.json` (command, config, code stamp, host, wall time, validation summary, `selected_step`), `run_config.json` (all settings incl. pair-data hashes), `config.yaml` (leap-c trainer config), `timing.json`, `val_log.csv`, `validation_<step>.json` (summary, every lap record, link lap, pair hold-out metrics), `validation/<step>_seed<start>.csv` (step-by-step trajectory incl. μ), `train_episode_log.csv`, `train_step_log.csv`, `train_log.csv`, `loss_log.csv` (losses, alpha, entropy, μ statistics, du/dμ, pair metrics), `gradient_log.csv`, `ckpts/` (21 checkpoints) |
| 取回的 seed 1 Pulled seed-1 runs (2026-10-05 16:55-17:19 UTC, about 700 MB) | same folder, all five seed-1 runs (277 files each, file count checked against the VM; `state_alpha0_seed1` from thesis-vm2). Pulled run by run with rsync (same excludes as `gce/pull_results.sh`). Code stamps `gce_code_version_thesis-vm_seed1.txt`, `gce_code_version_thesis-vm2_seed1.txt`, identical to the seed-0 stamps apart from the push time |
| 开训前检查 Pre-launch checks | `~/thesis/output/formal/mpcc_nominal_training/prelaunch_checks/`: `smoke_auto/`, `smoke_global/`, `smoke_alpha0/` (+ `.log`), `mi50.log`, `mi200.log`, `maxiter_probe.py` (SQP limit probe), `status_probe.py`, `status50.log`, `status200.log`, `timing_probe.py`, `timing_probe.log` (0.02 s probe), `latch_test.py`; copied on 2026-10-05 from the launching session's temporary folder |
| 提交的最终文件 Committed final files | none yet (`results/mpcc_nominal_training/` once the results are final) |
| 论文 Thesis | not yet in the thesis |
| 分析 Analysis | no analysis script yet; the numbers below come from `manifest.json` → `results.validations` and `validation_<step>.json` |

### 3.7 主要结果 / Headline results (seed 0, 5 validation starts, nominal car)

**中文。** 第 0 步所有 actor 在所有状态下都输出 μ = 0.10，五个运行的验证结果完全相同（`validation_0.json`
逐字节相同，包括 8 线程的那个）：4/5 合格，平均 7.333 s；起点 7000 有一次求解失败、因而有一次回退，
所以不合格。五个运行的 link 圈都是 7.286471687742593 s，等于开发阶段 μ = 0.10 的固定 μ 圈。

**English.** At step 0 every actor outputs μ = 0.10 everywhere, and the five runs give the same
validation (`validation_0.json` byte-identical, the 8-thread run included): 4/5 pass, mean 7.333 s;
start 7000 has one solver failure and therefore one fallback, so it does not pass. The link lap is
7.286471687742593 s in all five runs, equal to the development fixed-μ lap at μ = 0.10.

| 配置 Configuration | 挑选的步 Selected step: pass, lap [s], mean μ, μ spread p90-p10 | 最后一步 Last (100 000): pass, lap [s], mean μ | 5/5 的检查点 Checkpoints 5/5 | 0/5 的检查点 Checkpoints 0/5 | 训练圈完成 Training episodes completed (all / last 200) |
|---|---|---|---|---|---|
| `state_fixed_alpha` | 25 000: 5/5, 7.109, 0.121, 0.045 | 1/5, 6.708, 0.115 | 2 of 21 | 8 of 21 | 495 / 1152; 54 / 200 |
| `state_fixed_alpha_no_pair` | 85 000: 5/5, 7.344, 0.092, 0.057 | 5/5, 7.436, 0.090 | 17 of 21 | 1 of 21 | 1014 / 1055; 194 / 200 |
| `state_alpha0` | 25 000: 4/5, 6.505, 0.132, 0.050 | 0/5, —, 0.136 | 0 of 21 | 16 of 21 | 178 / 1170; 45 / 200 |
| `state_auto_alpha` | 30 000: 5/5, 6.709, 0.116, 0.019 | 4/5, 7.035, 0.118 | 9 of 21 | 2 of 21 | 714 / 1119; 119 / 200 |
| `global_mu_per_lap` | 90 000: 5/5, 6.890, 0.107, 0 | 5/5, 7.258, 0.107 | 16 of 21 | 0 of 21 | 813 / 1096; 150 / 200 |

**中文。**
- 主方法：第 25 000 步 5/5、7.109 s 之后很不稳定，21 个检查点中有 8 个 0/5，最后一步只有 1/5。训练
  后期最后 200 圈只完成 54 圈。
- 去掉成对监督：μ 在 10 000 步内就压到 box 下沿（此后 63%-93% 的步 μ = 0.08），圈时 7.44-7.52 s，慢但安全
  （17 个检查点 5/5）。它的成对留出集符号一致率一直在 0.11-0.40，低于 0.5，即 critic 给出的 μ 方向
  多数是反的；有成对监督的四个运行在 0.50-0.88。
- 去掉熵项（alpha = 0）：μ 在 5 000 步就顶到 box 上沿 0.14，从第 20 000 步起 77%-96% 的步在上沿，确定性策略在
  16 个检查点 0/5；最后一步 0/5。
- 自动温度：alpha 从 0.05 降到 0.0038；第 30 000 步 5/5、6.709 s，最后一步 4/5、7.035 s。
- 全局 actor：μ 从 0.100 慢慢升到第 55 000 步的 0.109，再回落到 0.107，16 个检查点 5/5；圈时多为 7.23-7.29 s，只有第
  35 000 步（7.067 s）和第 90 000 步（6.890 s，被挑中）例外。
- 圈时是双峰的：μ 几乎相同（0.1074-0.1076）时，单圈要么约 6.79 s，要么约 7.25 s（第 90 000 步四圈
  6.79-6.81 s、一圈 7.26 s；第 80 000 步五圈都是 7.25-7.27 s）。所以只有 5 个起点时，平均圈时和挑选
  结果取决于有几圈落在快的那一峰，检查点之间约 0.4 s 的差别本身不能说明策略更好。比较之前要先在 60 个
  测试起点上评估，并和常数 μ 扫描对照。

**English.**
- Main method: after 5/5 and 7.109 s at step 25 000 it is unstable: 8 of 21 checkpoints pass 0/5
  and the last checkpoint passes 1/5. Of the last 200 training episodes only 54 complete.
- No pair supervision: μ goes to the bottom of the box within 10 000 steps (μ = 0.08 at 63-93 %
  of the steps from then on), laps take 7.44-7.52 s, slow but safe (17 checkpoints 5/5). Its pair hold-out sign
  agreement stays at 0.11-0.40, below 0.5, so the critic's μ direction is mostly wrong; the four
  runs with pair supervision are at 0.50-0.88.
- No entropy term (alpha = 0): μ reaches the top of the box, 0.14, by step 5 000 and sits there at
  77-96 % of the steps from step 20 000 on; the deterministic policy passes 0/5 at 16 checkpoints,
  including the last.
- Automatic temperature: alpha falls from 0.05 to 0.0038; 5/5 and 6.709 s at step 30 000, 4/5 and
  7.035 s at the last checkpoint.
- Global actor: μ rises slowly from 0.100 to 0.109 at step 55 000 and drifts back to 0.107; 16
  checkpoints pass 5/5; laps mostly take 7.23-7.29 s, except at steps 35 000 (7.067 s) and 90 000 (6.890 s, selected).
- Lap times are bimodal: at almost the same μ (0.1074-0.1076) a single lap takes either about
  6.79 s or about 7.25 s (step 90 000: four laps 6.79-6.81 s and one 7.26 s; step 80 000: all five
  7.25-7.27 s). With 5 starts the mean lap time and the selection therefore depend on how many laps
  land in the fast mode, and a difference of about 0.4 s between checkpoints does not by itself
  show a better policy. Before any comparison the checkpoints need the 60 test starts and the
  fixed-μ sweep.

### 3.7b 主要结果 / Headline results (seed 1, 5 validation starts, nominal car)

同一挑选规则（先合格数，后合格圈平均圈时，平局取较早的步），列的含义同上表。/ Same selection rule
(most passes, then the mean lap of the passing laps, ties to the earlier step); columns as above.

| 配置 Configuration | 挑选的步 Selected step: pass, lap [s], mean μ, μ spread p90-p10 | 最后一步 Last (100 000): pass, lap [s], mean μ | 5/5 的检查点 Checkpoints 5/5 | 0/5 的检查点 Checkpoints 0/5 | 训练圈完成 Training episodes completed (all / last 200) |
|---|---|---|---|---|---|
| `state_fixed_alpha` | 75 000: 5/5, 6.748, 0.114, 0.058 | 4/5, 7.127, 0.121 | 4 of 21 | 9 of 21 | 545 / 1155; 64 / 200 |
| `state_fixed_alpha_no_pair` | 90 000: 5/5, 7.413, 0.091, 0.057 | 5/5, 7.449, 0.092 | 15 of 21 | 1 of 21 | 975 / 1065; 157 / 200 |
| `state_alpha0` | 45 000: 5/5, 6.998, 0.124, 0.060 | 5/5, 7.047, 0.122 | 2 of 21 | 11 of 21 | 229 / 1216; 45 / 200 |
| `state_auto_alpha` | 25 000: 5/5, 7.142, 0.115, 0.020 | 0/5, —, 0.109 | 6 of 21 | 3 of 21 | 648 / 1134; 81 / 200 |
| `global_mu_per_lap` | 90 000: 5/5, 6.710, 0.117, 0 | 3/5, 6.702, 0.117 | 10 of 21 | 2 of 21 | 800 / 1104; 139 / 200 |

**中文。**
- 主方法：和 seed 0 一样不稳定，合格数在 0/5 和 5/5 之间来回跳；后期 μ 升到 0.114-0.122，合格的圈更快
  （6.6-6.75 s），但失败的检查点更多。挑选的步和 seed 0 不同（75 000 对 25 000），圈时差 0.36 s。
- 去掉成对监督：和 seed 0 相同，μ 先压到下沿附近（第 5 000-25 000 步 0.081-0.084），后期回到 0.09；
  成对留出集符号一致率 0.10-0.51，多数低于 0.5。
- 去掉熵项：第 5 000 步顶到上沿 0.140（0/5），但没有停在上沿，之后在 0.112-0.130 之间，11 个检查点 0/5，
  只有第 45 000 步和最后一步 5/5。seed 0 是一直停在上沿附近、21 个检查点里 0 个 5/5，两个 seed 的走法不同。
- 自动温度：多数检查点在慢的一峰（约 7.15 s），没有一个 5/5 的检查点快于 7.14 s（seed 0 挑出的是 6.709 s）；最后一步 0/5。
- 全局 actor：μ 从 0.100 单调升到 0.117；超过约 0.113 后（第 60 000-80 000 步）合格数下降，第 85 000-95 000
  步又是 5/5、约 6.71-6.80 s。0.117 接近开发阶段常数前沿上的 0.1169（30 个起点 25/30、6.73 s）。
- 两个 seed 挑出的检查点在同一配置内相差 0.07-0.49 s（0.49 s 是去掉熵项，它的 seed 0 只有 4/5），这和上面说的双峰圈时一致，5 个起点不足以比较配置。

**English.**
- Main method: as unstable as seed 0, the pass count jumps between 0/5 and 5/5; late in training μ
  rises to 0.114-0.122, passing laps get faster (6.6-6.75 s) but more checkpoints fail. The selected
  step differs from seed 0 (75 000 vs 25 000) and so does the lap, by 0.36 s.
- No pair supervision: as in seed 0, μ is pushed towards the bottom of the box (0.081-0.084 at steps
  5 000-25 000) and later comes back to about 0.09; pair hold-out sign agreement 0.10-0.51, mostly
  below 0.5.
- No entropy term: μ hits the top of the box, 0.140, at step 5 000 (0/5) but does not stay there; it
  moves between 0.112 and 0.130 afterwards, 11 checkpoints pass 0/5 and only step 45 000 and the last
  step pass 5/5. Seed 0 stayed near the top with no 5/5 checkpoint, so the two seeds behave differently.
- Automatic temperature: most checkpoints sit in the slow mode (about 7.15 s); no 5/5 checkpoint is
  faster than 7.14 s (seed 0 selected 6.709 s); the last checkpoint passes 0/5.
- Global actor: μ rises monotonically from 0.100 to 0.117; above about 0.113 (steps 60 000-80 000) the
  pass count drops, and steps 85 000-95 000 are 5/5 again at about 6.71-6.80 s. 0.117 is close to the
  development fixed-μ frontier point 0.1169 (25/30 starts, 6.73 s).
- Within one configuration the two seeds' selected checkpoints differ by 0.07-0.49 s (0.49 s is the no-entropy run, whose seed 0 passes only 4/5), consistent with
  the bimodal lap times above; 5 starts cannot rank the configurations.

### 3.8 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-05 | **Platform = development setting** (0.1 s control step, N = 20, T = 2 s, 5 substeps) instead of 0.02 s, N = 50, T = 1 s (Shuyan) | at 0.02 s 26-30 % of the steps hit the 50-iteration limit and a lap took 46-49 s of one core; every μ-specific setting (box, initial value, pair data, gamma, actor release) was measured at the development setting |
| 2026-10-05 | **SQP iteration limit 200** instead of 50 (Claude, before any formal run; Shuyan to confirm) | at 50 every development lap has 3-11 unconverged solves, each triggers the fallback, 0/50 laps pass; at 200 all 50 laps are bitwise identical to the development sweep |
| 2026-10-05 | **Sizes restored** to 9 validation vehicles × 5 starts, 31 test vehicles × 10 starts, 60 nominal test starts (Shuyan) | a lap costs about 3 s, so starts and vehicles are cheap here (the NMPC sweeps keep their reduced sizes) |
| 2026-10-05 | Five configurations: global actor (one μ per lap) and automatic alpha added, alpha = 0 run kept (Shuyan) | — |
| 2026-10-05 | Seeds 0 and 1; seed 1 chained after seed 0 per configuration | quota of 24 T2D cores fits 6 runs at 4 threads |
| 2026-10-05 | lr_pi = 1e-4 (not in Shuyan's list) | value of the development runs and of the thesis platform table |
| 2026-10-05 | `thesis-vm2` created for `state_alpha0` (8 batch threads) | thesis-vm (16 cores) takes four runs at 4 threads |
| 2026-10-05 | Pulled `state_alpha0_seed0` from thesis-vm2 stored under `gce_results/thesis-vm/` | one folder per experiment (Shuyan's pull request of 2026-10-05) |
| 2026-10-05 | All seed-1 runs pulled into the same folder, then thesis-vm and thesis-vm2 stopped (17:19 UTC) | Shuyan: pull every seed 1 once the last one finishes, then stop both VMs |

### 3.9 未决事项 / Open items

- ~~Shuyan 确认 SQP 迭代上限 200 / Shuyan to confirm the SQP iteration limit of 200.~~ Shuyan 已确认
  （2026-10-06）/ confirmed by Shuyan on 2026-10-06.
- 在 0.12 m 规则下重新评估这 10 个运行，见 §5 的 E3 / re-evaluation of these 10 runs under the 0.12 m
  rule is E3 of §5.
- ~~seed 1 跑完后取回并补全本节运行表和结果 / pull the seed-1 runs when they finish and complete the run
  table and results above.~~ Done 2026-10-05 17:20 UTC.
- 挑选的和最后的检查点在 60 个名义测试起点上评估；常数 μ 扫描（`fixed_mu_sweep`）和手工调度
  （`hand_schedule`）作为对照 / evaluate the selected and last checkpoints on the 60 nominal test
  starts; run the fixed-μ sweep (`fixed_mu_sweep`) and the hand schedule (`hand_schedule`) as
  references.
- 每小时同步到 Cloud Storage 没有设置（虚拟机服务账号的存储权限只读，扩大权限需要 Shuyan 操作）；
  结果只在虚拟机磁盘上，直到取回 / hourly Cloud Storage sync is not set up (the VM service account
  has read-only storage scope; widening it needs Shuyan); results exist only on the VM disks until
  pulled.
- 论文中的位置未定 / thesis section not decided.

---

## 4. leap-c 原版赛车 SAC-FOP / leap-c's original race-car SAC-FOP example (`formal/leapc_race_car_original/`)

**目的。** 原封不动地跑一遍 leap-c PR #295 自带的赛车例子（14 个可学的 MPC 代价权重、失配车、原设置、
完整 500 000 步），看这个原版例子到底能不能学出点东西。它不是论文方法的一部分，而是一个基准：如果连原版
都学不出来，论文里“学到的收益很小”就不能只归因于我们的改动（Shuyan，2026-10-05）。

**Purpose.** Run leap-c PR #295's own race-car example exactly as published (14 learnable MPC
cost weights, mismatched car, original settings, the full 500 000 steps) and see whether the
original example learns anything at all. It is not part of the thesis method but a reference:
if the original example does not learn either, the small learned gains in the thesis cannot be
put down to our changes alone (Shuyan, 2026-10-05).

**状态 Status (2026-10-06 01:14 UTC).** `seed0` 在第 ~26 500 步（5 小时 22 分）按 Shuyan 的决定停止，结果已取回笔记本，thesis-vm3 已关机。验证圈没有变快（第 15 000 步起 6.76 s，默认 6.74 s），Q_s 均值往变慢的方向漂移，α 失控增长（每 ~8000 步翻倍）。/ `seed0` was stopped at step ~26 500 (5 h 22 min) by Shuyan's decision; results pulled to the laptop, thesis-vm3 powered off. The validation lap did not get faster (6.76 s from step 15 000, default 6.74 s), the mean Q_s drifted towards slower, and alpha grew without bound (doubling every ~8000 steps).

**代码 Code.** `formal/leapc_race_car_original/train.py`. It builds the configuration with the
original `scripts/race_car/run_sac_fop.py` (`create_cfg` plus that script's CLI defaults for
`--seed SEED --with-val`) and uses its `RaceCarSacFopTrainer`; all 69 configuration fields equal
the original's except `ckpt_modus` (checked 2026-10-05). The race-car files differ from PR #295
only by the #301 API port in `planner.py` and add-ons that are off by default
(`q0_only` interface, `nlp_solver_max_iter` default 200 = PR value, `progress_forward_only=False`,
curvature preview off; the env's observation bounds are finite now, which the identity extractor
never reads), plus the leap-c changes `logger.py` (`extrasaction="ignore"`), `trainer.py`
(per-episode mean in validation stats) and `sac_fop.py` (`critic_extractor_name`, default = actor's).

### 4.1 设置 / Settings (= PR #295 `run_sac_fop.py --seed 0 --with-val`)

| 参数 Parameter | 设置 Setting |
|---|---|
| 控制器 Controller | `race_car`: Frenet tracking NMPC (acados `race_cars` example), states s, n, alpha, v, D, delta; inputs dD, ddelta; N = 50, T = 1.0 s; ERK4 discrete dynamics, 3 substeps; NONLINEAR_LS cost (Gauss-Newton) tracking a moving arc-length reference s_ref = s0 + 3 m · j/N |
| 求解器 Solver | full SQP, at most 200 iterations, tol 1e-4, PARTIAL_CONDENSING_HPIPM, `qp_solver_ric_alg` 1; batch solver for the updates |
| 可学参数 Learnable parameters | 14, one value for the whole horizon: `q_diag_sqrt` (6), `r_diag_sqrt` (2), `q_e_diag_sqrt` (6); defaults = acados example Q = diag(1e-1, 1e-8, 1e-8, 1e-8, 1e-3, 5e-3), R = diag(1e-3, 5e-3), Qe = diag(5, 10, 1e-8, 1e-8, 5e-3, 2e-3) (square roots, scaled by N/T); box = default × [0.9, 1.1] |
| 被控对象 Plant | same bicycle model with Cm1 × 0.85 (motor 15 % weaker), Cr0 × 1.30, Cr2 × 1.30 (rolling resistance +30 %); lateral parameters unchanged; the MPC keeps the nominal model |
| 环境 Environment | dt 0.02 s, fixed start s = -2 m (no jitter), episode ends on lap completion (s > 8.71 m), \|n\| > n_max + 0.05 m (off track) or 4000 steps |
| 奖励 Reward | `progress` preset: reward = arc-length progress s_new - s_prev per step; no time, bonus, violation, lateral or slip term (all weights 0) |
| 算法 Algorithm | SAC-FOP, variant `fop`: parameter noise, no entropy correction, non-residual actor (`HierachicalMPCActor`, squashed Gaussian over the 14 parameters), identity extractor on the 6-dim state, entropy reward bonus on, entropy normalised by 14/2 |
| 步数 Steps | 500 000 environment steps (10 000 s of driving), `train_start` 5 000, one update every 4 steps |
| SAC | batch 256, buffer 1 000 000, gamma 0.995, tau 0.005 (every step), 2 critics on (state, action), lr_q = lr_pi = lr_alpha = 3e-4, initial alpha 0.05, automatic alpha with target entropy -2; batches drop samples whose MPC solve failed |
| 网络 Networks | critic and actor MLP 3 × 256, ReLU, orthogonal init |
| 验证 Validation | step 0 and every 25 000 steps (original; **the formal run `seed0` uses every 5000 steps**, see change log): 3 deterministic laps on the mismatched car, 1 rendered to mp4; score = mean undiscounted return (≈ 10.7 for every completed lap, so lap time is read from the episode length, not the score) |
| 日志 Logging | every 1 000 steps, smoothing window 10 000 steps; CSV + TensorBoard |
| 检查点 Checkpoints | `ckpt_modus = "all"` (original with `--with-val`: `"best"`): `pi`, `q`, `q_target`, `log_alpha`, `optimizers`, `trainer_state` at every validation after step 0; no replay buffer |
| 设备 Device | CPU, float32, `OMP_NUM_THREADS=1` (torch 1 thread); batch solver one thread per vCPU (speed only) |
| 种子 Seed | 0 |

### 4.2 运行 / Runs

| 运行 Run | 机器 Machine | 代码 Code | 开始 Start (UTC) | 墙钟 Wall [s] | 状态 Status | 结果 Result |
|---|---|---|---|---|---|---|
| `bench_threads` (scratch, `thesis-vm3` c2d-highcpu-16) | thesis-vm3 | uncommitted wrapper | 2026-10-05 16:03-16:30 | — | finished | train_start lowered to 300, 8-12 updates each: seconds per update (batch 256) static schedule 12.9 / 8.1 / 6.9 at 4 / 8 / 16 threads; dynamic schedule 5.9 / 5.4 at 8 / 16 threads; env step 12-14 ms. Profile at 8 threads: 4 batch solves per update (actor on o, on o', each with a retry) of ~1.2-2.3 s, ~8-12 CPU-s each, 20-38 of 256 problems at the 200-iteration cap; backward solves < 0.1 s |
| `smoke_formal` (scratch, `~/smoke_formal`) | thesis-vm3 (c2d-highcpu-16) | `9ec69a6` (VM stamp clean) | 2026-10-05 16:27 | 144 | finished | 400 steps, 16 threads, dynamic schedule; step-0 validation 10.715929934420695, 337 steps, 3/3 completed, video rendered (laptop: 10.716600345056678, same length: platform rounding) |
| `seed0_val25k_stopped` | thesis-vm3 (c2d-highcpu-32, 62 GB) | `9ec69a6` (VM stamp clean, pushed 16:19 UTC) | 2026-10-05 17:31:37 | — | stopped 2026-10-05 19:52 UTC at step ~13 730 (manifest says `running`) | job `exp-formal-leapc_race_car_original-seed0`, MemoryMax 56G, `--threads 32`, pragma `schedule(dynamic)`; gce-autostop IDLE_MIN 20. Measured: steps 4999 → 5999 (first 250 updates) in 862 s = 3.4 s per update, 0.86 s per step; training laps 337 steps ≈ 4.8 min; first loss row (step 5999): masked samples 20 %, alpha 0.052. Stopped and restarted from step 0 with validation every 5000 steps (Shuyan); dir renamed from `seed0`. Training laps 0-13 730: 41 laps, 98 % completed, mean 6.76 s, best 6.72 s (step-0 validation 6.74 s) |
| `seed0` | thesis-vm3 (c2d-highcpu-32, 62 GB) | `91f5683` (VM stamp clean, pushed 19:51 UTC) | 2026-10-05 19:52 | 19 318 (to the stop) | **stopped 2026-10-06 01:13:58 UTC at step ~26 500 by Shuyan** (manifest says `running`: systemctl stop kills before the final write) | `--threads 32 --val-freq 5000`, otherwise as above; job `exp-formal-leapc_race_car_original-seed0`, MemoryMax 56G; ETA ≈ 2026-10-10 evening UTC (0.86 s/step plus ~100 validations). Interim (pulled 21:17 UTC): validation 0 and 5000: 337 steps (6.74 s), 3/3; **10 000: 0/3, all three laps leave the track at s = 4.49 m (\|n\| = 0.180) after 214 steps**. Actor at 10 000: 12 weights within ±0.5 % of default, Q_s sqrt ratio 0.945-1.076 along the lap (Q0 0.089-0.116) and R_dD 0.932-1.058, anti-correlated (more aggressive together); the lap matches the step-5000 lap to s = 4.0 m and diverges in the next corner. Training laps (noisy policy) still all complete, 6.72-6.88 s. alpha 0.0520/0.0541/0.0563/0.0588 at 5999-8999, identical to `seed0_val25k_stopped` (validation frequency does not change training). Final (validations every 5000 to 25 000): laps 6.74 / 6.74 / crash / 6.76 / 6.76 / 6.76 s; deterministic Q0 along the lap 0.083-0.111 at 25 000, lap mean 0.102 → 0.098 → 0.099 → 0.095 (10k-25k, i.e. towards slower); R_dD 0.94-1.09; other 12 weights within 1.2 % of default; alpha 0.052 → 0.222 (step 25 999), q −0.96 → −26.3, entropy −11.73 throughout (ceiling −11.69, target −2), masked samples 20 %; 68 training laps, 66 completed (mean 6.76 s), 1 off-track at step 3 923 (before updates), 1 timeout of 4000 steps at step 24 833 |
| `smoke_local` (scratch) | laptop | uncommitted wrapper, `ALLOW_DIRTY=1` | 2026-10-05 15:56 | 168 | finished | 400 steps, no update; step-0 validation 10.716600345056678, 337 steps (6.74 s lap), 3/3 laps completed, video rendered |

### 4.3 结果在哪里 / Where the results are

| 项目 Item | 位置 Location |
|---|---|
| 虚拟机 VM | `~/thesis/output/formal/leapc_race_car_original/seed0/` and `seed0.log` |
| 取回 Pulled | `~/thesis/gce_results/thesis-vm3/formal/leapc_race_car_original/{seed0,seed0_val25k_stopped}/` + `.log`, pulled 2026-10-06 01:15 UTC, file lists identical to the VM; `progress.png` and the summary table from `python -m formal.leapc_race_car_original.progress <run dir>`; VM stamp copied as `gce_code_version_thesis-vm3.txt` |
| 看进度 Progress | `bash formal/leapc_race_car_original/watch.sh` (pulls, prints per validation lap time / completed laps / training-lap summary / weights the actor moved, writes `progress.png`) |
| 学没学到 What to read | `val_log.csv` column `length` (lap = length × 0.02 s) and `terminated`; `val_policy_log.csv` / `val_log_step*.npz` for the 14 parameters the actor outputs; `train_episode_log.csv` per training lap; `loss_log.csv` for q/pi loss, alpha, `masked_samples_perc` |

### 4.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-05 | `ckpt_modus "all"` and no buffer checkpoint instead of `"best"` with buffer | every validation's policy kept; a 500 000-transition buffer (≈ 23 KB of solver iterate per transition) would write GBs per save; training unchanged |
| 2026-10-05 | batch solver threads = vCPUs instead of leap-c's 4 | Shuyan wants the run as fast as possible; each MPC in a batch is solved independently, so threads change only speed |
| 2026-10-05 | **validation every 5000 steps** instead of 25 000 (`--val-freq 5000`, commit `91f5683`); first run stopped at step ~13 730 and restarted from 0 (Shuyan) | Shuyan wants to watch progress and decide whether to train the full 500 000 steps. There is no true resume (no buffer on disk), so the run restarted; validation uses its own env and the deterministic policy, so it does not change training. Costs ~100 validations of ~1 min |
| 2026-10-05 | on `thesis-vm3` only: acados template `acados_solver.in.c` line 3052, batch-solve loop `#pragma omp parallel for` → `#pragma omp parallel for schedule(dynamic)` (original saved as `~/acados_solver.in.c.orig` on the VM; laptop acados untouched); recorded per run in `manifest.json` → `config.acados_batch_solve_pragma` | 12-15 % of every 256-problem batch hit the 200-iteration SQP cap (~0.3 s each, the rest ~6 iterations), and the leap-c retry fails again on almost all of them; with fixed chunks per thread the thread holding most hard problems sets the wall time. Dynamic: update 7.8 → 5.9 s at 8 threads; actor + critic weights after 8 updates bitwise identical (sha256 prefix `c60352a42eddc81f` both ways) |

---

## 5. MPCC 0.12 m 余量下的 μ 学习 / MPCC progress-weight learning under a 0.12 m margin (`formal/mpcc_margin_schedule/`)

**目的。** 在同一条赛道、名义车、同样 0.12 m 横向余量下，看 SAC-FOP 能否让 MPCC 比它自己的最好常数 μ
更快。主方法是“调度骨架 + 网络修正”：骨架每圈学一个“直道 μ”和一个“弯道 μ”，一圈内按固定的曲率规则
切换；一个小网络（10 个输入）在此基础上每步输出 ±0.01 以内的修正。

**Purpose.** On the one track and the nominal car, at the same 0.12 m lateral margin, find out
whether SAC-FOP makes the MPCC faster than its own best constant μ. Main method: a schedule backbone plus
a network residual. The backbone learns one μ for straights and one for corners per lap and
switches between them by a fixed curvature rule; a small network (10 inputs) adds a correction
within ±0.01 at every step.

**状态 Status.** 见 §5.3 末尾 / see the end of §5.3.

**协议 Protocol.** `formal/mpcc_margin_schedule/PROTOCOL.md`（全部配置以它为准 / all settings are
defined there）。

**Shuyan 的决定 Decisions (2026-10-06).**

| 项目 Item | 决定 Decision |
|---|---|
| 合格规则 Admissibility | 主规则 `pass_012`（每个子步 \|n\| ≤ 0.12 m），0.17 m 同时报告；MPCC 不加硬约束 / primary `pass_012` (\|n\| <= 0.12 m at every substep), 0.17 m reported too; no hard \|n\| constraint in the MPCC |
| 验证起点 Validation starts | 7000-7019（20 个），原来是 5 个 / 7000-7019 (20), was 5 |
| 实验 Experiments | E1 常数扫描、E2 手工调度、E3 已有 10 个运行重评、E4 成对数据和离线门槛、E5a 骨架 + 网络修正加成对监督、E5b 同上无成对监督（新增）、E6 网络 actor、E7 测试评估（每个 E5 策略另测关掉修正的版本）/ E1 constant sweep, E2 hand schedules, E3 re-evaluation of the 10 nominal runs, E4 pair data and offline gates, E5a backbone + network residual with pair loss, E5b without pair loss (added), E6 network actor, E7 test evaluation (every E5 policy also with the residual switched off) |
| seed | 需要 seed 的地方都是 0、1 / 0 and 1 wherever seeds apply |
| 取值范围 Boxes | E5 [0.105, 0.145]，E6 [0.11, 0.14] |
| E5 网络修正 E5 residual | 修正范围 ±0.01，网络学习率 1e-4，10 个输入（n、航向误差、v、5 个曲率、本圈的 μ直 和 μ弯）/ residual within ±0.01, network lr 1e-4, 10 inputs (n, heading error, v, 5 curvatures, the lap's μ_s and μ_c) |
| E5 学习率和熵 E5 lr and entropy | 骨架学习率 3e-4，目标熵每维 -2（3 维共 -6）/ backbone lr 3e-4, target entropy -2 per dimension (3 dimensions, -6 in total) |
| E4 门槛 E4 gate | 留出成对数据平衡符号准确率 ≥ 0.65 / balanced sign accuracy >= 0.65 on hold-out pairs |
| SQP 上限 SQP limit | 200 |
| 机器 Machines | 正式运行都在 GCE 虚拟机上，笔记本只做冒烟测试。六个训练运行如果能同时开跑、之后也不需要再单独跑，就用镜像建一台 8 核虚拟机，16 + 8 核同时跑六个；否则不建，只用 16 核的 thesis-vm 每次跑 4 个 / all formal runs on the GCE VM, laptop for smoke tests only. If the six training runs can start together and no further run is needed, an 8-core VM is created from the image and the six run at once on 16 + 8 cores; otherwise no new VM, thesis-vm (16 cores) runs 4 at a time |
| 暂缓 Deferred | 换车测试、换赛道检验 / test vehicles, other tracks |

**未决 Open.** 几个 seed 满足才算正向，由 Shuyan 跑完后决定；如果一个满足、一个不满足，可能再跑 seed 2。
/ How many seeds must meet the rule is decided by Shuyan after the runs; if one meets it and one
does not, seed 2 may be run.

### 5.1 代码和开跑前检查 / Code and pre-launch checks (2026-10-06)

**中文。** 代码在 `formal/mpcc_margin_schedule/`：`margin.py`（合格规则、20 个验证起点、调度规则、观测包装器、
单圈）、`jobs.py`（分片任务）、`sweep.py`（E1/E2）、`reeval.py`（E3）、`pairs.py`（E4a/E4b）、`gate.py`
（E4 门槛）、`actor.py`（E5 骨架 + 网络修正）、`train.py`（E5a/E5b/E6）、`evaluate.py`（E7）、`launch.sh`。
exp12 加了三处向后兼容的接口（默认行为不变）：`ExpTaskWrapper.hard_n_max`、训练器的
`current_state_pi_kwargs` 和 `actor_critic_obs()`、`PairDataset` 的 `obs_hi`/`obs_dims`。

**English.** Code in `formal/mpcc_margin_schedule/`: `margin.py` (pass rules, 20 validation starts,
schedule rule, observation wrapper, one lap), `jobs.py` (sharded jobs), `sweep.py` (E1/E2), `reeval.py`
(E3), `pairs.py` (E4a/E4b), `gate.py` (E4 gates), `actor.py` (E5 backbone + residual), `train.py`
(E5a/E5b/E6), `evaluate.py` (E7), `launch.sh`. Three backward-compatible hooks in exp12 (defaults keep the
old behaviour): `ExpTaskWrapper.hard_n_max`, the trainer's `current_state_pi_kwargs` and
`actor_critic_obs()`, and `obs_hi`/`obs_dims` in `PairDataset`.

| 检查 Check | 机器 Machine | 结果 Result |
|---|---|---|
| `sweep --stage reconcile`：常数 0.10、0.1169、0.125 × 开发起点 3000、3001、3004，手工调度 (0.135, 0.115) × 6000、6001 / constants and hand schedule on development starts | laptop | 11/11 bitwise identical to the development laps (with the exp12 hooks in place) |
| E5a 冒烟 smoke (900 steps, `ALLOW_DIRTY`, scratch output) | laptop | step-0 validation = constant 0.125 exactly (20/20 `pass_012`, 7.073 s, within-lap spread 0); actor and alpha updates from step 700 without error; 0.60 s/step |
| E6 冒烟 smoke (800 steps) | laptop | step 0 = constant 0.125 (20/20, 7.073 s); 0.59 s/step |
| E5b 起动检查 start check (300 steps) | laptop | finished; validations at steps 0 and 300 = constant 0.125 (20/20, 7.073 s; no actor update before step 700) |
| 汇总代码 Aggregation code (sweep, E3 select/aggregate, pairs, E7 plan/aggregate) | laptop | run on synthetic records of the full job lists; the E7 worker drove one lap of every policy kind from the smoke checkpoints |
| E3 与名义训练验证圈对照 / E3 against the nominal validation laps | laptop | global actor bitwise identical; a state actor differs by 6e-9 s (its MLP ran on the VM's AMD CPU in training, on the laptop's Intel CPU here), so E3 is compared only on the VM |

E3 用每个运行 20 个检查点（5 000-100 000 步）：名义训练没有存第 0 步的检查点，第 0 步的 actor 就是 E1 里的常数
0.10。/ E3 uses 20 checkpoints per run (steps 5 000-100 000): the nominal runs saved no step-0 checkpoint, and
the step-0 actor is the constant 0.10 of E1.

### 5.2 运行 / Runs

代码 Code: `f31752f`（分支 branch `formal-mpcc-margin-schedule`），2026-10-06 05:47 CEST 推送到 thesis-vm / pushed
to thesis-vm; 推送后在虚拟机上重做对账，11/11 逐位相同 / reconcile repeated on the VM after the push, 11/11
bitwise identical. 每个分片是一个正式运行，有自己的 manifest / every shard is one formal run with its own
manifest. 输出 Output: thesis-vm `~/thesis/output/formal/mpcc_margin_schedule/<stage>_shardIIofNN/`.

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `sweep` | E1 42 constants + E2 2 hand schedules × (20 val + 60 test) = 3520 laps | thesis-vm (16 cores) | 6 | 2026-10-06 03:49 | finished |
| `e3val` | E3 200 checkpoints × 20 val starts = 4000 laps | thesis-vm | 6 | 2026-10-06 03:49 | finished; the 1000 laps on starts 7000-7004 are bitwise identical to the nominal training's own validation laps |
| `pairs_a` (2 shards) | E4a 1200 seeds (10000-11199) | thesis-vm | 2 | 2026-10-06 03:49 | **stopped** ~04:02 after 110 pairs (a and b together): every new `Fallback` compiled its solver at the first failure of each lap and branch (20-40 s each); moved to `stopped_2026-10-06_pairs_fallback_recompile/`, not used |
| `pairs_b` (2 shards) | E4b 1200 seeds (12000-13199) | thesis-vm | 2 | 2026-10-06 03:49 | **stopped**, as above |
| `pairs_a` | E4a 1200 seeds, code `8ac69c0` (`f4e7f55` + LEDGER: one fallback per collector; records unchanged, checked on 2 seeds) | thesis-vm | 5 | 2026-10-06 03:58 | finished |
| `pairs_b` | E4b 1200 seeds, code `f4e7f55` | thesis-vm | 5 | 2026-10-06 03:58 | finished |
| `e4_gate` (first try) | E4 gates | thesis-vm | 1 | 2026-10-06 ~04:42 | **failed** at once: the pair data was missing because the aggregation step had read the shards' `.log` files as shard folders (`jobs.load_stage` glob); moved to `stopped_2026-10-06_gate_no_pair_data/`; fixed in the next commit |
| `e4_gate` | E4 gates, code `f6f9068` | thesis-vm | 1 | 2026-10-06 04:44 | finished: **G-a 0.530 FAIL** (pos 0.494, neg 0.567; train accuracy rose to ~0.70, hold-out stayed 0.43-0.55), G-b5 0.721 pass, G-b6 0.738 pass |
| `e3test` | E3 30 selected/last/original checkpoints × 60 test starts = 1800 laps, code `f6f9068` | thesis-vm | 16 | 2026-10-06 04:45 | finished |
| `e5b_seed0`, `e5b_seed1`, `e6_seed0`, `e6_seed1` | training, code `f6f9068`, 4 batch threads each | thesis-vm | — | 2026-10-06 ~04:58 | finished 12:55-13:35; wall 7.97 / 8.07 / 8.62 / 8.43 h; selected step (`pass_012`, 20 val starts) 0 / 0 / 20 000 / 55 000. E5a not launched: G-a failed, Shuyan decides (protocol). Four runs, so no second VM (Shuyan's machine rule) |
| `e7` | E7 plan (`--runs e5b_seed0,e5b_seed1,e6_seed0,e6_seed1`, 14 policies) × 60 test starts = 840 laps, code `4a6540e` | thesis-vm | 16 | 2026-10-06 13:17 | shards 05, 07, 08, 10, 15 **OOM-killed** at the 3 GB cap (a worker holds up to three controllers); moved to `stopped_2026-10-06_e7_oom/` and rerun from scratch with 6 GB (same job assignment); all 16 finished |

### 5.3 已有结果 / Results so far (2026-10-06)

E1/E2 (`sweep_summary/summary.json`): `const_val_012` = μ 0.1265 (val 20/20, 7.046 s; **test 50/60 `pass_012`, 7.046 s**);
`const_val_017` = μ 0.1169 (val 20/20, 6.800 s; test 57/60 `pass_017`, 6.746 s). Hand (0.135, 0.115): test 60/60 `pass_012`,
7.009 s; hand (0.140, 0.115): test 46/60 `pass_012`, 6.934 s (59/60 `pass_017`, 6.889 s).

E4 (`pairs_*_data/summary.json`): E4a train 800 pairs, 449 positive / 293 negative / 58 flat, both branches violate in 344,
one branch violates in 156; E4b train 590 positive / 210 negative, both lap 392, both violate 359.

E3 (`e3_summary/summary.json`), test `pass_012`: nominal α = 0 seed 1, step 45 000 (selected on validation, 20/20 6.991 s):
**60/60, 6.987 s**; auto α seed 0 step 80 000: 60/60, 7.104 s; main seed 1 step 55 000: 60/60, 7.106 s; without pair loss
seed 0/1 (steps 95 000/75 000): 60/60, 7.44 s; global μ seed 0/1 (55 000/35 000): 58/60 and 56/60, 7.23 s. The only E3
checkpoint that beats `const_val_012` on validation is α = 0 seed 1 step 45 000; its paired test comparison is part of E7.

E7（`e7_summary/summary.json`, `table.md`），测试 60 起点，`pass_012`，对 `const_val_012`（μ 0.1265，50/60，7.046 s）配对 /
E7, test starts, `pass_012`, paired against `const_val_012`:

| 策略 Policy | 合格 Pass | 圈时 Lap [s] | 圈时差 Lap diff [ms] (95 % CI) | McNemar p | 判据 Rule |
|---|---|---|---|---|---|
| e5b seed 0 / seed 1, selected = step 0 (= constant 0.125) | 59/60 | 7.074 | -27.8 [-28.3, -27.3] | 0.004 | no |
| e5b seed 0, last | 35/60 | 7.252 | -206.1 | 0.006 | no |
| e5b seed 1, last | 25/60 | 7.177 | -123.1 | < 0.001 | no |
| e6 seed 0, selected 20 000 | 60/60 | 7.046 | -0.1 [-0.7, 0.5] | 0.002 | no (lap equal) |
| e6 seed 0, last | 51/60 | 7.076 | -30.2 | 1.0 | no |
| **e6 seed 1, selected 55 000** | 55/60 | 6.976 | **+70.0 [67.6, 73.4]** | 0.227 | **yes** |
| e6 seed 1, last | 0/60 | — | — | < 0.001 | no |
| **E3: nominal α = 0 seed 1, step 45 000** (the only E3 candidate) | 60/60 | 6.987 | **+58.8 [53.7, 64.2]** | 0.002 | **yes** |

补充对照（不是预登记判据）/ Extra comparisons (not the registered rule), `pass_012`: α = 0 seed 1 step 45 000 against the
hand schedule (0.135, 0.115) 60/60 vs 60/60, +21.8 ms [12.7, 31.8]; against the constant 0.125, +86.7 ms. e6 seed 1
step 55 000 against the hand schedule 55/60 vs 60/60 (McNemar p 0.06), +31.4 ms [22.7, 40.9]. The validation-selected
constant 0.1265 is a weak test baseline: its neighbours 0.1260, 0.1255, 0.1245 pass 60/60 on the test starts (7.064,
7.073, 7.074 s); this is reported, not used to change the baseline.

**状态 Status (2026-10-06 13:45 UTC).** E1-E4、E5b、E6、E7 完成，结果全部取回到
`gce_results/thesis-vm/formal/mpcc_margin_schedule/`（2495 个文件，653 MB，与虚拟机一致），thesis-vm 已关机。E5a 未跑，
等 Shuyan 决定；seed 规则等 Shuyan 决定（E6 是 1/2）。/ E1-E4, E5b, E6 and E7 finished, all results pulled to
`gce_results/thesis-vm/formal/mpcc_margin_schedule/` (2495 files, 653 MB, same as the VM), thesis-vm stopped. E5a not
run, Shuyan to decide; seed rule for Shuyan (E6 meets it in 1 of 2 seeds).

### 5.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-06 | 协议写成 / protocol written | Shuyan 的决定，见上表 / Shuyan's decisions above |
| 2026-10-06 | 加入 E4b：E6 重新采逐步成对数据 / E4b added: new per-step pairs for E6 | 原成对数据按 0.17 m 规则、续跑 μ 0.1169 算标签，记录里没有分支的最大 \|n\|，不能按 0.12 m 重算 / existing labels use the 0.17 m rule and continuation μ 0.1169 and store no peak \|n\| per branch, so they cannot be relabelled for 0.12 m |
| 2026-10-06 | E5 actor 改为“骨架 + 网络修正”，E4b 同时监督 E5 的修正部分，E7 加“关掉修正”的版本 / E5 actor changed to backbone + network residual, E4b also supervises the E5 residual, residual-off version added to E7 | Shuyan：只用固定公式算 μ 跟导师讲不通，要有网络结构 / Shuyan: a μ from a fixed formula alone is hard to defend to the supervisor, a network is wanted |
| 2026-10-06 | 机器规则（见上表）/ machine rule (see the table above) | Shuyan |
| 2026-10-06 | E4 的 2 分片运行停掉，修正后用 5 分片重跑 / E4 2-shard runs stopped, rerun with 5 shards after the fix (`f4e7f55`) | 每次失败都重新编译回退求解器，太慢；结果不变 / the fallback solver recompiled at every failure, far too slow; results unchanged |
| 2026-10-06 | E7 的 5 个分片内存超限，挪开后用 6 GB 重跑 / 5 E7 shards OOM-killed, moved aside and rerun with 6 GB | 每个进程最多 3 个控制器 / up to 3 controllers per worker |
| 2026-10-06 | E7：被选中的第 0 步按常数 0.125 评估 / E7: a selected step 0 is evaluated as the constant 0.125 | 训练没有存第 0 步的检查点，第 0 步的策略就是初始常数 0.125；在跑任何 E7 圈之前决定 / no step-0 checkpoint is saved, the step-0 policy is the initial constant 0.125; decided before any E7 lap |
| 2026-10-06 | E3 每个运行 20 个检查点（没有第 0 步）/ E3 with 20 checkpoints per run (no step 0) | 名义训练没有存第 0 步 / the nominal runs saved no step-0 checkpoint |


## 6. MPCC 赛道边界交给 MPC，以及剩下的可赢空间 / MPCC track bound enforced by the MPC, and the prize left (`formal/mpcc_track_bound/`)

**目的。** 阶段 1：把 |n| ≤ 0.12 m 这条软约束的线性罚款从 0.1 提高（并比较障碍参数下限 τ = 0.001 和 0），
选出一个车不会自己冲出赛道的 MPCC 平台。阶段 2：在这个平台上，用纯 MPC（常数 μ 和直道/弯道手工调度）
测量随位置变化的 μ 还能不能赢最好的常数 μ，决定下一步是训练还是换成多工况任务；同时在新的测试起点上
重放以前学到的两个检查点。

**Purpose.** Phase 1: raise the linear slack weight of the |n| <= 0.12 m bound (from 0.1), compare the
barrier floor tau_min 1e-3 with 0, and choose an MPCC platform on which the car does not leave the track by
itself. Phase 2: on that platform, measure with pure MPC (constants and straight/corner hand schedules)
whether a position-dependent mu can still beat the best constant, which decides between training and a
multi-condition task; also replay the two earlier learned checkpoints on fresh test starts.

**协议 Protocol.** `formal/mpcc_track_bound/PROTOCOL.md`（全部配置以它为准 / all settings are defined there）。
Shuyan 2026-10-11 的指示：执行阶段 0、1、2，用 thesis-vm，汇报后再决定阶段 3 / Shuyan's instruction of
2026-10-11: run phases 0, 1, 2 on thesis-vm, report, phase 3 only after her decision.

**依据 Evidence.** 2026-10-11 笔记本诊断（不是正式运行）：正式平台的 `smooth` 配置 tau_min = 1e-3 让罚款很小的
松弛量在每个节点都有 0.15-0.17 m，边界实际约 0.27 m；冲出赛道的计划比待在里面的计划账单更高（-0.3052 对
-0.3196），是 SQP 的局部最优；把 n 的罚款提到 10 或 100 后 50 圈无一出界，μ 0.15 圈时 6.842 s（起点 8000-8004，
属于旧测试集，所以新测试集换成 8100-8159）/ laptop diagnostics 2026-10-11 (not formal runs): with the
platform's tau_min 1e-3 the low-weight slacks sit at 0.15-0.17 m at every node (bound effectively ~0.27 m);
the plan that leaves the track costs more than one that stays inside (-0.3052 vs -0.3196), a worse local
optimum of the SQP; with the n slack weight at 10 or 100, 0 exits in 50 laps, mu 0.15 laps 6.842 s (starts
8000-8004, old test set, hence the new test set 8100-8159).

**代码 Code.** 新参数 `n_slack_l1`（`mpcc_learnable_acados_ocp_v2.py`，经 `exp12.ExperimentPlanner` 传入，库名后缀
`_nz<值>`；默认 None 时所有旧控制器不变）/ new argument `n_slack_l1` (passed by `exp12.ExperimentPlanner`,
library suffix `_nz<value>`; None leaves every earlier controller unchanged)。实验代码 / experiment code:
`bound.py`、`jobs.py`（复制自 mpcc_margin_schedule / copied from mpcc_margin_schedule）、`tune.py`、`prize.py`、
`launch.sh`。

### 6.1 开跑前检查 / Pre-launch checks (2026-10-11, laptop)

| 检查 Check | 结果 Result |
|---|---|
| `tune --stage reconcile` | 3/3 bitwise: current platform const 0.1265 and hand (0.135, 0.115) on start 8000 equal the earlier formal sweep laps; build-time z = 100 equals the run-time diagnostic lap (const 0.15, start 8000, 6.841784051500582 s) |
| `B.controller_kwargs("z0p1_smooth") == P.controller_kwargs(threads=1)` | True |
| tune smoke (`ALLOW_DIRTY`, scratch output, z1000_tight and z0p1_tight, 5 laps each on tune starts) | runs; 3-4.5 s per lap on the laptop |
| prize smoke (`--smoke`: tune starts 5000-5001, 3 constants, 4 pairs, all 6 references, ring, select, test, aggregate; fake phase-1 selection) | the whole chain runs; aggregate refuses while the selected pair is on the edge, as designed |

### 6.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| reconcile (VM) | `tune --stage reconcile` after the push of `01ae059` | thesis-vm | 1 | 2026-10-11 16:43 | 3/3 bitwise identical |
| `tune_<config>` x 10 | phase 1: 10 configurations (n slack weight 0.1/10/30/100/1000 x smooth/tight, SQP limit 200) x 41 constants (0.100-0.300) x 20 tune starts (5000-5019) = 8200 laps, code `01ae059` | thesis-vm (16 cores, 20 single-threaded jobs) | 2 per configuration | 2026-10-11 16:44 | finished 17:22 (20/20 shards); `tune --stage select` on the VM: **no configuration feasible, none free of exits -> phase 2 not started, Shuyan decides (protocol)**; pulled to `gce_results/thesis-vm/formal/mpcc_track_bound/` (8200 laps); thesis-vm stopped |
| reconcile 2 (laptop) | `tune2 --stage reconcile`: control z100_smooth reproduces a first-round lap bitwise; build-time bound 0.10 holds (step-end max \|n\| 0.0855); run-time-set bound differs by 0.3 ms because the initializer and warm-start shifter read the built bound (info) | laptop | 1 | 2026-10-12 | 2/2 passed |
| reconcile 2 (VM) | `tune2 --stage reconcile` after the push of `003e40b` | thesis-vm | 1 | 2026-10-11 22:35 | 2/2 passed, same numbers as the laptop |
| `tune2_<config>` x 4 | phase 1 second round: slack weight 100, tau_min 1e-3, MPC bound 0.12 (control) / 0.11 / 0.10 / 0.09 x 51 constants (0.100-0.350) x 20 tune starts = 4080 laps, primary rule track_012, code `003e40b` | thesis-vm (16 single-threaded jobs) | 4 per configuration | 2026-10-11 22:36 | finished ~22:58 (16/16 shards); `tune2 --stage select` on the VM: control repeats the first round 820/820 bitwise; **no configuration without track failures in mu 0.12-0.30 -> phase 2 not started, Shuyan decides (protocol)**; pulled; thesis-vm stopped |
| `tune2 --stage select_clean` + `prize --stage plan` (VM) | revised platform rule -> z100_smooth_b0p10, mu* 0.25; plan: 67 constants (0.100-0.350 + 0.240-0.260 by 0.001), schedule grid 7x7 on 0.19-0.31, code `21e727b` | thesis-vm | 1 | 2026-10-11 23:19 | done |
| `const`, `hand_val`, `ref_*` | phase 2: 67 constants x (20 val + 60 test) = 5360 laps (10 shards); 49 schedules x 20 val = 980 laps (4 shards); 6 references x 60 test = 360 laps (1 job each); primary rule track_012; code `21e727b` | thesis-vm (20 single-threaded jobs) | 10 + 4 + 6 | 2026-10-11 23:20 | finished ~23:56; schedule ring `hand_ext` (32 pairs x 20 val, 4 shards, 23:35) and `hand_test` (selected pair x 60 test, 2 shards, 23:45) finished; `prize --stage aggregate` on the VM; pulled; thesis-vm stopped |
| `pairs3` | phase 3 pair data: base constant mu ~ U[0.08, 0.40], one-step +-h (0.005 / 0.01), continuation 0.20, phase-3 training semantics; seeds 14000-15199; code `758386b` (protocol `4663669`) | thesis-vm | 10 | 2026-10-12 14:27 | finished 14:39; kept 800 train (585 positive, 209 negative, 6 flat; 708 lap/lap, 92 violation/violation) and 150 hold-out (115 / 35 / 0) |
| `pairs3_gate` | offline SAC-FOP critic (11 observations) on the pair loss alone, 5 000 updates | thesis-vm | 1 | 2026-10-12 14:40 | **0.586 < 0.65: FAIL** (positive 0.687, negative 0.486); per protocol the SAC-FOP arms run anyway |
| `p3_*` wave 1 | fop_state seeds 0-2 (4 batch threads), zop_state seeds 0-2, zop_global seed 0 (1 thread); 50 000 steps each | thesis-vm | 7 | 2026-10-12 14:40 | SAC-ZOP runs finished 15:35-15:40 (0.066-0.071 s/step); SAC-FOP fop_state runs finished 21:48-21:51 |
| `p3_*` wave 2 | rearranged to save time (no result changes): zop_global seeds 1-2 and fop_global seed 0 started when wave 1's SAC-ZOP runs ended; fop_global seeds 1-2 start (unit `exp-p3-wave2b`) when the fop_state runs end; unit `exp-p3-wave2` stopped | thesis-vm | 5 | 2026-10-12 15:40 (3 runs), 21:51 (2 runs) | finished: zop_global seeds 1-2 16:36-16:37, fop_global seed 0 22:46, seeds 1-2 2026-10-13 04:47-04:48; thesis-vm stopped by the idle watcher 05:28. The project's billing was off when checked on 10-13 (education billing account closed; Shuyan moved the project to another account); no run was affected |
| `eval3` | phase-3 test evaluation: per run the last (50 000) and the validation-selected checkpoint x 60 test starts (8100-8159), code `a4bcbe4` (eval3 `b6ff6fd`) | thesis-vm | 16 | 2026-10-13 13:27 | finished ~13:40; aggregated on the VM; pulled; thesis-vm stopped |
| `smoke_p3z_*` (laptop) | phase 3z smoke: SAC-ZOP entropy in z, global and state actor, seed 0, 1 200 steps, scratch output, code = `360a1ca` (uncommitted then) | laptop | 2 | 2026-10-13 | step 0 20/20 7.314 s (= phase 3); alpha 0.0500 -> 0.0498 (falls, as SAC-FOP); normalised z-entropy -0.66 > target -2; loss_log.csv written |
| `p3z_*` + `eval3z` | phase 3z: SAC-ZOP x {state, global} x seeds 0-2 with the entropy in z, 50 000 steps, 1 thread each; then test laps of the last and the validation-selected checkpoint x 60 test starts (16 shards); unattended via `chain3z.sh` (unit `exp-p3z-chain`); code `360a1ca` | thesis-vm | 6 + 16 | 2026-10-13 15:53 (first chain start 15:52 failed at once: relative path under systemd-run; nothing ran) | training finished (0.067-0.073 s/step, wall 56-61 min each); the chain's test plan then failed (eval3 used the phase-3 run prefix, KeyError, no test lap run) and the idle watcher stopped the VM; fixed in `6eead49` (phase-3 plan reproduced identically), VM restarted 2026-10-14, plan + 16 shards + aggregate 12:11-12:16 UTC, pulled, thesis-vm stopped; failed logs kept in `failed_eval3z_20261013/` |

### 6.3 结果 / Results

**阶段 1 / Phase 1** (`tune_summary/summary.json`, `table.csv`, `selection.json`; tune starts 5000-5019). Criterion range
mu 0.12-0.20 (340 laps per configuration) / 判据范围 mu 0.12-0.20（每种配置 340 圈）:

| 配置 Config | 出界圈 Exits | 其中控制步末尾越界 at a step end | 求解失败圈 Solver-fail laps | 比例 Frac | 每圈 wall [s] | 最好常数 Best constant (tune) |
|---|---|---|---|---|---|---|
| z0p1_smooth (current / 现平台) | 306 | almost all (planned exits) | 97 | 0.285 | 2.76 | 0.125, 20/20, 7.074 s |
| z10_smooth | 32 | part | 32 | 0.094 | 4.12 | 0.200, 20/20, 6.240 s |
| z30_smooth | 22 | 0 | 23 | 0.068 | 4.24 | 0.200, 20/20, 6.241 s |
| z100_smooth | 20 (all at mu 0.190) | 0 | 14 | 0.041 | 4.12 | 0.195, 20/20, 6.213 s |
| z1000_smooth | 41 | 0 | 26 | 0.076 | 4.47 | 0.175, 20/20, 6.573 s |
| z0p1_tight | 331 | almost all | 128 | 0.376 | 3.20 | 0.105, 13/20, 6.814 s |
| z10/30/100/1000_tight | 250-266 | most (step-end median 0.1202) | 94-151 | 0.28-0.44 | 4.0-4.6 | 0.105-0.110, 15-20/20 |

Findings / 发现: (1) with tau_min 1e-3 and z >= 30 no lap leaves 0.12 m at a control step end (step-end max
<= 0.1192); every remaining exit is between two 0.1 s nodes (substep max 0.13-0.167 m) at s 7.8 (corner D entry) or
2.0-2.1 (chicane), at mu 0.190 and mu >= 0.205 / 在 tau_min 1e-3、z >= 30 时，控制步末尾没有一圈越过 0.12 m，剩下的出界
全部发生在两个节点之间。(2) tau_min 0 (tight) lets the plan ride the bound exactly (step-end median 0.1202), so laps
leave at every mu / tau_min 0 时计划正好贴着 0.12 跑，几乎每个 mu 都出界。(3) z100_smooth admissible lap time falls with mu:
0.135 7.042, 0.150 6.842, 0.175 6.549, 0.195 6.213 s (20/20 each) / 圈时随 mu 下降。(4) Solver failures are acados
status 2 (SQP limit 200) / 求解失败都是状态码 2。

**诊断，不是正式运行 / Diagnostic, not a formal run** (laptop, 2026-10-11, `tighten_probe.py` in the session scratchpad):
z100_smooth with the MPC's |n| bound set at run time to 0.10 / 0.09 / 0.08, mu 0.15-0.25 (7 values), tune starts
5000-5004: 0 exits in 105 laps (max |n| <= 0.101 m); solver failures then decide the pass count (whole mu values 5/5
failed, e.g. bound 0.10 at mu 0.19 and 0.22); bound 0.10, mu 0.25: 5/5, 5.955 s.

**阶段 1 第二轮 / Phase 1, second round** (`tune2_summary/`; slack weight 100, tau_min 1e-3; tune starts 5000-5019;
rule track_012). Every exit is at s 7.8 (corner D entry) and between two nodes (0 step-end exits in 4080 laps) /
所有出界都在 s 7.8（弯 D 入口），且都在两个节点之间：

| MPC 边界 MPC bound | mu 0.12-0.30 的出界圈 exits | 从 0.10 起连续零出界到 clean up to mu | 其中最快常数 fastest clean constant | 失败求解 failed solves | 回退层级 fallback levels |
|---|---|---|---|---|---|
| 0.12 (control) | 420 | 0.185 | 0.185, 6.452 s | 140/78669 (0.18 %) | level 1: 139, previous plan: 1 |
| 0.11 | 252 | 0.205 | 0.200, 6.322 s | 166/79893 (0.21 %) | level 1: 164, previous plan: 2 |
| 0.10 | 158 | 0.250 | 0.250, 5.951 s | 209/80837 (0.26 %) | level 1: 208, previous plan: 1 |
| 0.09 | 26 | 0.270 | 0.270, 6.195 s | 260/82317 (0.32 %) | level 1: 260 |

Above each ceiling the pass count flips between 0 and 20 from one mu to the next / 超过上限后合格数在 0 和 20 之间跳。

**阶段 2 / Phase 2** (`prize_summary/{summary.json, table.md}`, platform z100_smooth_b0p10; validation 7000-7019, test
8100-8159; primary rule track_012):

| 项目 Item | 结果 Result |
|---|---|
| 验证集选出的常数 / validation-selected constant | mu 0.350 (top of the grid): val 20/20 5.217 s; test 58/60 track (57 pass_012) 5.217 s |
| 验证集选出的调度 / validation-selected schedule | (mu_s 0.31, mu_c 0.33), after the ring (on its edge, no second ring by protocol): val 20/20 5.323 s; test 60/60 5.322 s |
| **判定 Decision** | schedule vs constant on the 58 starts admissible for both: **-104.9 ms [-108.2, -101.6]** (slower on 58/58) -> **no prize, next phase 3B** |
| 事后最好常数（按规则先比合格数）/ hindsight constant by the rule | mu 0.305 (60/60, 5.448 s); the schedule is +126.6 ms faster than it |
| mu 0.100-0.225 (step 0.005) | every constant 20/20 val and 60/60 test; lap 7.316 -> 6.369 s (test) |
| mu 0.230-0.350 | a sieve: at 0.001 spacing whole mu values are 0/80 or 80/80 (e.g. 0.242 in, 0.243 out, 0.247-0.249 out, 0.250-0.251 in, 0.255-0.256 out, 0.257-0.259 in, 0.265-0.295 out, 0.300-0.305 in, 0.330-0.335 out, 0.350 in); validation and test agree; lap time also jumps (0.241 5.988 s, 0.242 6.186 s) |
| 新平台常数 vs 旧基线 / new-platform constant vs old baseline (old platform 0.1265 on the new test starts) | +1829.1 ms [1826.3, 1831.7], 58 vs 57 track |
| 旧结果在新测试起点上的复现 / old results on fresh test starts (old platform, vs 0.1265) | nominal alpha0 seed1 @45k +57.8 ms [52.1, 63.9] (60 vs 57); e6 seed1 @55k +64.6 ms [60.5, 67.7] (55 vs 57); hand (0.135, 0.115) +34.2 ms [24.7, 42.9] (59 vs 57) |
| 旧 actor 放在新平台上 / old actors on the new platform (box <= 0.14) | about 1.86-1.93 s slower than the new constant |

**阶段 2b / Phase 2b** (`prize2_selection/`, `prize2_summary/`; code `c93e756`; thesis-vm 2026-10-12 12:58-13:11 UTC:
`const_ext` 10 shards, `hand2_val` 6 shards, `hand2_test` 2 shards; added after the phase-2 results at Shuyan's request):

| 项目 Item | 结果 Result |
|---|---|
| 验证集最好常数（全部 87 个）/ best constant on validation (all 87) | 0.35 (20/20, 5.217 s), unchanged |
| 验证集最好调度（全部 113 组）/ best schedule on validation (all 113) | (mu_s 0.38, mu_c 0.35): 20/20, 5.106 s |
| 测试 Test | schedule 60/60 5.1085 s; constant 0.35 58/60 5.2169 s |
| **判定 Decision** | **+108.4 ms [105.4, 111.6]** on the 58 starts admissible for both (faster on every one); 60 vs 58 -> **prize** under the phase-2 rule (pass_012: +107.3 ms, 60 vs 57) |
| 检查 Check | schedule (0.35, 0.35) = constant 0.35: 20/20 laps identical |
| 归因 Attribution (test, track_012) | constant 0.38 (the schedule's straight value): 42/60, 5.108 s, schedule -0.2 ms (same lap) on the 42; constant 0.375 35/60, 0.37 12/60, 0.43 47/60 4.982 s. The schedule's gain over 0.35 is that it holds the speed of 0.38 without exits |
| 邻域 Neighbourhood (validation) | a sieve: (0.37, 0.35) 4/20, (0.39, 0.35) 13/20, (0.38, 0.33) 1/20, (0.38, 0.37) 11/20, (0.36, 0.35) 0/20; constants 0.355-0.45 mostly 0/20 except 0.38 18/20, 0.405 20/20 (5.695 s), 0.43 16/20 (4.982 s) |

> **2026-10-13：本节的 SAC-ZOP 结果已被阶段 3z 取代（阶段 3 的 SAC-ZOP 在 mu 本身算熵，目标熵不可达，alpha 一直涨），不用于论文；SAC-FOP 结果不受影响。/ The SAC-ZOP results of this paragraph are superseded by phase 3z (entropy measured in mu, target unreachable, alpha kept rising) and are not used in the thesis; the SAC-FOP results stand.**

**阶段 3 / Phase 3** (`eval3_plan/plan.json`, `eval3_summary/{summary.json, table.md}`; initial mu 0.10 = 7.314 s on validation,
7.316 s on test). Success rule (fixed before the runs; >= 2 of 3 seeds: last checkpoint 20/20 and >= 0.6 s faster than step 0, and
20/20 at every checkpoint from 30 000): **zop_global 2/3 SUCCESS** (seeds 1, 2); zop_state 0/3 (all last checkpoints 20/20 and 0.73-1.20 s
faster, but one checkpoint in 30k-50k below 20/20 in every seed); fop_state 0/3; fop_global 0/3 (seed 2 last 20/20 5.447 s, unstable before).

| 组 Arm | 测试 Test, last checkpoints (track, lap) | 测试 Test, validation-selected checkpoints | mu at 50k |
|---|---|---|---|
| zop_global | 60/60 6.664, 60/60 6.579, 60/60 6.471 | 60/60 5.996 / 6.112 / 6.061 | 0.191-0.214 |
| zop_state | 60/60 6.542, 59/60 6.098, 60/60 6.591 | 60/60 6.542 / 5.953 / 6.252 | 0.181-0.233 |
| fop_state | 18/60 6.069, 36/60 6.218, 21/60 5.982 | 60/60 6.208 / 59/60 6.031 / 60/60 5.873 | 0.240-0.261 |
| fop_global | 11/60 5.698, 43/60 5.422, 60/60 5.447 | 58/60 5.655 / 60/60 6.080 / 60/60 5.447 | 0.274-0.307 |

All 12 SAC-ZOP checkpoints are 59-60/60 on test and 0.65-1.36 s faster than the initial constant (paired 95 % intervals above 0);
none reaches the constant 0.35 (58/60, 5.217 s) or the schedule (0.38, 0.35) (60/60, 5.109 s). SAC-ZOP raised mu into 0.15-0.25 and
backed off after touching the sieve edge near 0.25; SAC-FOP pushed mu to 0.24-0.31 within 5 000-20 000 steps and stayed inside the
sieve (pair gate 0.586 failed). / SAC-ZOP 的 12 个检查点在测试集上都几乎全部留在赛道内，比初值快 0.65-1.36 s；SAC-FOP 把 mu 推进筛子区，
最后的检查点大多出界。

**阶段 3z / Phase 3z** (`eval3z_plan/plan.json`, `eval3z_summary/{summary.json, table.md}`; SAC-ZOP, entropy in z, everything else as phase 3)

| Run | validation curve (step k: inside/20, lap s, mu) highlights | exits in training (of 220) | last ckpt test | selected ckpt test | rule |
|---|---|---|---|---|---|
| zop_global s0 | 20/20 at every checkpoint; 30k 6.372 (mu .218) -> 50k 6.502 (.202) | 0 | 60/60 6.501 (+815 ms) | 30k 60/60 6.372 (+944) | a, b: SUCCESS |
| zop_global s1 | 20/20 at every checkpoint; 35k 6.292 (.234) -> 50k 6.368 (.224) | 0 | 60/60 6.367 (+948) | 35k 60/60 6.283 (+1033) | a, b: SUCCESS |
| zop_global s2 | 30k 1/20 (mu .236, probed the sieve edge), 35k back to 20/20 (.223); 50k 6.462 (.206) | 19 | 60/60 6.464 (+852) | 40k 60/60 6.371 (+944) | a only |
| zop_state s0 | 5k 9/20 (.283), 40k 8/20; 50k 20/20 6.576 (.159) | 32 | 60/60 6.581 (+734) | 30k 60/60 6.566 (+749) | a only |
| zop_state s1 | 15k 0/20; 50k 19/20 6.632 (.156) | 41 | 58/60 6.630 (+685; 2 exits at s 7.80) | 35k 60/60 6.358 (+957) | neither |
| zop_state s2 | 5k 0/20 (.256), 35k 0/20 (.217); 50k 20/20 6.581 (.187) | 55 | 60/60 6.583 (+733) | 45k 60/60 6.330 (+986) | a only |

Success rule (as phase 3): **zop_global 2/3 SUCCESS** (seeds 0, 1); zop_state 0/3. Test: 718/720 laps inside over the 12
checkpoints; gain over the initial constant 0.10 (7.316 s) +685 to +1033 ms (paired 95 % intervals all above 0); the per-lap actor
ends level with const 0.225 (6.369 s): last checkpoints -132 / +1 / -95 ms, selected -3 / +86 / -2 ms. Last lap-mean mu 0.156-0.224
(all below the sieve edge 0.243). Temperature: per-lap actor alpha 0.05 -> 0.014-0.023 with the normalised z-entropy settling near
the target (-1.3 to -2.5); state actor alpha 0.05 -> 0.043 then up to 0.12-0.18 as its entropy fell below the target (-2.2 to -2.6 at
the end) -- the regulator acting in both directions, unlike phase 3 (0.05 -> 0.40-0.50, target unreachable). Per-lap actor's sampled
mu at 50k (5-95 %): [0.182, 0.222], [0.206, 0.243], [0.175, 0.240] (phase 3: [0.14, 0.26], [0.15, 0.26], [0.11, 0.34]).
Compared with the superseded phase-3 SAC-ZOP: smaller top gains (phase 3 +652 to +1363 ms) and more training exits for the state
actor (32-55 vs 15-21); the per-lap actor is the more stable of the two in both phases.
/ 阶段 3z：每圈一个 mu 的 SAC-ZOP 按事先标准成功（seed 0、1，训练中 0 次出界）；12 个测试检查点 718/720 圈在界内，比初值快 0.69-1.03 s，
每圈一个 mu 的 actor 最后停在常数 0.225 的水平；随状态 actor 训练中出界 32-55 圈，不满足标准；alpha 现在双向调节（不再单调上涨）。

### 6.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-11 | 协议写成，阶段 0 决定（新分支、新目录、新测试起点 8100-8159）/ protocol written, phase-0 decisions (new branch, new folder, new test starts 8100-8159) | Shuyan 指示执行阶段 0-2 / Shuyan's instruction to run phases 0-2 |
| 2026-10-11 | 阶段 1 结果：没有可行配置，按协议停止，阶段 2 未启动，等 Shuyan 决定 / phase 1: no feasible configuration, stopped per protocol, phase 2 not started, Shuyan decides | 协议规则 / protocol rule |
| 2026-10-12 | Shuyan 决定：主规则改为只看轨迹（track_012：跑完、每个子步 \|n\| ≤ 0.12、不超时、不倒车），求解失败只报告；补跑阶段 1 第二轮（罚款 100、tau 0.001，MPC 内部边界 0.12/0.11/0.10/0.09，mu 0.10-0.35）；然后做阶段 2 / Shuyan: primary rule track_012 (path only), solver failures reported; phase 1 second round (weight 100, tau 1e-3, MPC bound 0.12/0.11/0.10/0.09, mu 0.10-0.35); then phase 2 | 第一轮出界都发生在节点之间，诊断显示收紧 MPC 边界可消除 / first-round exits were all between nodes; tightening the MPC bound removed them in a diagnostic |
| 2026-10-12 | 新参数 `n_bound`（编译时设定，库名后缀 `_nb<值>`），每圈记录回退层级 / new argument `n_bound` (build time, suffix `_nb<value>`), fallback level recorded per lap | 初始猜测和移位按编译时边界计算 / initializer and shifter read the built bound |
| 2026-10-12 | §6.2 的两行（虚拟机对账、阶段 1 第一轮）此前被误写进 §5.2 的表格，已移回 / the two §6.2 rows (VM reconcile, first phase-1 round) had been written into the §5.2 table by mistake; moved back | 两张表的表头相同，脚本替换了第一处 / identical table headers, the edit script matched the first one |
| 2026-10-12 | 阶段 1 第二轮：仍没有可行配置（每种边界都有速度上限，出界全在弯 D 入口的节点之间），按协议停止，等 Shuyan 决定 / second round: still no feasible configuration (each bound has a mu ceiling, exits between nodes at the corner-D entry); stopped per protocol | 协议规则 / protocol rule |
| 2026-10-12 | Shuyan 决定在 MPC 边界 0.10 上做阶段 2；平台选择规则改为“从 mu 0.10 起连续零出界范围内最快的最好常数”（看了第二轮结果后定的），选出 z100_smooth_b0p10、mu* 0.25；手工调度网格放大为中心 ±0.06、间隔 0.02（外圈 ±0.08）/ Shuyan: phase 2 on MPC bound 0.10; platform rule revised to the fastest best constant inside the contiguous clean range (written after the second-round results), giving z100_smooth_b0p10, mu* 0.25; schedule grid scaled to +-0.06 in steps of 0.02 (ring +-0.08) | 每种边界都有速度上限；网格原按 mu* 约 0.15 设计 / every bound has a mu ceiling; the grid was sized for mu* near 0.15 |
| 2026-10-12 | 阶段 2 完成：没有可赢空间（调度比验证选出的常数 0.35 慢 105 ms），按协议下一步为 3B；注意调度网格（0.17-0.33）没有覆盖 0.35 附近，且 0.23 以上 mu 是“筛子” / phase 2 done: no prize (schedule 105 ms slower than the validation constant 0.35), protocol says 3B; the schedule grid (0.17-0.33) did not cover the region of 0.35, and mu above 0.23 is a sieve | 协议规则 / protocol rule |
| 2026-10-12 | 加做阶段 2b（看了阶段 2 结果后由 Shuyan 要求）：常数 0.355-0.450 和以 0.35 为中心的 32 组调度 / phase 2b added after the phase-2 results at Shuyan's request: constants 0.355-0.450 and 32 schedules around 0.35 | 阶段 2 的调度网格没有覆盖到选出的常数 0.35 / the phase-2 schedule grid did not reach the selected constant 0.35 |
| 2026-10-12 | 阶段 2b 完成：调度 (0.38, 0.35) 在测试集上比常数 0.35 快 108.4 ms，60/60 对 58/60，判定为有可赢空间；它和常数 0.38 一样快，但不出界；邻域是筛子 / phase 2b done: schedule (0.38, 0.35) +108.4 ms over constant 0.35 on test, 60/60 vs 58/60, prize; same lap as constant 0.38 but without its exits; neighbourhood is a sieve; VM stopped | 结果 / result |
| 2026-10-12 | 阶段 3 写进协议（跑之前）：新平台，mu 范围 [0.08, 0.40]，初值 0.10，SAC-FOP（加新平台成对数据）和 SAC-ZOP（照 leap-c 官方 scripts/run_sac_zop.py），两种 actor，每组 3 个 seed，5 万步，出界惩罚不变；随状态 actor 学习率 1e-4（冒烟时 3e-4 在 62 次更新内把 mu 推到 0.31）；thesis-vm 分两批；代码 `4663669` / phase 3 written before any lap: new platform, box [0.08, 0.40], start 0.10, SAC-FOP (new-platform pairs) and SAC-ZOP (following leap-c's official scripts/run_sac_zop.py), two actors, 3 seeds, 50 000 steps, exit penalty unchanged; state-actor lr 1e-4 (3e-4 reached mu 0.31 within 62 updates in the smoke test); thesis-vm in two waves; code `4663669` | Shuyan 2026-10-12 (3 seeds set by Shuyan) |
| 2026-10-13 | 阶段 3 完成：SAC-ZOP 每圈一个 mu 按事先标准成功（2/3）；所有 SAC-ZOP 检查点测试 59-60/60、比初值快 0.65-1.36 s；SAC-FOP 不稳定 / phase 3 done: zop_global meets the success rule (2/3); every SAC-ZOP checkpoint 59-60/60 on test and 0.65-1.36 s faster than the start; SAC-FOP unstable | 结果 / result |
| 2026-10-13 | 阶段 3z：SAC-ZOP 改在 z 坐标里算熵后重跑（2 种 actor x 3 个 seed，其余设置全同阶段 3）。原因：SAC-FOP 的训练器在 z 坐标算熵，归一化上限 2ln2 = 1.386，目标 -2 可达，alpha 0.05 -> 0.010-0.013；阶段 3 的 SAC-ZOP 照 leap-c 原版在 mu 本身算熵，box [0.08, 0.40] 的归一化上限 2ln0.32 = -2.279 < -2，alpha 只能涨，六个运行都从 0.05 单调涨到 0.40-0.50（检查点 *_log_alpha.ckpt）。阶段 3 的 6 个 SAC-ZOP 运行保留在硬盘和本账本里，不再用于论文；代码 `360a1ca` / phase 3z: SAC-ZOP rerun with the entropy in z (2 actors x 3 seeds, everything else as phase 3). SAC-FOP measures it in z (normalised maximum 1.386, target -2 reachable, alpha 0.05 -> 0.010-0.013); phase-3 SAC-ZOP used mu itself (maximum -2.279 < -2), so alpha rose monotonically 0.05 -> 0.40-0.50 in all six runs. The phase-3 SAC-ZOP runs are kept but superseded and not used in the thesis; code `360a1ca` | Shuyan 2026-10-13（发现问题并决定重跑；核对和代码 Claude）|
| 2026-10-14 | 阶段 3z 完成。eval3 的 p3z 计划写死了阶段 3 的运行前缀（KeyError，测试圈没跑），修复 `6eead49` 后补跑测试；结果：每圈一个 mu 的 SAC-ZOP 2/3 成功，718/720 测试圈在界内，比初值快 0.69-1.03 s / phase 3z done: the p3z test plan used the phase-3 prefix (KeyError, no test lap run), fixed in `6eead49` and rerun; zop_global 2/3 SUCCESS, 718/720 test laps inside, +0.69 to +1.03 s over the start | 结果 / result |

---

## 7. MPCC 滞后误差权重 q_l 扫描 / MPCC lag-weight q_l sweep (`formal/mpcc_lag_weight/`)

**目的。** Shuyan 2026-10-18：把阶段代价里滞后误差 (s−θ)² 的系数 q_l 在 [0.1, 10] 内以 0.2 为步长扫描，每圈一个常数，
终端 (s_N−θ_N)² 的系数始终是 2·q_l，看 MPCC 的表现怎么随 q_l 变化；只用原定起点 s = −2 m，用虚拟机。（她第一条消息写的是
轮廓误差 n² 的系数、范围 [1, 30]，在任何正式圈之前改正为滞后误差系数。）

**Purpose.** Shuyan 2026-10-18: sweep the weight q_l of the lag error (s−θ)² in the stage cost over [0.1, 10] in steps of 0.2,
one constant per lap, terminal weight of (s_N−θ_N)² always 2·q_l, and see how the MPCC's lap changes with q_l; only the original
start s = −2 m; on the VM. (Her first message named the contouring weight of n², range [1, 30]; corrected to the lag weight
before any formal lap.)

**协议 Protocol.** `formal/mpcc_lag_weight/PROTOCOL.md`。

**设置 Settings.**

| 项目 Item | 值 Value |
|---|---|
| 平台 Platform | `formal/mpcc_track_bound` 的 `z100_smooth_b0p10`：MPC 内部边界 0.10 m，\|n\| 松弛线性权重 100，smooth（容差 1e-6，tau_min 1e-3），SQP 上限 200，精确 Hessian，平移热启动，回退不变（平台 μ-only 控制器在 μ 0.10 重解）/ MPC bound 0.10 m, \|n\| slack weight 100, smooth profile, SQP limit 200, exact Hessian, shifted warm start, fallback unchanged |
| 阶段代价 Stage cost | 10 n² + q_l (s−θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ（每阶段 × dt 0.1 / × dt per stage） |
| 终端代价 Terminal cost | 20 n_N² + 2 q_l (s_N−θ_N)² |
| q_l 网格 grid | 0.1, 0.3, …, 9.9（50 个）+ 1.0（平台值）+ 10.0（区间端点）= 52；以 float32 传入 / passed as float32 |
| μ | 0（Shuyan 写的代价本身，没有进度项）、0.10、0.20、0.241、0.35；编译进求解器（每个 μ 一个库）/ compiled in (one library per μ) |
| 起点 Start | seed 0：s = −2 m、n = α = 0、静止，无抖动；每个 (μ, q_l) 一圈 / un-jittered, one lap per (μ, q_l) |
| 判定 Rule | track_012（报告，不做挑选）/ reported, no selection |
| 圈数 Laps | 260 扫描 + 10 对账 / 260 sweep + 10 reconcile |

**为什么保留 μ / Why μ is kept.** 笔记本检查：没有进度项时车照样跑完一圈（11.927 s，平均 0.73 m/s），因为沿中心线匀速走、θ 跟着 s
几乎不花代价，速度来自初始猜测（目标 1.2 m/s）和热启动而不是代价；所以 μ = 0 照写跑，另加 4 个平台参考 μ。/ Laptop check:
without the progress term the car still completes the lap (11.927 s, mean 0.73 m/s), as constant-speed motion along the centre
line with θ following s costs almost nothing, so the speed comes from the initial guess (1.2 m/s) and the warm start; μ = 0 is run
as written, plus four reference μ of the platform.

### 7.1 开跑前检查 / Pre-launch checks (2026-10-18, laptop)

| 检查 Check | 结果 Result |
|---|---|
| q_l = 1 对平台 μ-only 控制器（seed 0）/ q_l = 1 vs the platform's μ-only controller | μ 0.241：5.984333565 s，状态逐位相同 / bitwise; μ 0：11.926872485 s，逐位相同 / bitwise |
| 两端 / ends (μ 0.241) | q_l 0.1：5.9819 s，界内，规划滞后 0.573 m；q_l 10：5.9844 s，界内，滞后 0.006 m / inside, planned lag 0.573 / 0.006 m |
| 运行器 / runner (`ALLOW_DIRTY`, scratch, μ 0.35, 2 laps) | 正常，manifest finished；两圈都出界（0.153 / 0.145 m）/ runs; both laps leave 0.12 m |

### 7.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `reconcile` + `sweep_mu*` | 对账 10 圈 + 5 μ × 52 q_l = 260 圈，代码 `6c1a033`（推送时 HEAD `3a63e96`，只多了 LEDGER）/ reconcile 10 laps + 260 sweep laps, code `6c1a033` (pushed HEAD `3a63e96`, LEDGER only on top) | thesis-vm（16 个单线程任务 / 16 single-threaded jobs） | 1 + 5 × 3 | 2026-10-18 15:26 | finished 15:29 (16/16; 54-150 s per job, 3.2-8.4 s per lap); pulled; aggregated on the laptop; thesis-vm stopped 15:30 |

### 7.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录 / lap records | VM `~/thesis/output/formal/mpcc_lag_weight/<run>/laps.jsonl`; pulled `gce_results/thesis-vm/formal/mpcc_lag_weight/` |
| 汇总 / summary | `gce_results/thesis-vm/formal/mpcc_lag_weight/summary/{summary.json, table.csv, fig_ql_sweep.png}` |
| 重新汇总 / re-analysis | `python -m formal.mpcc_lag_weight.sweep --stage aggregate --root gce_results/thesis-vm/formal/mpcc_lag_weight` |

### 7.4 主要结果 / Headline results (start seed 0, one lap per point)

| μ | 界内 Inside 0.12 m | q_l = 1 圈速 lap | 界内圈速范围 Inside-lap range | 最快界内 q_l Fastest inside | 最大 \|n\| |
|---|---|---|---|---|---|
| 0 | 52/52 | 11.927 s | 11.810-11.929 s | 3.5 (11.810 s) | 0.022-0.028 m |
| 0.10 | 52/52 | 7.312 s | 7.312-7.343 s | 0.9 (7.3116 s) | 0.071 m |
| 0.20 | 52/52 | 6.577 s | 6.544-6.608 s | 0.3 (6.544 s) | 0.083-0.090 m |
| 0.241 | 52/52 | 5.984 s | 5.982-6.213 s | 0.1 (5.982 s) | 0.095-0.099 m |
| 0.35 | 22/52 | 5.217 s | 5.208-5.218 s | 7.9 (5.208 s) | 0.112-0.153 m |

**中文。** 对账：5 个 μ 下 q_l = 1 与平台 μ-only 控制器逐位相同。q_l 在 0.1-10（100 倍）内对圈速没有系统性影响：每个 μ 下 2 s 规划前进
距离只变 0.5-2.5 %；q_l 只决定 θ 领先 s 多远，规划中最大滞后 |s−θ| = μ/(4 q_l)（实测 4 q_l·滞后/μ 中位数 1.00-1.03）。原因：最后一个
v_θ 只影响 θ_N，进度奖励 μ·dt 与终端弹簧 2 q_l (s_N−θ_N)² 的导数 4 q_l (θ_N−s_N)·dt 相平衡，θ 拉车的力等于 μ，与 q_l 无关。剩下的圈速差异
是离散的跳变（同一种“模式切换”，如 μ 0.241 时 q_l 1.1-1.9 慢 0.20-0.23 s），不是平滑趋势；μ 0.35 时出界与否随 q_l 像筛子一样翻转，在界内的
连续区间只有 [0.9, 1.5]。μ = 0（Shuyan 写的代价本身）时车速约 0.73 m/s，来自初始猜测和热启动，不由代价决定。求解失败：μ 0 23 圈共 26 次，μ 0.10
13 次，μ 0.20 3 次，μ 0.241 0 次，μ 0.35 8 次，都由回退接管。

**English.** Reconcile: q_l = 1 equals the platform's μ-only controller bitwise at all five μ. Over q_l 0.1-10 (a factor of 100)
the lap shows no systematic dependence on q_l: the planned 2 s progress changes by 0.5-2.5 % per μ; q_l only sets how far θ runs
ahead of s, with the largest planned lag |s−θ| = μ/(4 q_l) (measured 4 q_l·lag/μ median 1.00-1.03). Reason: the last v_θ only
moves θ_N, so the progress reward μ·dt balances the terminal spring's derivative 4 q_l (θ_N−s_N)·dt; the pull of θ on the car
equals μ whatever q_l is. The remaining lap differences are discrete jumps (mode switches, e.g. q_l 1.1-1.9 at μ 0.241 is
0.20-0.23 s slower), not a trend; at μ 0.35 the exit flips with q_l like the μ sieve, the inside run around q_l = 1 being
[0.9, 1.5]. At μ = 0 (Shuyan's cost as written) the speed (~0.73 m/s) comes from the initial guess and the warm start, not from
the cost. Failed solves (all taken by the fallback): μ 0 26 in 23 laps, μ 0.10 13, μ 0.20 3, μ 0.241 0, μ 0.35 8.

### 7.5 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-18 | 协议写成（正式圈之前）；扫描参数由 q_c 改为 q_l（正式圈之前）/ protocol written before any formal lap; swept weight changed from q_c to q_l before any formal lap | Shuyan |
| 2026-10-18 | 运行完成并汇总；虚拟机已停 / runs finished and aggregated; VM stopped | 结果 / result |

---

## 8. MPCC 轮廓误差权重 q_c 扫描（μ 0 和 0.10）/ MPCC contouring-weight q_c sweep at μ 0 and 0.10 (`formal/mpcc_contour_weight/`)

**目的。** Shuyan 2026-10-18（看了 §7 之后）：在 μ = 0 和 μ = 0.1 下扫描阶段代价里 n² 的系数 q_c（[1, 30]，步长 0.2，每圈一个常数，
终端 n_N² 系数始终 2·q_c），之后讨论要不要同时学习 q_c 和 μ。只用原定起点 s = −2 m，用虚拟机。

**Purpose.** Shuyan 2026-10-18 (after §7): sweep the weight q_c of n² in the stage cost ([1, 30], step 0.2, one constant per lap,
terminal weight of n_N² always 2·q_c) at μ = 0 and μ = 0.1, then discuss whether to learn q_c and μ together. Original start only,
on the VM.

**协议 Protocol.** `formal/mpcc_contour_weight/PROTOCOL.md`。

| 项目 Item | 值 Value |
|---|---|
| 平台 Platform | 同 §7（`z100_smooth_b0p10`；回退不变）/ as §7 (`z100_smooth_b0p10`, fallback unchanged) |
| 阶段代价 Stage cost | q_c n² + 1 (s−θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ（每阶段 × dt 0.1 / × dt per stage） |
| 终端代价 Terminal cost | 2 q_c n_N² + 2 (s_N−θ_N)² |
| q_c 网格 grid | 1.0, 1.2, …, 30.0（146 个，含平台值 10）；float32 传入 / passed as float32 |
| μ | 0、0.10（编译进求解器 / compiled in） |
| 起点 Start | seed 0（s = −2 m，n = α = 0，静止）；每点一圈 / one lap per point |
| 圈数 Laps | 292 扫描 + 4 对账 / 292 sweep + 4 reconcile |

### 8.1 开跑前检查 / Pre-launch checks (2026-10-18, laptop)

| 检查 Check | 结果 Result |
|---|---|
| `sweep --stage reconcile`（ALLOW_DIRTY，临时输出 / scratch） | q_c = 10 与平台 μ-only 控制器逐位相同：μ 0 11.926872485 s，μ 0.10 7.311657446 s / bitwise identical |
| 运行器 / runner（μ 0.10，2 圈 / 2 laps） | q_c 1.0：6.302 s，界内，最大 \|n\| 0.116 m；q_c 15.6：7.530 s，0.051 m / inside |

### 8.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `reconcile` + `sweep_mu*` | 对账 4 圈 + 2 μ × 146 q_c = 292 圈，代码 `27cfbcb`（推送时 HEAD `f6d5e6e`，只多了 LEDGER）/ reconcile 4 laps + 292 sweep laps, code `27cfbcb` (pushed HEAD `f6d5e6e`, LEDGER only on top) | thesis-vm（15 个单线程任务 / 15 single-threaded jobs） | 1 + 2 × 7 | 2026-10-18 15:49 | finished 15:53 (15/15; 58-183 s per job); pulled; aggregated on the laptop; thesis-vm stopped 15:54 |

### 8.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录 / lap records | VM `~/thesis/output/formal/mpcc_contour_weight/<run>/laps.jsonl`; pulled `gce_results/thesis-vm/formal/mpcc_contour_weight/` |
| 汇总 / summary | `gce_results/thesis-vm/formal/mpcc_contour_weight/summary/{summary.json, table.csv, fig_qc_sweep.png}` |
| 重新汇总 / re-analysis | `python -m formal.mpcc_contour_weight.sweep --stage aggregate --root gce_results/thesis-vm/formal/mpcc_contour_weight` |

### 8.4 主要结果 / Headline results (start seed 0, one lap per point)

| μ | 界内 Inside 0.12 m | q_c = 1 | q_c = 10 | q_c = 30 | 最大 \|n\| (q_c 1 → 30) | 平均 \|n\| (q_c 1 → 30) |
|---|---|---|---|---|---|---|
| 0 | 146/146 | 11.179 s | 11.927 s | 12.794 s | 0.053 → 0.013 m | 0.014 → 0.005 m |
| 0.10 | 146/146 | 6.302 s | 7.312 s | 7.659 s | 0.116 → 0.036 m | 0.051 → 0.009 m |

**中文。** 对账：q_c = 10 与平台 μ-only 控制器逐位相同（两个 μ）。与 q_l 不同，q_c 对圈速有很强、接近单调的影响：μ 0.10 时圈速
≈ 6.42 + 0.383 ln q_c（与 ln q_c 相关 0.989），q_c 从 10 降到 1 快 1.01 s，全部在 0.12 m 内（q_c ≤ 2.4 时子步最大 \|n\| 越过 MPC 自己的
0.10 m 但未出赛道，步末 ≤ 0.097 m）；曲线上仍有小台阶（单步最大升 216 ms、降 100 ms）。μ 0.10 下有 24 圈横向加速度短暂超过 4 m/s²（共 68 步，
最大 4.12；软约束，只报告），集中在 q_c 1-6 和 10-15。μ = 0 时车速由初始猜测和热启动决定（0.68-0.77 m/s），q_c 越大越慢，没有实际意义。
μ 和 q_c 不是只通过比值 μ/q_c 起作用：比值相同的 (μ 0.2, q_c 10) 6.577 s 对 (μ 0.1, q_c 5) 7.010 s；(0.241, 10) 5.984 s 对 (0.1, 4.2) 6.943 s；
(0.35, 10) 5.217 s 对 (0.1, 2.8) 6.775 s（平台数据取自 §7 的 q_l = 1 圈），因为 μ 还要和固定的输入变化率代价、软约束罚款抗衡。求解失败：μ 0 52 圈共 57 次，
μ 0.10 18 圈共 19 次，都由回退接管。

**English.** Reconcile: q_c = 10 equals the platform's μ-only controller bitwise at both μ. Unlike q_l, q_c moves the lap strongly and
almost monotonically: at μ 0.10 lap ≈ 6.42 + 0.383 ln q_c (correlation with ln q_c 0.989); q_c 10 → 1 is 1.01 s faster, every lap inside
0.12 m (for q_c ≤ 2.4 the sub-step max \|n\| passes the MPC's own 0.10 m but not the track; step ends ≤ 0.097 m); small steps remain
(largest single rise 216 ms, drop 100 ms). At μ 0.10, 24 laps briefly exceed \|a_lat\| 4 m/s² (68 steps, max 4.12; soft, report only),
in q_c 1-6 and 10-15. At μ = 0 the speed comes from the initial guess and warm start (0.68-0.77 m/s) and falls with q_c; not a usable
controller. μ and q_c do not act through the ratio μ/q_c alone: equal ratios give (μ 0.2, q_c 10) 6.577 s vs (0.1, 5) 7.010 s; (0.241, 10)
5.984 vs (0.1, 4.2) 6.943; (0.35, 10) 5.217 vs (0.1, 2.8) 6.775 (platform laps from §7 at q_l = 1), because μ also works against the fixed
input-rate costs and slack penalties. Failed solves (fallback took over): μ 0 57 in 52 laps, μ 0.10 19 in 18 laps.

### 8.5 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-18 | 协议写成（正式圈之前）/ protocol written before any formal lap | Shuyan |
| 2026-10-18 | 运行完成并汇总；虚拟机已停 / runs finished and aggregated; VM stopped | 结果 / result |

---

## 9. MPCC 常数 (μ, q_c) 二维图 / MPCC constant (μ, q_c) map (`formal/mpcc_mu_qc_map/`)

**目的。** Shuyan 2026-10-18：(1) μ 0.10–0.35（步长 0.01，26 个）× q_c 1–30 对数网格（16 个）的常数二维扫描，只用 s = −2 起点；
(2) 用 20 个带扰动的验证起点复核，确认安全边界和最快的常数组合；supervisor 认为扰动只加在 n 上（赛车起点车头朝向和前后位置一致，
只有侧向误差不同）；(3) 再决定学几个参数：安全区域在某个方向上平滑就同时学 μ 和 q_c（q_c 是否用 ln q_c 等结果再定）；圈速主要只取决于
一个组合方向就只学那一个。只调 μ 的控制器不再作为参照（“当它不存在”）。

**Purpose.** Shuyan 2026-10-18: (1) constant map μ 0.10–0.35 (step 0.01, 26) × q_c 1–30 on a log grid (16) from s = −2 only;
(2) check on 20 perturbed validation starts to confirm the safe boundary and the fastest constant pair; the supervisor: perturb n only
(the race start has the same heading and longitudinal position, only the lateral offset differs); (3) then decide how many parameters
to learn. The μ-only controller is no longer a reference.

**协议 Protocol.** `formal/mpcc_mu_qc_map/PROTOCOL.md`。

| 项目 Item | 值 Value |
|---|---|
| 控制器 Controller | `formal/mpcc_contour_weight/qc.py`（平台 `z100_smooth_b0p10`；阶段 q_c n² + (s−θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ，终端 2 q_c n_N² + 2 (s_N−θ_N)²）|
| μ | 0.10, 0.11, …, 0.35（26）|
| q_c | 10^(k/10), k = 0…14，加 30：1, 1.2589, 1.5849, 1.9953, 2.5119, 3.1623, 3.9811, 5.0119, 6.3096, 7.9433, 10, 12.589, 15.849, 19.953, 25.119, 30（16）|
| 起点 Starts | seed0：s = −2、n = α = 0；val：种子 7000–7019，扰动半宽 (s, n, α) = (0, 0.02, 0)，n 与以前验证起点相同、α = 0 / same n as the earlier validation starts, α = 0 |
| 规则 Rules | track_012；安全组合 = 20/20；最快组合 = 通过多者优先，再比平均圈速 / safe = 20/20; fastest = most passes, then mean lap |
| 圈数 Laps | 416（seed0）+ 8320（val，整张网格 / whole grid）|

### 9.1 开跑前检查 / Pre-launch checks (2026-10-18, laptop)

| 检查 Check | 结果 Result |
|---|---|
| 运行器 val 分片（2 圈）/ runner, val | 种子 7000/7001：n0 0.01310 / 0.00955（与旧验证起点相同），α0 = 0；μ 0.10、q_c 1：6.342 / 6.242 s，界内 |
| 运行器 seed0 分片（2 圈）/ runner, seed0 | μ 0.35、q_c 25.1：5.816 s 出界（0.142 m）；q_c 30：5.860 s 界内 |
| 汇总、分析、画图（合成数据）/ aggregate, analysis, figure on synthetic data | 正常；合成等圈速线斜率 0.076、安全边界斜率 0.041 均被还原 / recovered |

### 9.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `seed0_*` → `val_*` | `chain.sh`（unit `exp-muqc-chain`）：先 16 片 seed0（416 圈），再 16 片 val（8320 圈）；代码 `851f5e2`（推送时 HEAD `87aebda`，只多了 LEDGER）/ code `851f5e2` (pushed HEAD `87aebda`, LEDGER only on top) | thesis-vm | 16 + 16 | 2026-10-18 16:08 | seed0 finished ~16:12, val finished 16:42 (each val shard 520 laps, 1767-1982 s); pulled; thesis-vm stopped 16:46 by this session (session thesis-27 restarted it for §10; see 9.5) |

### 9.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录 / lap records | VM `~/thesis/output/formal/mpcc_mu_qc_map/{seed0,val}_shard*/laps.jsonl`; pulled `gce_results/thesis-vm/formal/mpcc_mu_qc_map/` |
| 汇总 / summary | `gce_results/thesis-vm/formal/mpcc_mu_qc_map/summary/{summary.json, pairs.csv, fig_mu_qc_map.png}`（只有 seed0 的中间汇总 / seed0-only interim: `summary_seed0/`）|
| 重新汇总 / re-analysis | `python -m formal.mpcc_mu_qc_map.map --stage aggregate --root gce_results/thesis-vm/formal/mpcc_mu_qc_map` |

### 9.4 主要结果 / Headline results

**中文。** 对账：4 个组合在 s = −2 上的圈速与 §7、§8 逐位相同。seed0：416 组中 291 组在界内。验证（20 个只扰动 n 的起点）：270 组 20/20，
其中 242 组构成从 μ 0.10 起的连续安全区域，28 组是上方“筛子”区里的孤岛。连续安全上限：q_c 1-1.6 为 μ 0.20，q_c 2-8 为 0.22-0.23，
q_c 10-12.6 为 0.26，15.8-20 为 0.28，25 为 0.30，30 为 0.31。连续区域内圈速基本单调（μ 加 0.01 变慢 > 20 ms 的相邻对 11/226，q_c 升一格
变快 > 20 ms 的 15/219；同一组合 20 个起点间标准差中位数 16 ms），但不是二次曲面（R² 0.956，残差 RMS 113 ms）。主方向分析：λ2/λ1 = 0.054，
圈速主要取决于一个组合 μ − 0.068 ln q_c（单一组合解释 R² 0.938）；等圈速线的局部斜率 dμ/d ln q_c 随 q_c 变化（q_c < 2：0.035，2-8：0.056，
> 8：0.098），安全上限的平均斜率 0.031，比等圈速线平，所以沿安全边界圈速变化很大（q_c 30 处 6.61 s → q_c 2 处 5.57 s）。连续区域内最快：
(μ 0.22, q_c 2.0) 5.571 s（5.540-5.585），最大 \|n\| 0.117 m；其正上方 (0.23, 2.0) 0/20，最优点在悬崖边。按协议规则（通过数优先、再比平均圈速）
全网格最快为孤岛 (0.32, 3.98) 5.155 s（20/20），μ ± 0.01 的邻格有 0/20；孤岛集中在 μ 0.30-0.33、q_c 3-8（μ 0.31 一行 q_c 3.16-7.94 连续 5 格
20/20）。验证集 2480 圈出界全部在 s ≈ 7.8（弯 D 入口）。横向加速度（软约束，只报告）：(0.10, 10) 最大 3.9 m/s²、0 步超 4；(0.22, 2.0) 6.8 m/s²、
每圈 27/73 步超 4；孤岛 (0.32, 3.98) 9.0 m/s²、35/68 步；界内圈中 2577/5840 圈最大 \|a_lat\| > 4.5 m/s²。

**English.** Reconcile: four seed-0 laps equal §7/§8 bitwise. Seed 0: 291/416 inside. Validation (20 n-only starts): 270 pairs 20/20,
of which 242 form the contiguous safe region from μ 0.10 and 28 are islands in the sieve above it. Contiguous ceiling: μ 0.20 for q_c
1-1.6, 0.22-0.23 for 2-8, 0.26 for 10-12.6, 0.28 for 15.8-20, 0.30 at 25, 0.31 at 30. Inside it the lap is nearly monotone (raising μ by
0.01 slower by > 20 ms in 11/226 neighbour pairs, raising q_c one step faster by > 20 ms in 15/219; median start-to-start std 16 ms) but
not quadratic (R² 0.956, residual RMS 113 ms). Active subspace λ2/λ1 = 0.054: the lap depends mainly on μ − 0.068 ln q_c (R² 0.938 for
one combination); the local iso-lap slope dμ/d ln q_c varies (0.035 below q_c 2, 0.056 for 2-8, 0.098 above 8) and the ceiling is flatter
(0.031 on average), so the lap changes strongly along the safe boundary (6.61 s at q_c 30 to 5.57 s at q_c 2). Fastest contiguous pair:
(0.22, 2.0) 5.571 s (5.540-5.585), max \|n\| 0.117 m, with (0.23, 2.0) at 0/20 directly above. By the protocol rule the fastest pair is
the island (0.32, 3.98) 5.155 s (20/20) whose μ ± 0.01 neighbours include 0/20; the islands cluster at μ 0.30-0.33, q_c 3-8 (row μ 0.31 is
20/20 for five consecutive q_c 3.16-7.94). All 2480 validation exits at s ≈ 7.8 (corner D entry). Lateral acceleration (soft, report
only): (0.10, 10) max 3.9 m/s², none over 4; (0.22, 2.0) 6.8 m/s², 27 of 73 steps over 4 per lap; island (0.32, 3.98) 9.0 m/s², 35 of 68;
2577 of 5840 inside laps exceed 4.5 m/s².

### 9.5 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-18 | 协议写成（正式圈之前）；步骤 2 用整张网格而不是从单起点圈出的区域 / protocol written before any formal lap; step 2 drives the whole grid, not a region read off one start | 单起点有台阶；安全边界两侧都需要数据 / one start has steps; the boundary needs both sides |
| 2026-10-18 | 运行完成并汇总；16:46 本会话关机时会话 thesis-27 刚推送 §10 的代码，它随后重新开机（§10 的运行不受影响）/ runs finished and aggregated; this session stopped the VM at 16:46 just after session thesis-27 pushed the §10 code; thesis-27 restarted it (no §10 run affected) | 结果 / result |

---

## 10. MPCC SAC-FOP 不带成对损失（赛道边界平台）/ MPCC SAC-FOP without the pair loss on the track-bound platform (`formal/mpcc_track_bound/`, phase 3np)

**目的。** Shuyan 2026-10-18：论文里不再使用成对监督，只讨论 SAC-FOP 为什么没有稳定的优化效果、SAC-ZOP 为什么有。阶段 3
的 6 个 SAC-FOP 运行都带成对损失（权重 10），而阶段 3 的 150 个留出对里 115 个说"μ 高一点回报更高"
（`pairs3_gate/gate.json`），所以 μ 爬进筛子可能是成对损失推的。这里在同一平台上去掉成对损失重跑：两种 actor 各一个 seed，
10 万步，先看结果。

**Purpose.** Shuyan 2026-10-18: the thesis drops pair supervision and discusses only why SAC-FOP gives no stable improvement
and SAC-ZOP does. All six phase-3 SAC-FOP runs trained with the pair loss (weight 10), and 115 of the 150 phase-3 hold-out
pairs say a higher μ gives the higher return (`pairs3_gate/gate.json`), so the climb into the sieve may have been pushed by
the pair loss. This reruns SAC-FOP on the same platform without it: both actors, one seed each, 100 000 steps, results
first.

**协议 Protocol.** `formal/mpcc_track_bound/PROTOCOL.md` → "Phase 3np"（含预先写下的三种预测 / with the three predictions
written before any step）。

| 项目 Item | 值 Value |
|---|---|
| 代码 Code | `train3.py --algo fop --pair-weight 0 --steps 100000`；`launch.sh train3np` |
| 与阶段 3 SAC-FOP 的唯一区别 Only differences from phase-3 SAC-FOP | 成对损失权重 0（训练对仍加载但不采样，留出对每次验证照常打分，只作测量）；10 万步（原 5 万）；只跑 seed 0 / pair-loss weight 0 (training pairs loaded but never sampled; hold-out pairs still scored at every validation, as a measurement only); 100 000 steps (was 50 000); seed 0 only |
| 平台 Platform | `tune2_revised`：MPC 边界 0.10、松弛权重 100、tau_min 1e-3、q_c 10、q_l 1、SQP 上限 200 / MPC bound 0.10, slack weight 100, tau_min 1e-3, q_c 10, q_l 1, SQP limit 200 |
| μ | box [0.08, 0.40]，初值 0.10 / initial 0.10 |
| 训练 Training | 自动 α（初值 0.05，z 坐标目标熵 −2），lr_q 3e-4，lr_pi 1e-4（state）/ 1e-3（global），lr_α 3e-4，γ 0.995，τ 0.02，batch 64，buffer 40 000；出界 −600 并结束；fallback 不结束 / automatic α (0.05, target −2 in z), learning rates and schedule as phase 3; exit −600 and episode ends; fallback does not end it |
| 起点 Starts | 阶段 3 的训练和验证起点（n 和 α 都有抖动），不是 §9 只扰动 n 的起点 / phase-3 training and validation starts (n and α jitter), not §9's n-only starts |
| 验证 Validation | 第 0 步起每 5 000 步，20 个验证起点 7000–7019，`track_012` 和 `pass_012` / every 5 000 steps from step 0 |
| 运行 Runs | `p3_fop_nopair_state_seed0`、`p3_fop_nopair_global_seed0` |
| 机器 Machine | thesis-vm，两个同时跑，每个 4 个批量求解线程，都用 `taskset -c 8-15` 绑在 CPU 8–15（最多占 8 核，另外 8 核留给 Shuyan 的其他实验）/ both at once, 4 batch threads each, pinned to CPUs 8–15 (at most 8 cores) |
| 预计 Expected | 约 14 h（阶段 3 SAC-FOP 0.51 s/步），与其他任务共用 CPU 时更久 / about 14 h, longer while sharing CPUs |

### 10.1 开跑前检查 / Pre-launch checks (2026-10-18, laptop)

| 检查 Check | 结果 Result |
|---|---|
| 冒烟 smoke（两种 actor 各 760 步，`ALLOW_DIRTY`，草稿目录，3 个批量线程）/ smoke, both actors, 760 steps | 完成 / finished。第 0 步验证 20/20 `track_012`、7.314 s，20 圈的每个字段与 `p3_fop_{state,global}_seed0` 的第 0 步逐位相同（只有墙钟不同）/ step-0 validation 20/20, 7.314 s, every lap field bitwise equal to the phase-3 SAC-FOP step 0 (wall time aside)；未训练 critic 的留出准确率 0.404 对 VM 上的 0.409（一个对的符号不同，Intel 对 AMD 的浮点差）/ untrained-critic hold-out 0.404 vs 0.409 on the VM (one pair, Intel vs AMD floats)；`loss_log.csv` 里 `pair_loss` 为 nan、`pair_loss_weight` 0 / no pair loss computed；140 次 critic 更新、7 次 actor 更新（从第 700 步起）/ 140 critic and 7 actor updates；第 760 步 μ 0.1003 / 0.1002，20/20、7.315 s，留出准确率 0.255 / 0.260；笔记本 1.15 s/步 / laptop 1.15 s per step |

### 10.2 运行 / Runs

| 运行 Run | 机器 Machine | 代码 Code | 步数 Steps | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `p3_fop_nopair_state_seed0` | thesis-vm, CPUs 8–15（`taskset -cp` 已核对 / checked） | `b96d7d5`（2026-10-18 16:46 UTC 推送 / pushed） | 100 000 | 2026-10-18 16:48:23 | **stopped** 17:09:46 UTC at step ~2 500 (Shuyan); only the step-0 validation (20/20, 7.314 s, bitwise = phase 3); moved to `stopped_2026-10-18_phase3np_paused/`; manifest stays `running` |
| `p3_fop_nopair_global_seed0` | thesis-vm, CPUs 8–15（`taskset -cp` 已核对 / checked） | `b96d7d5`（2026-10-18 16:46 UTC 推送 / pushed） | 100 000 | 2026-10-18 16:48:23 | **stopped** 17:09:46 UTC at step ~2 500 (Shuyan); only the step-0 validation (20/20, 7.314 s, bitwise = phase 3); moved to `stopped_2026-10-18_phase3np_paused/`; manifest stays `running` |

**中文。** §9 结束后（16:45:58 UTC 没有活动的 §9 任务，32 个 manifest 都是 finished）才推代码；推送完成后 VM 在 16:46:06 被§9 的会话收尾时关掉（它已先取回 §9 结果），所以第一次启动失败，16:48 重新开机后启动。两个运行同时跑，CPU 0–7 留给其他实验。

**English.** The code was pushed only after section 9 had ended (no active section-9 units at 16:45:58 UTC, all 32 manifests finished); right after the push the section-9 session stopped the VM at 16:46:06 (its results already pulled), so the first launch failed; the VM was started again and both runs launched at 16:48. CPUs 0–7 are left for other experiments.

**停止 Stopped (2026-10-18 17:09:46 UTC).** Shuyan：先暂停，扫描 q_c 和 μ，再决定新的 SAC-FOP 学什么。正式运行不续跑，所以两个运行在第 ~2 500 步停止（只做过第 0 步验证），在虚拟机上挪到 `output/formal/mpcc_track_bound/stopped_2026-10-18_phase3np_paused/`，已取回到 `gce_results/thesis-vm/formal/mpcc_track_bound/stopped_2026-10-18_phase3np_paused/`（22 个文件，与虚拟机一致），不用于任何结论。以后要跑就用 `launch.sh train3np` 从头开始。/ Shuyan: pause, scan q_c and μ first, then decide what the new SAC-FOP learns. Formal runs are never resumed, so both were stopped at step ~2 500 (step-0 validation only), moved aside on the VM and pulled (22 files, same as the VM); not used for any conclusion. A later run starts from scratch with `launch.sh train3np`.

### 10.3 以前不带成对损失的 SAC-FOP / Earlier SAC-FOP runs without the pair loss (for comparison)

| 运行 Runs | 平台 Platform | 结果 Result |
|---|---|---|
| §3 `state_fixed_alpha_no_pair_seed{0,1}` | 旧平台：MPC 软边界 0.12、训练线 0.17 m、box [0.08, 0.14]、初值 0.10、α 固定 0.0025、10 万步 / old platform, MPC soft bound 0.12, 0.17 m training line, box [0.08, 0.14], α fixed 0.0025 | μ 1 万步内压到下沿（0.081–0.085），后期回到 0.090–0.092；5 个验证起点圈时 7.32–7.52 s（第 0 步 7.33）；留出对平衡符号准确率 0.14–0.52，绝大多数 < 0.5 / μ to the floor within 10 000 steps, later 0.090–0.092; laps 7.32–7.52 s (step 0 7.33); hold-out balanced sign accuracy 0.14–0.52, mostly below 0.5 |
| §5 E5b `e5b_seed{0,1}` | 旧平台，0.12 m 规则，骨架 + 网络修正 actor，box [0.105, 0.145] ± 0.01，初值 0.125，自动 α / old platform, 0.12 m rule, backbone + residual actor | μ 从 0.125 降到 0.102–0.106；挑中的检查点都是第 0 步；最后检查点测试 35/60、25/60；留出对准确率从约 0.5 降到 0.18–0.29 / μ 0.125 → 0.102–0.106; selected = step 0; last checkpoint 35/60 and 25/60 on test; sign accuracy fell from about 0.5 to 0.18–0.29 |

### 10.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-18 | 两个运行在第 ~2 500 步停止并挪开 / both runs stopped at step ~2 500 and moved aside | Shuyan：先扫描 q_c 和 μ / scan q_c and μ first |
| 2026-10-18 | 协议写成（任何步之前）；`train3.py` 加 `--pair-weight`（默认 10，阶段 3 不变），`launch.sh` 加 `train3np` / protocol written before any step; `--pair-weight` added (default 10 keeps phase 3), `train3np` launcher | Shuyan |

---

## 11. MPCC 常数 (μ, q_c) 二维图，所有软约束线性罚款 100 / MPCC (μ, q_c) map with all soft-constraint linear slack weights at 100 (`formal/mpcc_mu_qc_map_z100/`)

**目的。** Shuyan 2026-10-18（看了 §9 之后）：软约束的罚款要足够大才起约束作用，把 a_long、a_lat、D、δ 的线性罚款从 0.1 改成 100
（|n| 已是 100）；节点之间的超限先不管；求解失败不计，只看实际轨迹（track_012）；a_lat 不计入判定规则；先冒烟测试，再在新平台上用
16 核重画二维图，然后决定学一个还是两个参数、box 多大。

**Purpose.** Shuyan 2026-10-18 (after §9): soft constraints need large enough penalties to act as constraints; the linear slack weights
of a_long, a_lat, D, δ go from 0.1 to 100 (|n| already 100); inter-node excess not treated; solver failures not counted (track_012 on the
path); a_lat not ruled; smoke test, then the map again on the new platform with 16 cores, then decide one or two parameters and the box.

**协议 Protocol.** `formal/mpcc_mu_qc_map_z100/PROTOCOL.md`。

| 项目 Item | 值 Value |
|---|---|
| 控制器 Controller | `ctrl.py`：`qc.export_qc_ocp` 不变，之后 5 条软约束（a_long、a_lat、\|n\|、D、δ）线性罚款 zl = zu = 100，二次罚款 0.001 不变；回退 = 同一新平台在 (μ 0.10, q_c 10) 重解 |
| μ | §9 的 0.10-0.35（步长 0.01，26 个）+ 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 1.0, 1.2, 1.5, 2.0（共 36）|
| q_c | 同 §9（16 个）|
| 起点 Starts | 同 §9：seed0 + 种子 7000-7019（只扰动 n）|
| 圈数 Laps | 3 对账 + 576（seed0）+ 11 520（val）|

### 11.1 开跑前检查 / Pre-launch checks (2026-10-18, laptop)

| 检查 Check | 结果 Result |
|---|---|
| 旧罚款重现 §9 / old weights repeat §9 | (0.22, 1.9953) 5.5421196195 s、(0.32, 3.9811) 5.1629895040 s、(0.10, 10) 7.3116574463 s，逐位相同 / bitwise (3/3) |
| 新平台 seed0 33 圈（μ 0.10-1.2 × q_c 1-30）/ new platform, 33 seed-0 laps | 控制时刻 \|a_lat\| ≤ 3.99（仅一圈出界圈的一个节点 4.29），子步最大 4.33；求解失败 4 次（回退第 1 层）；μ 超过 0.35 圈速仍在变快（q_c 10：0.22 6.520 s，0.45 5.698，0.8 5.474，1.2 5.386）；出界只在高 μ、低 q_c：(0.6, 1)、(0.8, 1)、(1.2, 2) / a_lat ≤ 3.99 at control instants; laps still improve past 0.35; exits only at high μ with low q_c |
| 运行器 / runner（对账、val μ 2.0 两圈、seed0 两圈）| 正常；(2.0, 30) 5.276 s 界内 |
| 汇总与图（合成数据）/ aggregate and figure on synthetic data | 正常；合成等圈速线斜率 0.417、边界 0.5 被还原为 0.417 / 0.46 |

### 11.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `reconcile` → `seed0_*` → `val_*` | `chain.sh`（unit `exp-muqcz-chain`），代码 `baa9d33`（推送时 HEAD `1330918`，只多了 LEDGER）/ code `baa9d33` (pushed HEAD `1330918`, LEDGER only on top) | thesis-vm（16 核 / 16 cores） | 1 + 16 + 16 | 2026-10-18 17:21 | reconcile 3/3 bitwise; seed0 done ~17:25; val shards finished ~18:05-18:31 (2422-3967 s each, 720 laps); chain's wait loop ended early (log says 'val done 17:35', see 11.5), no result affected; VM left idle until 2026-10-18 23:17 UTC (the waiting session had ended), then pulled and stopped |

### 11.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录 / lap records | VM `~/thesis/output/formal/mpcc_mu_qc_map_z100/{reconcile,seed0_*,val_*}/`; pulled `gce_results/thesis-vm/formal/mpcc_mu_qc_map_z100/` |
| 汇总 / summary | `gce_results/thesis-vm/formal/mpcc_mu_qc_map_z100/summary/{summary.json, pairs.csv, fig_mu_qc_map.png}` |
| 重新汇总 / re-analysis | `python -m formal.mpcc_mu_qc_map_z100.map --stage aggregate --root gce_results/thesis-vm/formal/mpcc_mu_qc_map_z100` |

### 11.4 主要结果 / Headline results

**中文。** 对账 3/3 逐位相同。seed0：556/576 在界内。验证（20 个只扰动 n 的起点）：510/576 组 20/20，其中 497 组构成连续安全区域。
μ ≤ 0.35 的 416 组（§9 的整张网格）全部 20/20。连续安全上限：q_c 1 为 μ 0.35，1.26-3.16 为 0.40，3.98-5.01 为 0.50，6.31 为 0.60，
7.94-10 为 1.5，12.6 为 2.0，15.8 为 1.2，20-30 为 2.0（网格顶端）。上限之上多为部分通过（6-19/20，随起点而变），不再是 §9 那种全有全无的
筛子。连续区域内圈速平滑单调（μ 加一格变慢 > 20 ms 的 15/481，q_c 升一格变快 > 20 ms 的 17/459；起点间标准差中位数 19 ms）。主方向：
λ2/λ1 = 0.016，圈速主要取决于 ln μ − 0.45 ln q_c（单一组合 R² 0.962）；等圈速线斜率 d ln μ/d ln q_c：μ ≤ 0.35 中位数 0.41，μ > 0.35 中位数 0.55；
可见的安全边界斜率 0.55，与等圈速线近乎平行。沿可见边界圈速 5.68 s（q_c 1）→ 5.56 s（q_c 6.31）；q_c ≥ 7.94 时边界在网格之外。最快：
(μ 2.0, q_c 12.6) 5.297 s（20/20，网格顶端），前十都在 μ 1.2-2.0、q_c 8-30；μ ≤ 0.35 内最快 (0.35, 1) 5.680 s。界内 11 177 圈在控制时刻
\|a_lat\| 全部 ≤ 4.0（节点超限只出现在 32 圈出界圈里）。验证出界 343 圈：前几个弯（s < 4）191、弯 D（s 7.7-7.9）110、其他 42。求解失败
1681 次（全由回退接管；μ ≤ 0.35 每圈 0.11 次，μ 1-2 每圈 0.43 次）。与 §9 在双方都 20/20 的 270 组上比，新平台慢，中位数 153 ms（9-953 ms），
例如 (0.22, 2.0) 5.571 → 5.939 s，(0.32, 3.98) 5.155 → 5.771 s。

**English.** Reconcile 3/3 bitwise. Seed 0: 556/576 inside. Validation (20 n-only starts): 510/576 pairs 20/20, 497 contiguous. All 416
pairs with μ ≤ 0.35 (§9's whole grid) are 20/20. Contiguous ceiling: μ 0.35 at q_c 1, 0.40 for 1.26-3.16, 0.50 for 3.98-5.01, 0.60 at
6.31, 1.5 for 7.94-10, 2.0 at 12.6, 1.2 at 15.8, 2.0 (grid top) for 20-30. Above it most pairs pass partly (6-19/20, start-dependent), not
§9's all-or-none sieve. Inside, the lap is smooth and monotone (15/481 and 17/459 neighbour steps against the trend > 20 ms; median
start-to-start std 19 ms). Active subspace λ2/λ1 = 0.016: the lap depends mainly on ln μ − 0.45 ln q_c (R² 0.962 for one combination);
iso-lap slope d ln μ / d ln q_c median 0.41 for μ ≤ 0.35 and 0.55 above; the visible safe boundary has slope 0.55, nearly parallel to the
iso-lap lines; along it the lap goes 5.68 s (q_c 1) to 5.56 s (q_c 6.31); for q_c ≥ 7.94 the boundary lies beyond the grid. Fastest:
(μ 2.0, q_c 12.6) 5.297 s (20/20, grid top); the top ten are at μ 1.2-2.0, q_c 8-30; fastest with μ ≤ 0.35: (0.35, 1) 5.680 s. All 11 177
inside laps keep \|a_lat\| ≤ 4.0 at every control instant (node excesses only in 32 exit laps). 343 validation exits: first corners
(s < 4) 191, corner D (s 7.7-7.9) 110, other 42. 1681 failed solves, all taken by the fallback (0.11 per lap for μ ≤ 0.35, 0.43 for μ 1-2).
Against §9 on the 270 pairs safe in both, the new platform is slower by a median 153 ms (9-953 ms), e.g. (0.22, 2.0) 5.571 → 5.939 s,
(0.32, 3.98) 5.155 → 5.771 s.

### 11.5 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-18 | 协议写成（正式圈之前）；冒烟后 μ 网格扩展到 2.0 / protocol written before any formal lap; μ grid extended to 2.0 after the smoke test | Shuyan / Claude |
| 2026-10-19 | 运行完成并汇总。`chain.sh` 的等待循环用 `systemctl … \| grep -q .`，在 pipefail 下 grep 提前关管道会让 systemctl 报 broken pipe、循环提前结束（日志 17:35 的 'val done' 早于分片实际结束），结果不受影响；已改为 `[ -n "$(systemctl …)" ]`（本章和 §9 的 chain.sh）。等待会话中途结束，VM 空转到 23:17 UTC 才取回并关机 / runs finished and aggregated; the chain's wait loop (`systemctl … \| grep -q .` under pipefail) ended early on a broken pipe, no result affected, fixed in both chain.sh; the waiting session ended, so the VM idled until 23:17 UTC before the pull and stop | 结果、工具修复 / result, tooling fix |

---

## 12. MPCC 同时学 (μ, q_c)：SAC-FOP / SAC-ZOP，名义车 / MPCC learning (μ, q_c) with SAC-FOP and SAC-ZOP, nominal car (`formal/mpcc_two_param/`)

**目的。** Shuyan 2026-10-19（看了 §11 之后）：先不找 box 上限，用 SAC-FOP 和 SAC-ZOP 同时学 μ 和 q_c，只用名义车，看能不能学出随位置变化的
q_c 和 μ；在目前的 box 里还学不到的话，就按只学 μ 写论文。每种设置一个 seed（看学习趋势）；之后设计引入简易模型失配的实验。

**Purpose.** Shuyan 2026-10-19 (after §11): skip the box's upper end; let SAC-FOP and SAC-ZOP learn μ and q_c together on the nominal
car and see whether they learn a position-dependent q_c and μ; if not in the current box, the thesis is written with μ alone. One
seed per arm (trend); a simple model-mismatch experiment comes next.

**协议 Protocol.** `formal/mpcc_two_param/PROTOCOL.md`。

| 项目 Item | 值 Value |
|---|---|
| 平台 Platform | §11 的新平台（5 条软约束线性罚款 100，MPC 边界 0.10 m，smooth，SQP 200，精确 Hessian）/ §11's all-100 slack platform |
| 可学参数 Parameters | p = (ln μ, ln q_c)，μ = e^p₀，q_c = e^p₁；box μ ∈ [0.08, 2.0]、q_c ∈ [1, 30]；初值 (0.10, 10) / box and anchor |
| 阶段/终端代价 Costs | q_c n² + (s−θ)² + 0.005 dD² + 0.025 dδ² − μ v_θ；2 q_c n_N² + 2 (s_N−θ_N)² |
| 训练器 Trainers | train3 的：SAC-FOP（exp12 trainer，**不带成对损失**）、SAC-ZOP（熵在 z）；γ 0.995、τ 0.02、batch 64、buffer 40 000、lr_q 3e-4、lr_π 1e-4（state）/1e-3（global）、α₀ 0.05、目标熵 −2、5 万步 |
| 起点 Starts | 训练与验证都只扰动 n（U[−0.02, 0.02] m）；验证 7000-7019 共 20 个，每 5000 步一次 |
| 运行 Runs | fop_state_seed0（4 线程）、zop_state_seed0、zop_global_seed0 |
| 判据 Test | 最后检查点：圈内 p90−p10 ≥ 0.20 且起点间曲线相关 ≥ 0.80（ln μ 或 ln q_c）即“随位置变化”；一个 seed，只算趋势 |

### 12.1 开跑前检查 / Pre-launch checks (2026-10-19, laptop)

| 检查 Check | 结果 Result |
|---|---|
| 常数参数经两参数控制器 / constants through the two-parameter controller (seed 0) | 与 §11 相差 ≤ 3.4 ms：(0.10, 10) 7.4557 对 7.4591 s，(2.0, 12.59) 5.296303 对 5.296303，(0.35, 1) 5.6811 对 5.6793，(0.22, 2.0) 5.951077 对 5.951077（exp(float32(ln x)) 舍入，非逐位）|
| 第一次冒烟 / first smoke | μ 下界 0.10 等于初值，对齐时 atanh 为无穷，策略给出 NaN，每步由回退驾驶 → 下界改为 0.08，对齐函数拒绝边界上的锚点 / anchor on the box edge → NaN → lower end 0.08 |
| 第二次冒烟（ZOP 1500 步 ×2，FOP 900 步）/ second smoke | 第 0 步验证三者都 20/20、7.452 s、(0.100, 10.00)、失败圈 0；ZOP state 1500 步：μ 0.248、q_c 7.45、ln μ 圈内 spread 0.66（相关 0.99）、6.146 s；ZOP global：μ 0.105、q_c 8.73、7.351 s；FOP 900 步：7.416 s |

### 12.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|
| `fop_state_seed0`, `zop_state_seed0`, `zop_global_seed0` | `launch.sh`，代码 `5045be1`（推送时 HEAD `ac2c330`）/ code `5045be1` (pushed HEAD `ac2c330`) | thesis-vm（gce-autostop IDLE_MIN 20）| 2026-10-19 00:19 | SAC-ZOP both finished ~01:22 (3801 s); pulled to `gce_results/thesis-vm/formal/mpcc_two_param/` (no ckpts); SAC-FOP finished ~08:23 (29 051 s, 4 threads), pulled 08:26 with ckpts (67 MB) |

### 12.3 SAC-ZOP 结果（SAC-FOP 待完成）/ SAC-ZOP results (SAC-FOP pending)

**中文。** 随状态 actor（第 50 000 步）：20/20，5.274 s；ln μ 圈内 spread 0.233（起点间相关 0.96）、ln q_c 1.173（0.98）→ 按判据两者都
“随位置变化”。μ 与 q_c 在固定位置同时下降（s ≈ 1.45、2.2、3.5、5.3、6.4：μ 低到 1.27-1.52，q_c 低到 4.6-10），直道与弯 D（s 7.8-8.2）保持
高位（μ ≈ 1.9，q_c ≈ 24）；与 \|κ(s)\| 的相关：ln q_c −0.55、ln μ −0.32。每圈常数 actor：20/20，5.282 s，(μ 1.93, q_c 25.2)。随状态对每圈常数：
平均快 7.7 ms（逐起点 −38 至 +45 ms，20 个起点中 12 个更快），对二维图最好常数 (2.0, 12.6) 5.297 s 快 23 ms；一个 seed，不足以说有收益。
图 `gce_results/thesis-vm/formal/mpcc_two_param/summary/fig_zop_profiles_50000.png`。

**English.** State actor (step 50 000): 20/20, 5.274 s; within-lap spread ln μ 0.233 (start-to-start correlation 0.96), ln q_c 1.173
(0.98) -> both position dependent by the test. μ and q_c dip together at fixed positions (s ≈ 1.45, 2.2, 3.5, 5.3, 6.4: μ down to
1.27-1.52, q_c down to 4.6-10) and stay high on the straights and in corner D (s 7.8-8.2) (μ ≈ 1.9, q_c ≈ 24); correlation with
\|κ(s)\|: ln q_c −0.55, ln μ −0.32. Per-lap actor: 20/20, 5.282 s at (μ 1.93, q_c 25.2). State vs per-lap: 7.7 ms faster on average
(−38 to +45 ms per start, faster on 12 of 20), 23 ms faster than the map's best constant (2.0, 12.6) 5.297 s; one seed, not enough to
claim a gain.

### 12.3b SAC-FOP 结果 / SAC-FOP results (2026-10-19, pulled by the session rewriting Introduction/Background/Theory)

**中文。** 随状态 actor，第 50 000 步（最后一个检查点）：20 个验证起点中 14 圈在赛道内，合格圈平均 6.267 s（初值 7.452 s，快 1.19 s；
SAC-ZOP 随状态 5.274 s）；6 圈出界，出界位置 s = 3.88-4.54 m；12 圈中至少一步求解失败（fallback 接管）。几何平均 μ 0.338、q_c 4.28；
圈内 spread ln μ 2.665（起点间相关 0.97）、ln q_c 3.333（0.93）→ 按判据两者都“随位置变化”，但权重在 box 两端之间切换：ln μ 的
p10/p90 中位数 −2.30/0.33（μ ≈ 0.10/1.39），ln q_c 0.009/3.34（q_c ≈ 1.0/28）；23% 的步 μ < 0.12，28% 的步 q_c < 1.2，26% 的步
q_c > 25，7% 的步同时 μ > 1 且 q_c < 2（§11 二维图上方不合格的“高 μ、低 q_c”角落）；出界所在的 s 4.0-4.5 m 段 μ 中位数 0.80、
q_c 1.96。SAC-ZOP 随状态 actor 从不进入这个角落（μ 1.6-1.9）。各检查点：5k 7.349 s 20/20、10k 6.264 20/20、15k 7.591 20/20
（μ 0.092）、20k 6.906 20/20、25k 6.716 20/20、30k 6.636 18/20、35k 6.599 15/20、40k 6.518 19/20、45k 6.291 18/20、50k 6.267 14/20。
训练 618 个回合，31 个出界；墙钟 29 051 s（8.07 h，4 线程，0.58 s/步），SAC-ZOP 3 801 s（1 线程，0.076 s/步）。一个 seed。

**English.** State actor, step 50 000 (last checkpoint): 14 of 20 validation laps inside the track, mean 6.267 s over them (initial
7.452 s, 1.19 s faster; SAC-ZOP state 5.274 s); 6 exits at s = 3.88-4.54 m; 12 laps with at least one failed solve (fallback).
Geometric means μ 0.338, q_c 4.28; within-lap spread ln μ 2.665 (start-to-start correlation 0.97), ln q_c 3.333 (0.93) -> position
dependent by the test, but the weights switch between the ends of the box: median p10/p90 of ln μ −2.30/0.33 (μ ≈ 0.10/1.39), of
ln q_c 0.009/3.34 (q_c ≈ 1.0/28); 23 % of steps μ < 0.12, 28 % q_c < 1.2, 26 % q_c > 25, 7 % μ > 1 with q_c < 2 (the inadmissible
high-μ low-q_c corner of the §11 map); in s 4.0-4.5 m, where the exits occur, median μ 0.80 and q_c 1.96. The SAC-ZOP state actor
never enters that corner (μ 1.6-1.9). Checkpoints as in the Chinese paragraph. Training 618 episodes, 31 exits; wall time 29 051 s
(8.07 h, 4 threads, 0.58 s/step) against 3 801 s for SAC-ZOP (1 thread, 0.076 s/step). One seed.
Data / 数据：`gce_results/thesis-vm/formal/mpcc_two_param/fop_state_seed0/` (`val_log.csv`, `validation_*.json` laps and profiles, `train_episode_log.csv`, `timing.json`, `ckpts/`).

### 12.3c 判定与论文 / Verdict and thesis use (2026-10-19)

**中文。** SAC-ZOP 随状态 actor 学到了与赛道相关、可重复的随位置变化参数，并达到最好常数的水平；SAC-FOP 的随位置变化在 box 两端切换、
与曲率无关，并进入二维图上不合格的高 μ、低 q_c 角落。Shuyan 的规则（学不到就只写 μ）不触发。论文 Results 第 6 章与 Discussion 第 7 章已按
§9/§11/§7/§12 重写（6.3 `tab:r_learning`、6.4 `fig:r_schedule` 含 SAC-FOP 平均曲线、7.4 `sec:d_critic`）。thesis-vm 08:30 UTC 由本会话
确认无 exp-* 任务后关闭。

**English.** The SAC-ZOP state actor learned a track-related, repeatable position-dependent schedule at the best-constant level;
SAC-FOP's position dependence switches between the box ends without relation to curvature and enters the inadmissible high-μ low-q_c
corner of the map. Shuyan's fallback rule (write μ only) is not triggered. Thesis Results ch. 6 and Discussion ch. 7 rewritten on
§9/§11/§7/§12 (6.3 `tab:r_learning`, 6.4 `fig:r_schedule` with the SAC-FOP mean profile, 7.4 `sec:d_critic`). thesis-vm stopped at
08:30 UTC after checking that no exp-* unit was active.

### 12.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-19 | 协议写成（正式步之前）；每种设置 1 个 seed；μ 下界 0.10 → 0.08（冒烟发现锚点在边界上）/ protocol before any formal step; one seed per arm; μ lower end 0.08 | Shuyan / Claude |
| 2026-10-19 | 判定写入（12.3c）；论文第 6、7 章按本章重写；删去重复的 12.4 标题 / verdict (12.3c); thesis ch. 6-7 rewritten; duplicate 12.4 heading removed | 结果 / result |

---

## 13. MPCC 学习前的设计扫描：松弛权重 z 与代价权重逐个扫描 / MPCC design scans before learning: the slack weight z and the cost weights one at a time (`formal/mpcc_weight_screen/`)

**目的。** Shuyan 2026-10-21：为论文 Results 补充实验，在进入 SAC-FOP / SAC-ZOP 之前把 MPCC 和可学参数固定下来。
(1) 扫描软约束的线性松弛权重 z，选出合适的 z；(2) 把代价函数的各项权重挨个扫描，目的不是找各权重的最优值，而是说明
圈时和哪些权重有关，作为选 (μ, q_c) 为可学参数的理由。结果按实测报告，选哪些参数由 Shuyan 决定。

**Purpose.** Shuyan 2026-10-21: supplementary experiments for the Results chapter that fix the MPCC and its learnable
parameters before SAC-FOP / SAC-ZOP. (1) Scan the linear slack weight z of the soft constraints and choose z; (2) scan each
cost weight one at a time, not to find each optimum but to show which weights the lap time depends on, as the reason for
learning (μ, q_c). Reported as measured; the choice of learnable parameters stays Shuyan's.

**协议 Protocol.** `formal/mpcc_weight_screen/PROTOCOL.md`（正式圈之前写成 / written before any formal lap）。

| 项目 Item | 值 Value |
|---|---|
| 平台 Platform | §11 的平台（MPC 边界 0.10 m，smooth，SQP 200，精确 Hessian，平移热启动，N 20 / 2 s，控制步 0.1 s，5 个 0.02 s 子步，名义车）/ §11's platform |
| 控制器 Controller | `ctrl_w.py`：p_global = (μ, q_c, q_l, k_D, k_δ)；阶段 q_c n² + q_l (s−θ)² + k_D·0.005 dD² + k_δ·0.025 dδ² − μ v_θ，终端 2 q_c n_N² + 2 q_l (s_N−θ_N)²；r_D = 0.005 k_D，r_δ = 0.025 k_δ；5 条软约束（a_long、a_lat、\|n\|、D、δ）线性松弛权重 z 编译进求解器（每个 z 一个库），二次 0.001；回退 = §11 的 ctrl.py 在同一 z、(μ 0.10, q_c 10) 重解 |
| 名义权重 Nominal | μ 0.10、q_c 10、q_l 1、r_D 0.005、r_δ 0.025（leap-c MPCC 默认值 / leap-c defaults） |
| 起点 Starts | seed 0 + 7000-7019（只扰动 n，同 §11）/ as §11 |
| 判定 Rule | track_012；一个格子 20/20 验证圈在界内 = 合格，圈时 = 20 圈平均 / a cell is admissible if 20/20 inside; lap = mean of 20 |
| A 部分 Part A | z ∈ 10^(k/2), k = −4…8（0.01 … 10 000，13 个；0.1 = leap-c 默认，100 = §11 起的平台）× (μ, q_c) ∈ {0.10, 0.20, 0.35, 0.60, 1.0, 2.0} × {1, 3.1623, 10, 30}（24 组，都在 §11 网格上）× 21 起点 = 6552 圈 |
| z* 规则 Rule (pre-registered) | 从某个 z 起每个更大的网格 z 都满足：(a) 合格圈在控制时刻 \|a_lat\| ≤ 4.04；(b) 在 z 与 10 000 都合格的组合上平均圈时相差 ≤ 20 ms。z* ≤ 100 则平台保留 100，否则先报 Shuyan / z* ≤ 100 keeps 100, otherwise report to Shuyan first |
| B 部分 Part B | 三个基点（z 100）：initial (0.10, 10)、middle (0.45, 10)、best (2.0, 12.5893)；μ、q_c、q_l、r_D、r_δ 逐个乘 10^(k/10)，k = −10…10（0.1 … 10 倍，21 个），其余不变；基点每个基点只跑一次；3 × 101 × 21 = 6363 圈 |
| B 报告 Reported | 每个基点、每个权重：21 个倍数上的平均圈时与合格数曲线；合格倍数上的圈时跨度、相对基点的最大收益和最大损失、k −3…3 的局部斜率 d lap / d ln w、与 ln w 的 Spearman 相关；q_l 另报规划领先量与 2 s 规划进度；不设自动阈值 |

### 13.1 开跑前检查 / Pre-launch checks (2026-10-21, laptop)

| 检查 Check | 结果 Result |
|---|---|
| z 100、名义 q_l/r_D/r_δ 对 §11 seed0 | (0.10, 10) 7.4590595049、(2.0, 12.5893) 5.2963032271、(0.35, 1) 5.6793194652 s，逐位相同 / bitwise (3/3) |
| 松弛量下限 / slack floor | z 100 时不需要放松的约束松弛量停在 1.0e-4 = tau_min/(dt·z) = 1e-3/(0.1·100) |
| 代价权重探测（seed 0，非正式）/ cost probe (seed 0, not formal) | (0.10, 10)：r_D ×0.1/×10 → 7.179/7.878 s，r_δ → 7.315/11.636 s，q_l → 7.448/7.456 s（名义 7.459）；(2.0, 12.59)：r_D → 5.204/5.588，r_δ → 5.271（出界）/5.326，q_l → 5.250（出界）/5.271（出界）（名义 5.296） |
| z 探测（seed 0，非正式）/ z probe | (0.10, 10)/(2.0, 12.59)/(0.6, 1)：z 0.01 全出界（(0.10, 10) 控制时刻 \|a_lat\| 13.9）；0.1：7.286/出界（50 次求解失败）/出界；1：7.435/出界/出界；10：7.452/出界/出界；100：7.459/5.296/出界；1000：7.456/5.297/出界；10 000：7.453/5.328/5.685 界内 → 合格集合在 z > 100 时可能还在扩大 / the admissible set may still grow above 100 |
| 内存 / memory | 一个进程重建 6 个 z 的求解器常驻 2.3 GB，不随重建增长；任务上限 4 GB / no growth per rebuild; 4 GB cap |
| 运行器 / runner（ALLOW_DIRTY，临时输出，cost 0/2000，4 圈）| 正常，manifest finished；汇总与图在合成数据上正常 / runs; aggregate and figures checked on synthetic records |

### 13.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 分片 Shards | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `reconcile` → `slack_*` → `cost_*` | `chain.sh`（unit `exp-wscreen-chain`），代码 `1158ad5`；gce-autostop IDLE_MIN 20；VM 对账 3/3 逐位相同 / code `1158ad5`; VM reconcile 3/3 bitwise | thesis-vm（16 核，单线程任务 / 16 cores, single-threaded jobs） | 1 + 16 + 16（轮转分片 / round robin） | 2026-10-21 15:12 | finished 17:14（32/32 分片 finished，6552 + 6363 圈）；VM 17:34 空闲自动关机；18:2x 因 europe-north1-a 无 T2D 资源（ZONE_RESOURCE_POOL_EXHAUSTED，t2d-16 与 t2d-4 都不行）临时改 e2-standard-4 开机只为取回，取回后关机并改回 t2d-standard-16 / finished 17:14 (32/32 shards); VM auto-stopped 17:34; restarted as e2-standard-4 only to pull (no T2D capacity), stopped, machine type restored to t2d-standard-16 |

### 13.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录 / lap records | VM `~/thesis/output/formal/mpcc_weight_screen/{reconcile,slack_shard*,cost_shard*}/`; pulled `gce_results/thesis-vm/formal/mpcc_weight_screen/` |
| 汇总 / summary | `gce_results/thesis-vm/formal/mpcc_weight_screen/summary/{summary.json, slack_cells.csv, cost_cells.csv, fig_slack_scan.png, fig_cost_scan.png}` |
| 重新汇总 / re-analysis | `python -m formal.mpcc_weight_screen.screen --stage aggregate --root gce_results/thesis-vm/formal/mpcc_weight_screen` |

### 13.3b 主要结果 / Headline results

**对账 Reconcile.** 3/3 seed-0 逐位相同（VM）；A 部分 z = 100 的 504 圈中 499 圈与 §11 逐位相同，另 5 圈全在 §11 合格边界之外的组合
（(0.6, 1)、(1.0, 1)、(0.6, 3.16)），起点 7003 只差 2e-9 s，说明是浮点差在混沌区放大（其中一圈由界内变出界）/ 499/504 laps at z = 100
bitwise = §11; the other 5 are at pairs beyond §11's admissible boundary, where a 2e-9 s difference grows.

**A 部分（z）/ Part A (z).**

| z | 合格组合 Admissible pairs (of 24) | 合格圈控制时刻最大 \|a_lat\| | 控制时刻最大 \|n\| | 每圈求解失败 Failed solves/lap | 每步 SQP / 求解 ms | 与 z = 100 的圈时差（共同合格组合）median / max |
|---|---|---|---|---|---|---|
| 0.01 | 2 | 29.2 | 0.119 | 26.3 | 100 / 180 | — |
| 0.1（leap-c 默认）| 3 | 15.3 | 0.116 | 20.8 | 90 / 150 | — |
| 1 | 4 | 4.002 | 0.120 | 11.5 | 77 / 123 | — |
| 10 | 9 | 3.991 | 0.120 | 3.85 | 51 / 73 | — |
| 31.6 | 14 | 3.995 | 0.118 | 0.64 | 37 / 48 | +0.1 / 49 ms |
| 100 | 17 | 3.998 | 0.110 | 0.27 | 34.5 / 44 | 0 |
| 316 | 18 | 3.999 | 0.106 | 0.27 | 34.4 / 46 | +0.1 / 89 ms |
| 1000 | 17 | 4.000 | 0.102 | 0.29 | 34.4 / 50 | +0.9 / 97 ms |
| 3162 | 17 | 4.000 | 0.101 | 0.29 | 34.0 / 55 | +1.3 / 98 ms |
| 10 000 | 20 | 4.000 | 0.105 | 0.35 | 34.4 / 62 | +28.8 / 177 ms |

**中文。** 预先登记的 z* 规则（以 z = 10 000 为参照，圈时差 ≤ 20 ms）给出 z* = 10 000 > 100 → 按协议先报 Shuyan，平台暂不改。原因：
圈时在 z = 100-3162 形成平台（相对 z = 100 中位数差 ≤ 1.3 ms，316 与 1000 之间最大 24 ms），而 z = 10 000 是另一个状态：节点上的规划相同
（规划松弛都在内点下限 0.01/z），但节点之间的子步 |n| 更小（如 (1.0, 10) 0.110 对 0.118 m），激进组合慢 50-150 ms，多 3 个合格组合，
求解时间 +40 %。z ≤ 0.1 时约束被拿去换速度（控制时刻 |a_lat| 15-29 m/s²）；z ≥ 1 起 |a_lat| 在控制时刻 ≤ 4.003；合格组合随 z 增大到 100
附近才进入平台；z ≥ 100 时 79-92 % 合格圈的最大规划松弛在下限 3 倍以内（z 31.6 为 66 %）。
**English.** The pre-registered z* rule (reference z = 10 000, laps within 20 ms) gives z* = 10 000 > 100 → reported to Shuyan, platform not
changed. Laps form a plateau over z = 100-3162 (median difference to z = 100 ≤ 1.3 ms; 316 vs 1000 max 24 ms); z = 10 000 is another regime:
same plans at the nodes (plan slacks at the interior-point floor 0.01/z) but smaller inter-node |n| (e.g. (1.0, 10) 0.110 vs 0.118 m),
50-150 ms slower on aggressive pairs, 3 more admissible pairs, solve time +40 %. z ≤ 0.1 trades the constraints for speed (|a_lat| 15-29
m/s² at control instants); from z = 1 on |a_lat| ≤ 4.003 at control instants; admissible pairs reach the plateau near 100; for z ≥ 100,
79-92 % of admissible laps have their largest plan slack within 3× the floor (66 % at 31.6).

**B 部分（代价权重）/ Part B (cost weights).** 合格倍数上 / over admissible factors:

| 基点 Base（圈时 lap）| 权重 Weight | 合格倍数 Adm. (of 21) | 圈时跨度 Span [s] | 最大收益 Best gain [s] | 最大损失 Loss [s] | 局部斜率 Local slope [s per ln w] |
|---|---|---|---|---|---|---|
| initial (0.10, 10), 7.451 s | μ | 21 | 5.28 | 2.04 (×10) | 3.24 | −1.16 |
| | q_c | 21 | 1.53 | 0.91 (×0.1) | 0.62 | +0.37 |
| | q_l | 21 | 0.013 | 0.01 | 0.003 | −0.001 |
| | r_D | 21 | 0.70 | 0.27 (×0.1) | 0.42 | +0.14 |
| | r_δ | 21 | 4.30 | 0.11 (×0.1) | 4.18 (×10) | +0.16 |
| middle (0.45, 10), 5.701 s | μ | 19 | 3.22 | 0.46 (×5) | 2.76 | −0.68 |
| | q_c | 15 | 1.23 | 0.06 | 1.17 | +0.35 |
| | q_l | 21 | 0.043 | 0.005 | 0.038 | 0.000 |
| | r_D | 18 | 0.52 | 0.16 (×0.16) | 0.36 | +0.09 |
| | r_δ | 21 | 0.37 | 0.015 | 0.36 | +0.06 |
| best (2.0, 12.6), 5.297 s | μ | 12 | 1.68 | 0.07 (×1.26) | 1.61 | — |
| | q_c | 11 | 0.71 | 0 | 0.71 | — |
| | q_l | 6 | 0.07 | 0.05 | 0.02 | — |
| | r_D | 13 | 0.23 | 0.11 (×0.13) | 0.12 | — |
| | r_δ | 6 | 0.07 | 0.02 | 0.05 | — |

**中文。** 两个能定义局部斜率的基点上，斜率排序都是 μ > q_c > 两个变化率权重 > q_l（初值点 1.16 / 0.37 / 0.16、0.14 / 0.001；中间点
0.68 / 0.35 / 0.09、0.06 / 0.000）；μ 和 q_c 是两个方向都起作用的权重。r_δ 单向：调大只会变慢（×10 慢 4.18 s，平均车速 1.13 → 0.73 m/s），
调小最多快 0.11 s。r_D 双向但较小；在最好常数点降低 r_D 仍可快 0.11 s（×0.13，5.19 s，20/20），是 μ 和 q_c 之外剩下的最大单项收益。
q_l 是规范自由度（新平台：规划领先量 / (μ/4q_l) 中位数 1.03 / 1.00 / 0.93，2 s 规划进度变化 ≤ 0.4 %）。最好常数点在合格边界上：任何
权重（连 q_l）改变都会让部分起点出界，所以那里没有局部斜率。
**English.** At both bases with a local slope, the order is μ > q_c > the two rate weights > q_l (initial 1.16 / 0.37 / 0.16, 0.14 / 0.001;
middle 0.68 / 0.35 / 0.09, 0.06 / 0.000); μ and q_c act in both directions. r_δ is one-sided: raising it only slows the car (×10 +4.18 s,
mean speed 1.13 → 0.73 m/s), lowering it gains at most 0.11 s. r_D acts both ways but less; at the best constant pair lowering it still
gains 0.11 s (×0.13, 5.19 s, 20/20), the largest single-weight gain left there. q_l is a gauge (new platform: planned lead over μ/(4 q_l)
median 1.03 / 1.00 / 0.93, planned 2 s progress within 0.4 %). The best constant pair lies on the admissible boundary: changing any weight,
q_l included, makes some starts exit, so no local slope exists there.

### 13.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-21 | 协议写成（正式圈之前）/ protocol written before any formal lap | Shuyan / Claude |
| 2026-10-21 | 运行完成并汇总；z* = 10 000 > 100，按协议先报 Shuyan / runs finished and aggregated; z* = 10 000 > 100, reported to Shuyan per protocol | 结果 / result |

---

## 14. MPCC 常数 (μ, q_c) 二维图：五条软约束 z = 0.1 与 z = 100，μ 均匀网格 / MPCC constant (μ, q_c) map at z = 0.1 and z = 100 on all five soft constraints, uniform μ grid (`formal/mpcc_mu_qc_map_two_z/`)

**目的。** Shuyan 2026-10-25：论文里删去"只在赛道约束 |n| 上用 z = 100"（§9）这个对比点；二维图的 (a) 换成五条软约束都用 leap-c 默认 z = 0.1
的结果，(b) 是五条都用 z = 100，(c) 是 (b) 中 20/20 合格组合的平均圈时；三张图用同一条均匀的 μ 轴，0.10 到 2.00、步长 0.05，不留未评估的区域；
热图画法和其他配置与之前（§11）相同。只做实验和画图，不改论文文本。

**Purpose.** Shuyan 2026-10-25: the comparison with z = 100 on |n| alone (§9) leaves the thesis; panel (a) of the map figure becomes the
map with the leap-c default z = 0.1 on all five soft constraints, (b) z = 100 on all five, (c) the mean lap of the pairs admissible in (b);
one uniform μ axis 0.10–2.00 in steps of 0.05, nothing unevaluated; heat-map style and every other setting as before (§11). Experiment
and figure only; the thesis text is not changed.

**协议 Protocol.** `formal/mpcc_mu_qc_map_two_z/PROTOCOL.md`（正式圈之前写成 / written before any formal lap）。

| 项目 Item | 值 Value |
|---|---|
| 控制器 Controller | §11 的 `ctrl.py` 不变：`Z100Planner(mu, slack_l1=z)`（MPC 边界 0.10 m，smooth，SQP 200，精确 Hessian，平移热启动；μ 编译进求解器，q_c 为运行时参数）；回退 = 同一 z 下 (μ 0.10, q_c 10) 重解 / §11's ctrl.py unchanged; fallback on the same z |
| z | 0.1、100，五条软约束（a_long、a_lat、\|n\|、D、δ）相同；二次 0.001 / same on all five; quadratic 0.001 |
| μ | 0.10, 0.15, …, 2.00（39 个 / 39 values） |
| q_c | §11 的 16 个（10^(k/10), k = 0…14，以及 30）/ §11's 16 values |
| 起点 Starts | seed 0 + 7000–7019（只扰动 n，同 §11）/ as §11 |
| 判定 Rule | track_012；20/20 验证圈在界内 = 合格 / admissible = 20/20 inside |
| 圈数 Laps | 2 × 39 × 16 × 21 = 26 208（+ 3 对账 / reconcile） |
| 分工 Work split | 78 个 (z, μ) 块，每块 16 q_c × 21 起点；16 个进程从共享 claims 目录按"最重先领"取块 / 78 (z, μ) blocks claimed from a shared directory, heaviest first |

### 14.1 开跑前检查 / Pre-launch checks (2026-10-25, laptop)

| 检查 Check | 结果 Result |
|---|---|
| z = 100 seed0 对 §11 / vs §11 | (0.10, 10) 7.4590595049、(2.0, 12.5893) 5.2963032271、(0.35, 1) 5.6793194652 s，逐位相同 / bitwise (3/3) |
| 任务队列小运行 / claim-queue run（ALLOW_DIRTY，临时输出，2 块 × 1 q_c × 2 起点） | 正常，manifest finished；z 0.1、μ 2.0 每圈 60–77 s、求解失败 53–58 次 / works; z 0.1 at μ 2.0 60–77 s per lap |
| 估计 / estimate | z = 0.1 约 107 核小时，z = 100 约 16 核小时，16 核约 7.7 h / ~7.7 h on 16 cores |

### 14.2 运行 / Runs

| 阶段 Stage | 内容 Content | 机器 Machine | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|
| `reconcile` → `run_shard*` | `chain.sh`（unit `exp-maptwoz-chain`），代码 `446c859`；VM 对账 3/3 逐位相同；gce-autostop IDLE_MIN 20 / code `446c859`; VM reconcile 3/3 bitwise | thesis-vm（16 核 / 16 cores） | 2026-10-25 15:16 | finished 23:18（16/16 分片 finished，26 208 圈，78 块）；23:37 空闲自动关机；10-26 00:4x 开机取回并关机（监视脚本 19:46 因 ssh 连续失败提前退出，不影响运行）/ finished 23:18 (16/16, 26 208 laps); auto-stopped 23:37; pulled 10-26 and stopped |

### 14.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 每圈记录 / lap records | VM `~/thesis/output/formal/mpcc_mu_qc_map_two_z/{reconcile,run_shard*}/`; pulled `gce_results/thesis-vm/formal/mpcc_mu_qc_map_two_z/` |
| 汇总 / summary | `gce_results/thesis-vm/formal/mpcc_mu_qc_map_two_z/summary/{summary.json, pairs.csv}` |
| 图 / figure | `thesis-paper/figure/results/fig_weight_maps_two_z.pdf`（`make_two_z_map_figure.py`） |
| 重新汇总 / re-analysis | `python -m formal.mpcc_mu_qc_map_two_z.map2 --stage aggregate --root gce_results/thesis-vm/formal/mpcc_mu_qc_map_two_z` |

### 14.3b 主要结果 / Headline results

**对账 Reconcile.** seed0 3/3 逐位相同（笔记本与 VM）；与 §11 重合的 16 个 μ 值上 z = 100 的 5376 圈中 5375 圈逐位相同，唯一不同的一圈是
(0.6, 1) 起点 7001（在合格边界 0.35 之外；两次都在界内，5.454 对 5.892 s）/ 5375 of 5376 shared z = 100 laps bitwise = §11; the one
difference is at (0.6, 1), start 7001, outside the admissible boundary.

| 指标 Measure | z = 0.1（五条都用）| z = 100（五条都用）|
|---|---|---|
| 合格组合 Admissible pairs (of 624) | 15 | 366 |
| 连续区域 / 孤立 Contiguous / isolated | 13 / 2 | 291 / 75 |
| 不合格组合中 0/20 的 / 部分合格 Non-admissible 0/20 / partial | 139 / 470（0–19 圈）| 0 / 258（5–19 圈）|
| μ ≤ 0.35 的组合合格 Pairs with μ ≤ 0.35 admissible | 13 of 96 | 96 of 96 |
| 界内验证圈 / 出界 Inside / exit laps (of 12 480) | 3634 / 8846 | 11 039 / 1441 |
| 界内圈中控制时刻 \|a_lat\| > 4 Inside laps with \|a_lat\| > 4 at a control instant | 3214（88 %），最大 15.7 | 0，最大 3.999 |
| 每圈求解失败 Failed solves per lap | 32.1 | 0.30 |
| 连续区域上限（q_c = 1, 2, 10, 30）Contiguous ceiling | 无（q_c < 10）, —, 0.10, 0.25 | 0.35, 0.40, 1.25, 2.0 |
| 最快合格组合 Fastest admissible pair | (1.05, 30) 6.659 s（\|a_lat\| 10.1）| (1.85, 25.12) 5.281 s（std 2 ms）|

**中文。** z = 0.1 时 624 个组合只有 15 个合格（13 个在 μ ≤ 0.25、q_c ≥ 10 的一小块），139 个组合 20 圈全部出界，界内圈中 88 % 在控制时刻横向加速度超过
4 m/s²；z = 100 时 366 个合格，没有一个组合 20 圈全出界，界内圈没有一圈超限。z = 100 的连续合格上限：q_c 1 为 0.35，1.26-3.16 为 0.40，3.98-5.01
为 0.55，6.31 为 0.65，7.94 为 1.35，10 为 1.25，12.6 为 1.7，15.8 为 1.45，20 为 1.5，25.1 和 30 为 2.0；μ 网格比 §11 细（0.05），高 μ 处多出
75 个孤立合格组合（§11 为 13）。新的最快组合 (1.85, 25.12) 5.281 s 比 §11 的 (2.0, 12.59) 5.297 s 快 16 ms（后者在新图中排第 10）。
**English.** At z = 0.1 only 15 of 624 pairs are admissible (13 in a patch μ ≤ 0.25, q_c ≥ 10), 139 pairs lose all 20 laps and 88 % of
the inside laps exceed |a_lat| 4 m/s² at a control instant; at z = 100, 366 are admissible, no pair loses all 20, and no inside lap
exceeds the limit. Contiguous ceilings at z = 100 as listed; the finer μ grid shows 75 isolated admissible pairs at high μ (13 in §11).
The new fastest pair (1.85, 25.12), 5.281 s, is 16 ms faster than §11's (2.0, 12.59), 5.297 s (10th in the new map).

### 14.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-25 | 协议写成（正式圈之前）/ protocol written before any formal lap | Shuyan / Claude |
| 2026-10-26 | 运行完成、取回、汇总、出图；VM 已关 / finished, pulled, aggregated, figure drawn; VM stopped | 结果 / result |

---

## 15. MPCC SAC-FOP 训练到 10 万步：随状态 actor 与每圈常数 actor / MPCC SAC-FOP to 100 000 steps: state-dependent and per-lap actor (`formal/mpcc_two_param/`, supplement)

**目的。** Shuyan 2026-10-26（写 Results 6.3-6.4 的 SAC-FOP 部分时）：(1) 随状态的 SAC-FOP 其余配置与 §12 完全相同，只把训练步数加长到 10 万步，
看更长的训练能不能改善它；(2) 补一个每圈一组常数 (μ, q_c) 的 SAC-FOP（同 §12 的每圈常数 SAC-ZOP actor），10 万步，其余配置与 §12 相同。
先不画图；看了数字再决定 `fig:r_schedule` 和 `fig:r_learning` 改不改、怎么改。

**Purpose.** Shuyan 2026-10-26, while writing the SAC-FOP part of Results 6.3-6.4: (1) the state-dependent SAC-FOP with everything as
in §12 except 100 000 training steps, to see whether longer training improves it; (2) the per-lap SAC-FOP actor (one constant (μ, q_c)
per lap, as §12's per-lap SAC-ZOP actor), 100 000 steps, everything else as in §12. No figures first; from the numbers she decides
whether and how `fig:r_schedule` and `fig:r_learning` change.

**协议 Protocol.** `formal/mpcc_two_param/PROTOCOL.md`，"Supplement 2026-10-26" 一节（任何一步之前写成 / written before any step）。
分析脚本 / analysis script `formal/mpcc_two_param/fop100k.py`（`--stage compare`、`--stage summary`）；启动 / launcher `launch_fop100k.sh`。

| 项目 Item | 值 Value |
|---|---|
| 平台、参数、box、初值 Platform, parameters, box, anchor | 同 §12：五条软约束 z = 100，MPC 边界 0.10 m，smooth，SQP 200；p = (ln μ, ln q_c)，μ ∈ [0.08, 2.0]、q_c ∈ [1, 30]；初值 (0.10, 10) / as §12 |
| 训练器 Trainer | §12 的 SAC-FOP（exp12 trainer，不带成对损失，熵在 z）；γ 0.995、τ 0.02、batch 64、buffer 40 000、lr_q 3e-4、lr_α 3e-4、α₀ 0.05、目标熵 −2 / as §12 |
| 运行 Runs | `fop_state_seed0_100k`：随状态 actor（MLP 3 × 256，lr_π 1e-4）；`fop_global_seed0_100k`：每圈常数 actor（4 个标量，每回合锁定一次抽样，lr_π 1e-3，同每圈常数 SAC-ZOP）/ state actor; per-lap actor |
| 步数 Steps | 100 000（§12 为 50 000）；seed 0；4 个批量线程 / 4 batch-solver threads |
| 起点、验证 Starts, validation | 同 §12：训练只扰动 n（U[−0.02, 0.02] m）；验证 7000-7019，每 5000 步一次（共 21 次），track_012 / as §12 |
| 报告 Reported | 最后一个检查点（100 000）；其余检查点只列出不挑选；12.3b 的统计量按同样定义（`fop100k.py` 在 50k 旧运行上逐个复现了论文 6.4 的数字）/ last checkpoint; 12.3b statistics with the same definitions (the script reproduces Results 6.4's numbers on the 50k run) |
| 对账 Reconcile | 同 seed、同代码、同机型 → `fop_state_seed0_100k` 前 5 万步应与 `fop_state_seed0` 逐位相同（验证 0-50 000 每圈、`train_episode_log.csv` 每行）/ first 50 000 steps must repeat `fop_state_seed0` bitwise |

### 15.1 开跑前检查 / Pre-launch checks (2026-10-26, laptop)

| 检查 Check | 结果 Result |
|---|---|
| 共享代码 / shared code | `git diff 5045be1 HEAD` 只新增 §13、§14 的文件夹，`train2.py`、`ctrl2.py`、train3、exp12、leap-c 均未改；`train_steps` 只决定何时停止（`leap_c/trainer.py:226`）/ only new folders since `5045be1`; train_steps only ends the loop |
| 分析脚本自检 / analysis script self-check | 旧运行与自身对比：11 个检查点 220/220 圈、618/618 训练回合逐位相同；summary 在旧 50k 检查点上给出 μ 近下/上界 8.7 %/6.7 %、q_c 24.3 %/25.8 %、μ < 0.12 23.4 %、q_c < 1.2 27.6 %、q_c > 25 26.2 %、高 μ 低 q_c 7.2 %、曲率相关 +0.042/−0.142、s 4.0-4.5 m 中位数 0.795/1.961，与论文 6.4 一致 / matches Results 6.4 |
| 冒烟 smoke（每圈常数 SAC-FOP，800 步，`ALLOW_DIRTY`，scratchpad 输出，4 线程）/ per-lap SAC-FOP, 800 steps | finished；第 0 步验证 20/20、7.452 s，20 圈与 VM 上 `fop_state_seed0`、`zop_global_seed0` 的第 0 步逐位相同 / step 0 bitwise = VM step 0 of both §12 runs；150 次 critic、12 次 actor 更新；第 800 步 20/20、7.446 s、(μ 0.100, q_c 9.82)，5 圈有回退 / 5 laps with fallback；笔记本 0.80 s/步 / laptop 0.80 s per step |


### 15.2 运行 / Runs

| 运行 Run | 内容 Content | 机器 Machine | 代码 Code | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `fop_state_seed0_100k`, `fop_global_seed0_100k` | `launch_fop100k.sh`（两个同时，各 4 个批量线程，MemoryMax 8G）；gce-autostop IDLE_MIN 20 / both at once, 4 batch threads each | thesis-vm（t2d-standard-16，AMD EPYC 7B13）| `1a1ecbb`（推送 / pushed 01:15 UTC） | 2026-10-26 01:16 | running；第 0 步验证两者都 20/20、7.452 s，与 `fop_state_seed0` 第 0 步 20/20 圈逐位相同 / step 0: both 20/20, 7.452 s, 20/20 laps bitwise = `fop_state_seed0` step 0；第 5000 步：随状态运行 20/20 圈、前 57/57 个训练回合与 `fop_state_seed0` 逐位相同 / step 5000: state run 20/20 laps and 57/57 training episodes bitwise = `fop_state_seed0`；每圈常数 20/20、7.314 s、(0.093, 5.52)；速度 0.53 s/步，预计 ~16:00 UTC 结束 / 0.53 s per step, ETA ~16:00 UTC；每圈常数 14:51 UTC finished（48 924 s，0.489 s/步），随状态 17:32 UTC finished（58 562 s，0.586 s/步）；两次取回（16:4x、17:33 UTC），17:33 UTC 确认无 exp-* 后关机 / per-lap finished 14:51, state 17:32; pulled; VM stopped 17:33 after checking no exp-* unit |

### 15.3 结果在哪里 / Where the results are

| 内容 Content | 位置 Location |
|---|---|
| 运行目录 / run directories | VM `~/thesis/output/formal/mpcc_two_param/fop_{state,global}_seed0_100k/`；取回后 / pulled `gce_results/thesis-vm/formal/mpcc_two_param/`（`gce/pull_results.sh --formal mpcc_two_param`） |
| 对账 / reconcile | `python -m formal.mpcc_two_param.fop100k --stage compare --root gce_results/thesis-vm/formal/mpcc_two_param` → `summary/fop100k_compare.json` |
| 汇总 / summary | `python -m formal.mpcc_two_param.fop100k --stage summary --root gce_results/thesis-vm/formal/mpcc_two_param` → `summary/fop100k_summary.json` |

### 15.3b 主要结果 / Headline results (last checkpoint 100 000, 20 validation starts, seed 0)

**对账 Reconcile.** `fop_state_seed0_100k` 的前 5 万步与 `fop_state_seed0` 完全相同：11 个检查点 220/220 圈逐位相同，618/618 个训练回合逐位相同 →
论文现用的 5 万步数字就是这个 10 万步运行的第 5 万步检查点 / the first 50 000 steps repeat `fop_state_seed0` bitwise (220/220 laps,
618/618 episodes): the thesis's 50 000-step numbers are this run's 50 000-step checkpoint.

| 指标 Measure | SAC-FOP 随状态 50k（论文现用）/ state, 50k | SAC-FOP 随状态 100k / state, 100k | SAC-FOP 每圈常数 100k / per-lap, 100k |
|---|---|---|---|
| 界内 Inside | 14/20 | 20/20 | 20/20 |
| 平均圈时 Mean lap | 6.267 s | 6.172 s（6.122–6.383）| 7.477 s（初值 7.452 / initial 7.452）|
| 几何平均 μ / q_c | 0.338 / 4.28 | 0.184 / 1.58 | 0.133 / 27.9 |
| spread ln μ / ln q_c（相关 corr）| 2.67 / 3.33（0.97 / 0.93）| 2.40 / 1.53（1.00 / 1.00）| — |
| 随位置变化判据 Position test | 两者 / both | 两者 / both | — |
| μ 近下/上界 near lower/upper（ln 的 5 %）| 8.7 % / 6.7 % | 23.1 % / 0 % | 0 / 0 |
| q_c 近下/上界 near lower/upper | 24.3 % / 25.8 % | 60.1 % / 0 % | 0 / 100 % |
| μ > 1 且 q_c < 2 / high-μ low-q_c corner | 7.2 % | 3.9 % | 0 |
| 平均曲线与 \|κ\| 相关 ln μ / ln q_c | +0.04 / −0.14 | +0.49 / +0.39 | — |
| 弯道 / 直道几何平均（\|κ\| > 0.5）μ, q_c corner / straight | (0.40, 3.2) / (0.37, 4.5) | (0.26, 1.85) / (0.12, 1.19) | 常数 / constant |
| 有回退的圈 Laps with fallback | 12 | 1 | 1 |
| 训练回合 / 出界 Training episodes / exits | 618 / 31 | 1268 / 101 | 1057 / 0 |

**各检查点 Checkpoints.** 随状态 / state（界内, 圈时 / inside, lap）：55k 19, 6.360；60k 18, 6.535；65k 20, 6.258；70k 20, 6.291；75k 20, 6.443；80k 20, 6.168；
85k 20, 6.011；90k 20, 6.107；95k 20, 6.325；100k 20, 6.172（65k 起每次 20/20，q_c 1.6–2.2，μ 0.13–0.25）。每圈常数 / per-lap：每个检查点 20/20；
5k (0.093, 5.52) 7.314 s，之后 q_c 升到 ~27、μ 降到 0.086（25k 7.868 s），再缓慢回升到 100k (0.133, 27.9) 7.477 s。

**中文。** 随状态 SAC-FOP 加长到 10 万步后，6.5 万步起每次验证 20/20 在界内，但平均圈时在 6.01–6.44 s 之间来回（100k 为 6.172 s），没有向 SAC-ZOP
的 5.274 s 靠近；权重不再在 box 两端之间切换，而是压到下端：q_c 在 60 % 的控制步落在下界 5 % 以内、几何平均 1.58，μ 0.18，从不靠近上界；
平均曲线与曲率正相关（弯道 μ、q_c 比直道高），与 SAC-ZOP 的负相关（弯道降 q_c）方向相反。每圈常数 SAC-FOP 10 万步没有变快：q_c 推到 ~28
（上界附近）、μ 停在 0.09–0.13，与二维图上变快的方向相反，最后 7.477 s 比初值慢 25 ms；同设置的每圈常数 SAC-ZOP 为 5.282 s。一个 seed。
**English.** Extended to 100 000 steps, the state-dependent SAC-FOP keeps all 20 laps inside from 65 000 steps on, but its mean lap
oscillates between 6.01 and 6.44 s (6.172 s at 100 000) without approaching SAC-ZOP's 5.274 s; the weights no longer switch between the
box ends but sit at the lower end (q_c within 5 % of its lower bound in 60 % of the control steps, geometric means μ 0.18, q_c 1.58,
never near an upper bound); the mean profile correlates positively with the curvature (higher μ and q_c in corners), the opposite
sign to SAC-ZOP's. The per-lap SAC-FOP does not get faster in 100 000 steps: it drives q_c to ~28 near its upper bound and keeps μ at
0.09–0.13, against the direction in which the map gets faster, ending at 7.477 s, 25 ms slower than the initial pair (per-lap SAC-ZOP
5.282 s). One seed each.
Data / 数据：`gce_results/thesis-vm/formal/mpcc_two_param/fop_{state,global}_seed0_100k/`（含 ckpts / with ckpts），`summary/fop100k_{compare,summary}.json`。

### 15.4 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-10-26 | 协议补充写成（任何一步之前）；启动 / protocol supplement before any step; launched | Shuyan / Claude |
| 2026-10-26 | 两个运行完成、取回、对账（前 5 万步逐位相同）、汇总；VM 已关 / both finished, pulled, reconciled (first 50k bitwise), aggregated; VM stopped | 结果 / result |

---

## 16. MPCC 四个学习器的 seed 1、2 / Seeds 1 and 2 of the four MPCC learners (`formal/mpcc_two_param/`, supplement)

**目的。** Shuyan 2026-11-20：论文里每个学习器（Results `tab:r_learning`、`fig:r_learning`、`fig:r_schedule`）只有 seed 0；为了结果的完整和可靠，
用 seed 0 的设置不变补跑 seed 1 和 seed 2：SAC-ZOP 5 万步，SAC-FOP 10 万步。在现有的 thesis-vm（16 核）上跑，不开新机器，尽快跑完；
取回结果后关机。确定性的扫描（§13、§14）没有随机种子（每个格子已经是 20 个验证起点），不补。

**Purpose.** Shuyan 2026-11-20: every learner in the thesis has seed 0 only; for completeness and reliability, run seeds 1 and 2 with the
seed-0 settings unchanged: SAC-ZOP 50 000 steps, SAC-FOP 100 000 steps. On the existing thesis-vm (16 cores), no new machine, as fast
as possible; pull, then power off. The deterministic scans (§13, §14) have no random seed (each cell already has 20 validation starts).

**协议 Protocol.** `formal/mpcc_two_param/PROTOCOL.md`，"Supplement 2026-11-20" 一节（任何一步之前写成 / written before any step）；
启动 / launcher `launch_seeds.sh`（unit `exp-seeds-chain`）。

| 项目 Item | 值 Value |
|---|---|
| 平台、参数、box、初值、奖励、起点、验证 / platform, parameters, box, anchor, reward, starts, validation | 同 §12、§15 / as §12 and §15 |
| 运行 Runs | `zop_{state,global}_seed{1,2}`（5 万步，1 线程）；`fop_{state,global}_seed{1,2}_100k`（10 万步，4 个批量线程）/ SAC-ZOP 50 000 steps 1 thread; SAC-FOP 100 000 steps 4 threads |
| 与 seed 0 的差别 / difference from seed 0 | 只有 `--seed`（网络初始化、动作噪声、回放抽样、训练起点）；验证起点仍为 7000-7019 / `--seed` only; validation starts unchanged |
| 代码 Code | VM 上 2026-10-26 推送的代码树 `1a1ecbb`，开跑前逐文件核对：`formal/`、`external/leap-c/`、`src/` 下 463 个文件 sha256 与 `git archive 1a1ecbb` 相同；新文件只有启动脚本 `launch_seeds.sh` / VM tree of the 10-26 push, 463 files sha256-identical to `1a1ecbb`; the launcher is the only new file |
| 排布 Packing | 3 个 SAC-FOP（4×3 = 12 线程）+ 4 个 SAC-ZOP（4 线程）同时开始；SAC-ZOP 都结束后开始 `fop_global_seed2_100k` / 16 threads on 16 cores; the fourth SAC-FOP starts when the SAC-ZOP runs end |
| 报告 Reported | 每个运行的最后检查点（SAC-ZOP 5 万、SAC-FOP 10 万）以及 SAC-FOP 的 5 万步；每个 arm seed 0-2 并列，中位数与范围；不挑检查点，不跨 arm 合并 / last checkpoint of every run and SAC-FOP at 50 000; seeds 0-2 side by side per arm |

### 16.1 运行 / Runs

| 运行 Run | 内容 Content | 机器 Machine | 代码 Code | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|---|
| `fop_state_seed{1,2}_100k`, `fop_global_seed1_100k`, `zop_{state,global}_seed{1,2}` | `launch_seeds.sh` 第一批（unit `exp-seeds-chain`，日志 `seeds_chain.log`）；gce-autostop IDLE_MIN 20 / first batch | thesis-vm（t2d-standard-16，AMD EPYC 7B13） | VM 树 `1a1ecbb`（manifest `dirty: false`）| 2026-11-20 00:12 | 第 0 步验证 7 个运行都 20/20、7.452 s，140/140 圈与对应 seed 0 运行的第 0 步逐位相同（第 0 步每个 actor 都输出锚点，与 seed 无关）。4 个 SAC-ZOP 01:23:53 结束，`finished`，墙钟 3674-4252 s（seed 0 为 3801 s），结果见 16.3；3 个 SAC-FOP running / step 0: all 20/20, 7.452 s, 140/140 laps bitwise = seed 0 step 0. The four SAC-ZOP runs finished at 01:23:53 (wall 3674-4252 s, seed 0 3801 s), results in 16.3. 3 个 SAC-FOP `finished`：fop_global_seed1 13:45:35、fop_state_seed1 15:03:47、fop_state_seed2 15:16:01（墙钟 48 771 / 53 464 / 54 198 s），结果见 16.4 / three SAC-FOP finished 13:45-15:16 (wall 48 771 / 53 464 / 54 198 s), results in 16.4 |
| `fop_global_seed2_100k` | `launch_seeds.sh`，SAC-ZOP 结束后 / after the SAC-ZOP runs | thesis-vm | VM 树 `1a1ecbb`（manifest `dirty: false`） | 2026-11-20 01:23:55 | finished 15:10:27（墙钟 49 592 s）；第 0 步 20/20、7.452 s，20/20 圈与 `fop_global_seed0_100k` 第 0 步逐位相同 / finished 15:10:27, step 0 bitwise = seed 0 step 0 |
| 取回与关机 Pull and stop | 笔记本守候脚本：14:44-18:22 UTC `gcloud compute instances describe` 一直返回空（原因不明，18:27 起恢复），所以没有在运行结束时取回；VM 在运行结束约 20 分钟后由 gce-autostop 自行关机；18:27 重新开机、取回 8 个运行（都 `finished`），18:29:59 关机 / the laptop waiter saw an empty VM status 14:44-18:22; the VM powered itself off after the runs ended; restarted, pulled and stopped 18:27-18:30 | | | | |

### 16.3 SAC-ZOP 结果（第 5 万步，规则 `track_012`，起点 7000-7019）/ SAC-ZOP results (step 50 000)

`seeds.py` 输出（`summary/seeds_summary.json`）。"比最好常数" = 与最好常数 (1.85, 25.12)（5.281 s，§14）逐起点配对、两者都在界内的起点上的平均差；
"曲率相关" = 平均 ln μ、ln q_c 剖面与 |κ| 的相关（§12.3b 定义）。/ Paired with the best constant pair on starts where both are inside;
curvature correlation of the mean profiles with |κ| as in §12.3b.

| arm | seed | 界内 Inside | 圈时 Lap [s] | μ | q_c | 展宽 Spread ln μ / ln q_c | 曲率相关 Corr ln μ / ln q_c | 比最好常数 vs best [ms]（快/慢）| 训练出界 / 回合 Exits / episodes |
|---|---|---|---|---|---|---|---|---|---|
| 随状态 state | 0 | 20 | 5.274 | 1.731 | 16.73 | 0.23 / 1.17 | −0.32 / −0.55 | −6.7（14/6） | 6 / 719 |
| 随状态 state | 1 | 17 | 5.388 | 1.567 | 10.64 | 0.46 / 2.80 | −0.05 / +0.32 | +106.8（0/17） | 39 / 727 |
| 随状态 state | 2 | 18 | 5.501 | 1.121 | 4.45 | 1.15 / 3.05 | −0.36 / +0.17 | +220.2（0/18） | 31 / 716 |
| 每圈 per-lap | 0 | 20 | 5.282 | 1.934 | 25.17 | — | — | +1.0（16/4） | 24 / 704 |
| 每圈 per-lap | 1 | 19 | 5.327 | 1.896 | 23.59 | — | — | +46.0（4/15） | 26 / 697 |
| 每圈 per-lap | 2 | 17 | 5.325 | 1.906 | 22.54 | — | — | +43.7（4/13） | 28 / 700 |

- 随状态 seed 1、2 在 1.5 万步时最好（20/20，5.281 s、5.318 s），之后 ln q_c 展宽从约 0.5 涨到约 3，出界和回退圈增多；第 5 万步回退圈 10、8 圈（seed 0：2）；
  出界位置 s = 1.02、1.74、3.93（seed 1），−0.77、1.67（seed 2）。剖面仍然锁定位置（重复相关 0.96-0.99），但形状与 seed 0 不同：平均 q_c 剖面有 6 个低谷、谷底 q_c 1.1-1.5，
  位置也不同（seed 0：4 个低谷，s = 1.45、2.2、5.3、6.45）；ln q_c 与 |κ| 的相关符号翻转。μ > 1 且 q_c < 2 的步数占比 0 / 0.12 / 0.33。
  / State seeds 1 and 2 peak at 15k, then ln q_c spread grows to about 3 with more exits and fallback laps; profiles stay position-locked but
  their shape differs from seed 0 (six q_c dips at other positions, curvature correlation of ln q_c changes sign).
- 随状态与同 seed 每圈的配对差：−7.7（12/8）、+51.5（0/16）、+168.7（1/14）ms。/ State minus per-lap of the same seed.
- 每圈三个 seed 都走到 box 右上角 μ 1.90-1.93、q_c 22.5-25.2；seed 1 在 4 万步曾 20/20、5.280 s (1.88, 25.20)。
  §14 常数图在这一片（μ ≥ 1.6，q_c ≥ 15.85）的格子圈时为 5.281-5.391 s，个别格子 13-19/20，所以 seed 1、2 末检查点的出界（都在 s = 7.53）和 +45 ms 落在常数图本身的起伏之内。
  / All three per-lap seeds end in the top-right corner of the box; the §14 map cells there lie at 5.281-5.391 s with some 13-19/20 cells,
  so the per-lap seeds 1 and 2 (exits at s = 7.53, +45 ms) are within the roughness of the constant map itself.

### 16.4 SAC-FOP 结果（第 5 万步与第 10 万步，规则 `track_012`，起点 7000-7019）/ SAC-FOP results (steps 50 000 and 100 000)

| arm | seed | 5 万：界内 / 圈时 / (μ, q_c) | 10 万：界内 / 圈时 / (μ, q_c) | q_c 离 box 边界 < 5 % 的步数占比（5 万）| 曲率相关 ln q_c（10 万）| 10 万比最好常数 [ms] | 10 万比初始 [ms] | 训练出界 / 回合 |
|---|---|---|---|---|---|---|---|---|
| 随状态 state | 0 | 14 / 6.267 / (0.338, 4.28) | 20 / 6.172 / (0.184, 1.58) | 0.50 | +0.39 | +890.8（0/20）| −1279.9 | 101 / 1268 |
| 随状态 state | 1 | 20 / 6.438 / (0.205, 2.38) | 20 / 5.932 / (0.446, 4.35) | 0.52 | −0.16 | +651.2（0/20）| −1519.5 | 20 / 1226 |
| 随状态 state | 2 | 18 / 5.894 / (0.293, 1.91) | 20 / 5.897 / (0.370, 3.41) | 0.42 | +0.27 | +616.1（0/20）| −1554.6 | 34 / 1262 |
| 每圈 per-lap | 0 | 20 / 7.803 / (0.094, 26.96) | 20 / 7.477 / (0.133, 27.91) | 1.00 | — | +2196.5 | +25.8 | 0 / 1057 |
| 每圈 per-lap | 1 | 20 / 7.811 / (0.090, 26.95) | 20 / 7.681 / (0.108, 27.30) | 1.00 | — | +2399.8 | +229.1 | 0 / 1047 |
| 每圈 per-lap | 2 | 20 / 7.811 / (0.091, 26.28) | 20 / 7.143 / (0.211, 28.50) | 1.00 | — | +1861.8 | −308.9 | 1 / 1062 |

- 随状态：三个 seed 在 10 万步都 20/20，圈时 5.897-6.172 s，比最好常数慢 0.62-0.89 s，在每个起点上都更慢；seed 1、2 从 7.5 万步起还在变快（seed 1：6.369 → 5.932 s），10 万步时没有收敛迹象。
  5 万步时 q_c 在一半左右的控制步里离 box 边界不到 5 %（0.50 / 0.52 / 0.42）；5 万步出界位置 s = 3.88-4.54（seed 0）、2.51-2.55（seed 2）。ln q_c 与 |κ| 的相关在 10 万步为 +0.39 / −0.16 / +0.27，
  所以"SAC-FOP 在弯道里提高 q_c"只在 3 个里的 2 个成立。/ State: all 20/20 at 100k, 0.62-0.89 s slower than the best constant at every start; seeds 1-2 still improving at 100k;
  q_c within 5 % of a bound in about half of the steps at 50k; ln q_c-|κ| correlation +0.39 / −0.16 / +0.27.
- 每圈：三个 seed 在 5 万步都走到 μ ≈ 0.09、q_c ≈ 26-27（box 低 μ、高 q_c 一侧），圈时 7.803-7.811 s，比初始慢约 0.35 s；10 万步时 7.477 / 7.681 / 7.143 s，只有 seed 2 比初始快（−0.31 s）。
  / Per-lap: all three seeds go to the low-μ high-q_c side by 50k (7.80-7.81 s, about 0.35 s slower than the initial pair); at 100k only seed 2 is faster than the initial pair.
- 同预算（5 万步）SAC-ZOP 与 SAC-FOP：随状态 5.274 / 5.388 / 5.501 对 6.267 / 6.438 / 5.894 s；每圈 5.282 / 5.327 / 5.325 对 7.803 / 7.811 / 7.811 s；每个 seed 都是 SAC-ZOP 快。
  / At equal budget SAC-ZOP is faster than SAC-FOP for every seed and both actors.

### 16.2 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-11-20 | 协议补充写成（任何一步之前）/ protocol supplement before any step | Shuyan / Claude |
| 2026-11-20 | 启动（00:12 UTC）；第 0 步对账通过 / launched; step-0 reconcile passed | 结果 / result |
| 2026-11-20 | SAC-ZOP 4 个运行结束并取回（01:23 UTC），16.3 写入；`fop_global_seed2_100k` 01:23:55 开始，第 0 步对账通过 / SAC-ZOP pulled, 16.3 written; fourth SAC-FOP started | 结果 / result |
| 2026-11-20 | 4 个 SAC-FOP 结束（13:45-15:16），18:27-18:30 取回并关机，16.4 写入；守候脚本 14:44-18:22 读不到 VM 状态 / SAC-FOP finished, pulled 18:27-18:30, 16.4 written | 结果 / result |

## 17. 学习器与常数在 60 个新测试起点上 / Learners and constants on 60 fresh test starts (`formal/mpcc_two_param/`, supplement b)

**目的。** Shuyan 2026-11-20 同意：到现在为止，同一组 20 个起点（7000-7019）既用来挑选又用来报告。最好常数 (1.85, 25.12) 是在这 20 个起点上从 624 对里挑出来的，
它的 20/20 也只有 20 圈的证据；随状态 SAC-ZOP 的 seed 1、2 在 1.5 万步最好、之后漂移，最后检查点不是它们验证上最好的检查点。
现在每个运行按事先写好的规则在验证上选一个检查点，与最后检查点一起，连同常数图前 12 名和初始权重，在 60 个从没用过的起点上各跑一圈，只报告这些起点上的结果。

**Purpose.** So far one set of 20 starts both selected and reported. Each run's validation-selected checkpoint and its last
checkpoint, the map's 12 fastest admissible constants and the initial pair are now driven once on 60 starts never used before.

**协议 Protocol.** `formal/mpcc_two_param/PROTOCOL.md`，"Supplement 2026-11-20 (b)"（在任何测试圈之前写成；写的时候已知 seed 1、2 的 SAC-ZOP 结果，
还不知道 seed 1、2 SAC-FOP 的 10 万步结果 / written before any test lap, after the seed 1-2 SAC-ZOP results and before the seed 1-2 SAC-FOP 100k results）。

| 项目 Item | 值 Value |
|---|---|
| 测试起点 Test starts | 8400-8459（60），n ~ U[-0.02, 0.02]，s、α 名义；项目里从没用过（代码与 LEDGER 核对）/ never used before |
| 选检查点 Checkpoint rule | 验证起点上 `track_012` 界内圈多者优先，再比平均圈时，再取较早的步（同 `eval3.py`）；SAC-ZOP 预算 5 万，SAC-FOP 预算 5 万与 10 万；每个预算都报"选出的"和"最后的" / more inside, then faster, then earlier; budgets ZOP 50k, FOP 50k and 100k |
| 学习器 Learners | 按验证时的方式驱动：ctrl2.py 控制器与 fallback，检查点 actor，确定性 / driven as in their validations |
| 常数 References | 常数图 z = 100 的前 12 名（最好常数居首）与初始 (0.10, 10)，用常数图的控制器（`mpcc_mu_qc_map_z100/ctrl.py`）。笔记本检查：ctrl2 在 (1.85, 25.12) 与它差约 1e-6 s，在 (0.10, 10) 差约 6 ms，不逐位相同，所以每个参照用论文当时用的控制器 / each reference on the controller the thesis used for it |
| 对账 Reconcile | VM 上先跑：zop_state_seed0@5 万（7000、7019）、zop_global_seed1@5 万（7000）、fop_state_seed0_100k@5 万（7000）对验证文件；(1.85, 25.12) 7000、7008 与 (0.10, 10) 7000 对常数图；圈时、max \|n\|、`track_012`、步数逐位相同，否则停。笔记本上常数与每圈 actor 逐位相同；随状态 actor 只差 1e-8 s 量级（CPU 不同），随状态 SAC-FOP 把 1e-7 量级的差放大成不同的出界结果（7000、7001 两个起点结果互换）/ laptop: constants and per-lap actor bitwise; state actors differ by CPU |
| 报告 Reported | 每个策略：60 圈中界内圈数、平均圈时、出界与位置、出界率单侧 95 % 上界、与最好常数和初始权重的逐起点配对（`evaluate.paired`：两者都在界内的起点上的平均圈时差与 bootstrap 区间，界内结果的 McNemar）；每个常数：同上，以及测试与验证上的名次；每个 arm seed 0-2 并列 / per policy and per constant |
| 代码 Code | VM 树 `1a1ecbb` 加新文件 `test60.py`、`chain_test60.sh`、`PROTOCOL.md`（scp；sha256 记进每个结果目录的 `code_supplement`；分支提交见 17.2）/ VM tree plus the new files, sha256 in every result's config |

### 17.1 运行 / Runs

| 运行 Run | 内容 Content | 机器 Machine | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|
| `test60_plan` → `test60_reconcile` → `test60_shard*` → `test60_aggregate` | `chain_test60.sh`（unit `exp-test60-chain`，日志 `test60_chain.log`），16 个单线程分片；新文件 scp 后 sha256 与分支 `5191bbc` 相同 / 16 single-threaded shards; copied files sha256 = branch `5191bbc` | thesis-vm | 2026-11-20 18:35:20 | finished；18:32 的第一次启动什么也没跑（`systemd-run` 的任务从家目录开始，相对路径失效，与 10-13 同一问题），改用绝对路径重启。plan 选出的检查点与笔记本预览相同（ZOP 随状态 45k / 15k / 15k，每圈 50k / 40k / 25k；FOP 随状态 5 万预算 10k / 50k / 45k、10 万预算 85k / 85k / 100k；FOP 每圈 5k / 5k / 5k 与 5k / 5k / 100k）；TOP12 在 VM 上没有可核对的 `summary/pairs.csv`，笔记本上用同一份 §14 数据核对过，相同。对账 18:37:51 7/7 逐位相同（含笔记本上对不上的 fop_state_seed0_100k@5 万）。链 18:50:38 结束：15 个分片 finished；`test60_shard03of16` 在 161 圈中的第 160 圈后 failed（进度打印对出界圈的空圈时做格式化，TypeError；已写下的 160 圈完整），所以汇总也失败。2026-11-21 修好打印（`5b1a1a4`），把分片 3 的 161 圈拆成 8 份重跑到新目录 `test60_rerun03of16_piece0{0-7}of08`（13:18-13:21 UTC，test60.py sha256 a85eb02a...），与失败分片重合的 160 圈 160/160 逐位相同；汇总 `test60_aggregate2` 用重跑记录代替分片 3，写出 `test60_summary/`（2 580 圈齐全）/ first launch at 18:32 ran nothing, relaunched; reconcile 7/7 bitwise; shard 3 failed after 160 of 161 laps on a print of a None lap time; rerun 11-21 in 8 pieces into new directories, 160/160 overlapping laps bitwise; aggregate replaces shard 3 |

### 17.3 结果 / Results (`test60_summary/table.md`, `summary.json`)

测试起点 8400-8459（60 圈），规则 `track_012`；"比最好常数" = 最好常数圈时减策略圈时，两者都在界内的起点上的平均（正 = 策略更快），括号为 bootstrap 95 % 区间。
/ Test starts 8400-8459; gain = best-constant lap minus policy lap on starts where both are inside (positive: policy faster).

常数 / constants（常数图控制器 / map controller）:

| 常数 Constant | 验证 Val | 测试界内 / 圈时 Test in / lap | 出界位置 Exits at s | 比最好常数 [ms] |
|---|---|---|---|---|
| (1.85, 25.12) 最好常数 best | 20 / 5.281 | 59 / 5.284 | 7.8 | 0 |
| (1.7, 7.94) | 20 | 60 / 5.289 | — | −5.2 |
| (1.85, 15.85) | 20 | 60 / 5.289 | — | −4.4 |
| (1.9, 15.85) | 20 | 60 / 5.290 | — | −5.9 |
| (2.0, 12.59) | 20 | 60 / 5.291 | — | −7.1 |
| (1.85, 12.59) | 20 | 60 / 5.291 | — | −6.7 |
| (1.8, 19.95) | 20 | 54 / 5.296 | 7.8 ×6 | −11.8 |
| (1.75, 7.94) | 20 | 60 / 5.302 | — | −16.6 |
| (1.75, 10) | 20 | 60 / 5.303 | — | −18.4 |
| (1.9, 19.95) | 20 | 60 / 5.303 | — | −17.9 |
| (1.65, 6.31) | 20 | 59 / 5.310 | 2.54 | −25.9 |
| (2.0, 25.12) | 20 | 60 / 5.313 | — | −29.1 |
| (0.10, 10) 初始 initial | 20 / 7.451 | 59 / 7.453 | −2.19 | −2169.2 |

学习器 / learners（每格：测试界内 / 圈时 / 比最好常数 [ms]）:

| arm | 预算 Budget | seed 0 选出 sel | seed 0 最后 last | seed 1 选出 sel | seed 1 最后 last | seed 2 选出 sel | seed 2 最后 last |
|---|---|---|---|---|---|---|---|
| ZOP 随状态 state | 50k | 45k: 60 / 5.286 / −2.0 [−8.9, +4.8] | 60 / 5.286 / −2.7 [−12.8, +5.7] | 15k: 60 / 5.288 / −2.9 [−9.3, +2.9] | 58 / 5.394 / −109.8 | 15k: 59 / 5.328 / −43.6 | 57 / 5.490 / −204.4 |
| ZOP 每圈 per-lap | 50k | 50k: 60 / 5.282 / +1.9 [−1.9, +6.0] | 同 same | 40k: 60 / 5.281 / +3.6 [+0.8, +7.0] | 56 / 5.315 / −29.5 | 25k: 59 / 5.340 / −55.3 | 57 / 5.313 / −28.5 |
| FOP 随状态 state | 50k | 10k: 60 / 6.297 / −1012 | 40 / 6.236 / −951 | 50k: 60 / 6.437 / −1153 | 同 same | 45k: 60 / 5.953 / −669 | 57 / 5.903 / −619 |
| FOP 随状态 state | 100k | 85k: 58 / 6.029 / −745 | 60 / 6.197 / −914 | 85k: 60 / 5.875 / −591 | 60 / 5.948 / −663 | 100k: 60 / 5.897 / −613 | 同 same |
| FOP 每圈 per-lap | 50k | 5k: 60 / 7.312 / −2028 | 60 / 7.804 / −2520 | 5k: 60 / 7.305 / −2021 | 60 / 7.813 / −2529 | 5k: 60 / 7.410 / −2126 | 60 / 7.812 / −2528 |
| FOP 每圈 per-lap | 100k | 5k: 同上 | 60 / 7.478 / −2194 | 5k: 同上 | 60 / 7.676 / −2392 | 100k: 60 / 7.138 / −1854 | 同 same |

- 出界位置 / exits: ZOP 随状态 seed 1 最后 1.67、7.8；seed 2 选出 7.8，最后 1.68 ×2、3.92；ZOP 每圈 seed 1 最后 7.53 ×4，seed 2 选出 7.8、最后 7.53 ×3；
  FOP 随状态 seed 0 第 5 万步 20 圈出界（s = 2.55-4.54），seed 0 第 8.5 万步 2.55、5.71，seed 2 第 5 万步 2.55、7.44 ×2。
- 验证到测试：每个策略的测试圈时与验证圈时相差不超过 0.035 s；界内比例相近（FOP 随状态 seed 0 第 5 万步：验证 14/20、测试 40/60）。
  / Test lap times are within 0.035 s of validation for every policy; inside fractions agree.

### 17.2 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-11-20 | 协议补充 (b) 与代码写成（任何测试圈之前）/ protocol supplement (b) and code before any test lap | Shuyan / Claude |
| 2026-11-20 | 链 18:35 启动、18:50 结束；分片 3 因打印 bug 在 160/161 圈后失败 / chain ran 18:35-18:50, shard 3 failed after 160 of 161 laps | 结果 / result |
| 2026-11-21 | 修打印（`5b1a1a4`），分片 3 分 8 份重跑到新目录，重合的 160 圈逐位相同；汇总写出 17.3 / print fixed, shard 3 rerun in 8 pieces, 160/160 overlap bitwise, 17.3 written | 结果 / result |

## 18. 失配车上的常数 (μ, q_c) 图，不训练 / Constant (μ, q_c) maps on mismatched cars, no training (`formal/mpcc_mismatch_map/`)

**目的。** Shuyan 2026-11-20：只改被控车（仿真里真正跑的车）的参数，MPC 内部模型保持名义；不训练，在每辆车上跑一张粗一些的常数图，看
(1) 名义最好常数在这辆车上几圈在界内、(2) 界内圈的圈时、(3) 这辆车自己的最好常数、(4) 两者的差距，最后判断学习权重有没有意义。
三种失配（Shuyan 选定）：转向增益 C2、电机 Cm1、二次阻力 Cr2，各改一个。

**Purpose.** Only the plant's parameters change, the MPC keeps the nominal model; no training. Per car: the nominal best constant's
laps inside and lap time, the car's own best constant, and the gap; then whether a weight learner has anything to adapt to.
Three kinds, one parameter at a time (Shuyan's choice): steering gain C2, motor Cm1, quadratic drag Cr2.

**协议 Protocol.** `formal/mpcc_mismatch_map/PROTOCOL.md`（任何一圈之前写成 / written before any lap）。

| 项目 Item | 值 Value |
|---|---|
| 车 Cars | C2 × 0.85, 0.90, 0.95, 1.05, 1.10, 1.15；Cm1 × 0.80, 0.90, 1.10, 1.20；Cr2 × 0.50, 0.75, 1.50, 2.00（14 辆；名义车取自 §14 的图）/ 14 cars; the nominal car from the §14 map |
| C2 的含义 Meaning of C2 | 车头转动速度 dα/dt = v C2 δ − κ ṡ（`bicycle_model.py` 第 120 行）与 a_lat = C2 v² δ + ...（第 139 行）里的系数；常数倍数在所有车速下同比缩放，所以叫"转向增益失配"，不是轮胎抓地力失配 / steering-gain mismatch, not grip |
| 平台 Platform | §14 z = 100 常数图的控制器、fallback、圈记录与规则 `track_012`；验证起点 7000-7019，测试起点 8400-8459 / as the §14 map |
| 粗网格 Coarse grid | μ 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50, 1.60, 1.70, 1.80, 1.85, 1.90, 2.00（16）× q_c 1, 1.58, 2.51, 3.98, 6.31, 10, 15.85, 25.12, 30（9）× 20 验证起点 = 每车 2 880 圈，共 40 320 圈；都是 §14 网格的子集，含名义最好常数 / subsets of the §14 grid |
| 加细 Refinement | 每辆车粗网格最快的合格格子周围，§14 细网格 μ ±0.10（步长 0.05）× q_c ±2 档，最多 24 个新格子 / at most 24 new fine cells per car |
| 选择（只用验证起点）Selection | 车自己的最好常数 = 20/20 中最快；某类失配的稳健常数 = 粗网格中该类各车加名义车的界内圈总数最多、再比各车平均圈时 / car best; robust constant per kind |
| 测试 Test | 每辆车 60 个测试起点：名义最好常数、车自己的最好常数、该类稳健常数 / nominal best, car best, robust constant |
| 判据（事先定）Decision rules | 界内空间：多 ≥ 3 圈且 McNemar p < 0.05；圈时空间：两者都在界内的起点上平均快 ≥ 20 ms 且 bootstrap 95 % 区间下界 > 0。每类：没有车有空间 = 无可学；有空间但稳健常数把空间补上 = 调一次常数就够；车自己的最好常数仍胜过稳健常数 = 按车适应可能有用 / per kind: nothing to learn, one retuned constant suffices, or per-car adaptation could pay |
| 对账 Reconcile | 名义车经本实验的车辆构造，(1.85, 25.12) 7000、(0.10, 10) 7000、(2.0, 12.5893) 7008 与 §14 逐位相同，否则停；笔记本 3/3 逐位相同 / laptop 3/3 bitwise |
| 代码 Code | VM 树 `1a1ecbb` 加新目录 `formal/mpcc_mismatch_map/`（`map3.py`、`chain.sh`、`PROTOCOL.md`，scp；sha256 记进每个结果目录）/ new directory, sha256 in every result's config |
| 笔记本试探（非正式）Laptop probe (not formal) | 起点 7000，(1.85, 25.12)：C2 × 0.85 在 s = 7.0 出界，C2 × 1.15 在 s = 3.9 出界，Cm1 × 0.80 界内 5.537 s，Cr2 × 2.00 界内 5.450 s（名义 5.280 s）；只用来检查代码能跑 / code check only |

### 18.1 运行 / Runs

| 运行 Run | 内容 Content | 机器 Machine | 开始 Start (UTC) | 状态 Status |
|---|---|---|---|---|
| `reconcile` → `coarse_shard*` → `refine_plan` → `refine_shard*` → `select` → `test_shard*` → `aggregate` | `chain.sh`（unit `exp-mismatch-chain`，日志 `chain.log`，等 `exp-test60-chain` 结束后开始），16 个单线程分片 / starts after the test60 chain | thesis-vm | 2026-11-20 18:51（test60 链结束后 / after the test60 chain） | finished 22:51:24：对账 3/3 逐位相同；粗网格 16/16、加细 16/16、测试 16/16 分片 finished；粗网格 40 320 圈（平均 4.93 s/圈）。之后 VM 空转到 2026-11-21 13:22：18:34 重启后没有再启动 gce-autostop（它是手动启动的临时 unit，不跨重启），笔记本守候脚本随上一个会话结束而停止；11-21 13:22 取回并关机 / finished 22:51; the VM then idled until 11-21 13:22 (the idle watcher is a transient unit not restarted after the 18:34 reboot, and the laptop waiter ended with the session); pulled and stopped 11-21 |

### 18.3 结果 / Results (`summary/table.md`, `summary.json`, `select/select.json`)

稳健常数（只用验证起点选）/ robust constants (validation only): C2 (1.3, 30)：7 辆车 140/140；Cm1 (1.9, 30)：100/100；Cr2 (1.7, 15.85)：100/100。

| 车 Car | 粗网格合格格子 / 144 | 名义最好常数 (1.85, 25.12)：验证；测试界内 / 圈时（比名义车 ms）| 车自己的最好常数（验证）| 它的测试界内 / 圈时 | 比名义最好常数 [ms]（区间）| 稳健常数：测试界内 / 圈时 | 车最好比稳健 [ms] |
|---|---|---|---|---|---|---|---|
| 名义 nominal | （§14 图）| 20/20；59 / 5.284 | 同 same | 59 / 5.284 | 0 | C2 60 / 5.464，Cm1 60 / 5.319，Cr2 60 / 5.309 | — |
| C2 × 0.85 | 53 | 0/20；**0 / —**（出界 s = 5.74）| (1.25, 25.12) | 60 / 6.063 | 界内 60 对 0 | 60 / 6.084 | +20.7 [+10.0, +33.6] |
| C2 × 0.90 | 87 | 20/20；60 / 5.749（+465）| (1.85, 10) | **53** / 5.706（出界 7.18）| +36.7 [+28.9, +44.7] | 60 / 5.812 | +105.6 |
| C2 × 0.95 | 97 | 20/20；60 / 5.519（+235）| (2.0, 7.94) | 59 / 5.472 | +47.6 [+42.0, +54.1] | 60 / 5.612 | +140.4 |
| C2 × 1.05 | 58 | 20/20；60 / 5.223（−61）| 同 same | 60 / 5.223 | 0 | 60 / 5.325 | +102.3 |
| C2 × 1.10 | 63 | 0/20；**1 / 5.192**（出界 s = 7.85）| (1.95, 30) | 58 / 5.180 | 界内 58 对 1 | 60 / 5.336 | +154.1 |
| C2 × 1.15 | 64 | 0/20；**0 / —**（出界 s = 3.89）| (1.8, 25.12) | 60 / 5.162 | 界内 60 对 0 | 60 / 5.344 | +182.2 |
| Cm1 × 0.80 | 84 | 20/20；60 / 5.527（+243）| (1.85, 6.31) | 60 / 5.484 | +43.3 [+35.3, +51.0] | 60 / 5.542 | +58.5 |
| Cm1 × 0.90 | 56 | 20/20；60 / 5.388（+103）| (1.9, 25.12) | 60 / 5.397 | −9.3 [−27.6, +6.8] | 60 / 5.430 | +32.9 |
| Cm1 × 1.10 | 97 | 13/20；**50** / 5.293（+9，出界 s ≈ 7.5）| (2.0, 6.31) | 59 / 5.232 | +61.1 [+40.4, +81.2]，界内 59 对 50 | 60 / 5.295 | +63.7 |
| Cm1 × 1.20 | 102 | 20/20；60 / 5.281（−3）| (2.0, 25.12) | 60 / 5.256 | +25.3 [+14.4, +36.7] | 60 / 5.258 | +2.7 [−5.0, +9.8] |
| Cr2 × 0.50 | 96 | 20/20；60 / 5.333（+49）| (1.9, 7.94) | 60 / 5.267 | +66.0 [+58.7, +73.1] | 60 / 5.305 | +37.8 |
| Cr2 × 0.75 | 82 | 20/20；60 / 5.313（+29）| (1.9, 6.31) | **57** / 5.277 | +34.9 [+9.6, +58.8] | 60 / 5.300 | +22.9 [−4.5, +48.0] |
| Cr2 × 1.50 | 70 | 20/20；60 / 5.464（+180）| (1.8, 10) | **58** / 5.365 | +97.4 [+83.2, +110.9] | **53** / 5.386 | +21.2 |
| Cr2 × 2.00 | 76 | 18/20；**56** / 5.458（+173，出界 7.78）| (1.9, 10) | 60 / 5.434 | +21.8 [+8.5, +32.6]，界内 60 对 56 | 59 / 5.458 | +23.3 |

- 事先定的判据给出：C2、Cm1、Cr2 三类都是"按车适应可能有用"（每类都有车自己的最好常数胜过稳健常数）。
  / By the pre-registered rules all three kinds read "per-car adaptation could pay".
- 读数时要看到的 / read with: (1) 名义最好常数在 C2 × 0.85、1.10、1.15 上几乎每圈出界（0、1、0 / 60），而邻近的常数（如 C2 × 1.15 上的 (1.8, 25.12)）60/60：
  名义最好常数站在合格区的边上；(2) 只用 20 个验证起点选出的常数在 60 个测试起点上常常掉圈（车最好：C2 × 0.90 53、C2 × 0.95 59、C2 × 1.10 58、Cm1 × 1.10 59、
  Cr2 × 0.75 57、Cr2 × 1.50 58；Cr2 稳健常数在 Cr2 × 1.50 上 53），判据里的"圈时空间"没有扣除这些掉圈；(3) 失配让名义最好常数变慢 29-465 ms，
  车自己的最好常数补回其中约 10-55 %（Cr2 × 0.5 例外：阻力小的车本身更快），其余是物理上的变慢。2026-10-21 笔记本试探（1 个起点、3 个常数）认为电机与阻力没有可学空间，这里不成立。
  / The nominal best sits at the edge of the admissible region on C2 cars; constants selected on 20 starts often lose laps on 60;
  weights recover about 10-55 % of the slow-down. The informal 10-21 probe's "no room for motor and drag" does not hold.

### 18.2 改动记录 / Change log

| 日期 Date | 改动 Change | 原因 Reason |
|---|---|---|
| 2026-11-20 | 协议与代码写成（任何一圈之前）/ protocol and code before any lap | Shuyan / Claude |
| 2026-11-20 | 链 18:51 开始、22:51 结束（全部分片 finished）/ chain ran 18:51-22:51 | 结果 / result |
| 2026-11-21 | VM 空转到 13:22 后取回、关机；18.3 写入 / pulled after the VM idled until 13:22, stopped; 18.3 written | 结果 / result |
