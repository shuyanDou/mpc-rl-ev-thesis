# exp11：状态相关 μ(s) + 边界风险学习

exp10（P0 修复后的**全局** μ actor）的后续。exp10 的 2k 步圈时 −15.0%，但测出两条学习通道在最优点所在的约束边界上同时失明：
critic 看不到 −600 悬崖（越界样本占 batch 0.02%），actor 的解析 `du/dμ` 在 μ=0.085 附近失效。
exp11 不把 exp10 拉长，而是：状态 actor、a_lat 进入安全定义、replay 元数据、分层 replay、风险头、边界数据。

`../exp10_mpcc_mu_p0/` 原样保留作全局 μ 基线。控制器（OCP/N=20/T=2 s/tol/SQP）一行未改，生成代码的 model name 仍是 `_exp10_`。
所有产物写入 `external/leap-c/output/exp11_mpcc_mu_state/`，文档从 `docs/00_INDEX.md` 读起，操作记录在 `EXPERIMENT_LOG.md`。

## 复现顺序

长任务一律用 `../run_capped.sh` 启动（systemd 用户单元、内存上限、脱离 VS Code 进程树），**同时最多 2 个**（CPU 瓶颈，见 memory 笔记）。

```bash
cd /home/shuyan/thesis/external/leap-c
S=scripts/race_car; E=$S/exp11_mpcc_mu_state; O=output/exp11_mpcc_mu_state

python3 $E/baseline.py                         # 固定 μ 扫描（已有结果时跳过已扫的 μ）
python3 $E/stage0.py                           # 阶段 0：10 项静态门禁，不训练

# 边界数据（可续跑：每圈/每分支一个分片，已存在的跳过）
$S/run_capped.sh prefill-ep $O/prefill_episodes.console.log 4G -- python3 $E/prefill_boundary.py --episodes-only
$S/run_capped.sh prefill-br $O/prefill_branches.console.log 4G -- python3 $E/prefill_boundary.py --branches-only
python3 $E/prefill_boundary.py --merge-only    # 合并分片 -> prefill/prefill_buffer.ckpt

# 阶段 1：actor 冻结，只训 critic + 风险头（每步一次更新，约 2.3k 次；步数须是 val_freq=500 的整数倍，否则最后一段不会存档）
$S/run_capped.sh stage1 $O/stage1.console.log 5G -- python3 $E/smoke.py --stage c --group p2 \
    --prefill prefill --freeze-actor --update-freq 1 --steps 2500 --name stage1_critic_risk
python3 $E/stage1_report.py stage1_critic_risk # 门禁 -> docs/05_stage1_gate.md

# 阶段 2：5k 筛选（每组 × lr_pi ∈ {3e-4, 1e-3}）
python3 $E/smoke.py --stage c --steps 5000 --group p1 --lr-pi 3e-4 --name s2_p1_lr3e-4_seed0
python3 $E/smoke.py --stage c --steps 5000 --group p2 --init-from stage1_critic_risk --lr-pi 3e-4 --name s2_p2_lr3e-4_seed0
python3 $E/smoke.py --stage c --steps 5000 --group p2 --init-from stage1_critic_risk --mu-hi 0.10 --lr-pi 3e-4 --name s2_p3_lr3e-4_seed0
python3 $E/screen.py s2_* --out screening_stage2
python3 $E/audit_policy.py <run> --step best    # plan 12：在策略自己访问的状态上重做灵敏度审计

# 阶段 3：正式 20k（需 --i-confirm-long-run），另有全局 actor 对照组 --actor global
python3 $E/check_outputs.py                    # 只读完整性检查
```

## 四组的区别只在开关

| 组 | 开关 | 含义 |
|---|---|---|
| G  | `--group p1 --actor global` | exp10 的两标量全局 actor，但用 exp11 的 reward/验收（公平对照） |
| P1 | `--group p1` | 状态 actor，均匀 replay，无风险头 |
| P2 | `--group p2 --init-from stage1_critic_risk` | 状态 actor + 分层 replay + 风险头，critic/风险头先经阶段 1 预训练 |
| P3 | P2 + `--mu-hi 0.10` | box 消融，只在 P2 安全后看 |

`--init-from` 载入 critic、target critic、风险头、它们的 Adam 状态和 replay；actor 与 α 重新从 anchor 初始化。
`run_config.json` 的 `prefill` / `init_from` 字段分别记录离线采样步数、预训练在线步数与更新次数（plan 8：三者分开报告）。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 常量、env（曲率预览、plant 参数下的 a_lat、事件罚）、控制器、fallback、rollout、anchor 初始化、相位分类、验收排序 |
| `boundary.py` | `StratifiedReplayBuffer`（48/8/8 配额，按对象去重）、`RiskModel C_ψ(obs, μ)`、`RunUpLabeller`、按 episode 的 held-out 划分 |
| `instrumented_trainer.py` | SAC-FOP 训练循环：18 字段 meta、回溯风险标签、风险项进 actor loss、actor mask（status/有限/KKT/可选 active-set） |
| `prefill_boundary.py` | 固定 μ 扰动 episode + 同状态分支 rollout，分片写盘、可续跑 |
| `smoke.py` | 分阶段训练入口（`--group`、`--actor`、`--prefill`、`--init-from`、`--freeze-actor`、`--mu-hi`、`--mask-active-set`） |
| `stage0.py` / `stage1_report.py` | 阶段 0 静态门禁 / 阶段 1 放开 actor 的门禁 |
| `screen.py` | 阶段 2/3 汇总表：F1–F6 过滤条件逐条成数，多 seed 按配置聚合 |
| `audit.py` / `audit_policy.py` | 固定 μ 探测态的灵敏度审计（exp10 §20）/ 训练后策略访问态的逐步审计（plan 12，含光滑/非光滑分级与 mask 召回） |
| `probe_critic.py` / `diag_critic_ranking.py` | R1 阶段 2 门禁：critic 对 μ 的排序与蒙特卡洛真值对比 / 排序错误的诊断 |
| `probe_h_sweep.py` / `probe_h_sweep_slopes.py` | 冻结 checkpoint 的 h 扫描（μ0±h 只作用于第一步，h=.002–.03，随机/确定性延续，可分片、可续跑）/ 沿 u(μ) 方向真值与 critic 的斜率，结果见 r1/docs/03 |
| `critic_direction.py` | 跨 checkpoint 的方向检查：复用 h_sweep 的 MC 标签，只重算 Q(s,u±)（含精确重建的 step-0 critic、随机 init 对照、沿 `--init-from` 链的更新计数、Q 与 MC 回报的价值水平对比），结果见 r1/docs/04 |
| `analyze.py` / `check_outputs.py` | 单次运行报告与图 / 产物只读完整性检查 |
| `baseline.py`, `checks.py`, `integration_sweep.py`, `why_exp09_safe.py`, `mu_params.py` | 自 exp10 继承 |
