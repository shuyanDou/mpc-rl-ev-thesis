# exp09：0.2 s MPCC + 一次 10k SAC-FOP smoke

本目录是 2026-09-10 重做实验的入口。上一级旧 `exp09_mpcc_mu.py` 是历史实验脚本，其 0.02 s 配置、旧模式与本轮不通用。

所有结果和编译产物写入 `external/leap-c/output/exp09_mpcc_mu`。脚本从自己的路径解析项目根目录，不依赖工作目录；自动设置 acados 动态库路径。使用项目已有的虚拟环境。

```bash
cd /home/shuyan/thesis/external/leap-c
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/baseline.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/smoke.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/audit.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/analyze.py
```

输出目录已存在时基线/训练/审计入口拒绝覆盖，分析入口可以重跑。以上命令是复现顺序，本轮已经生成的结果无需重新训练。smoke 的预算固定为 10,000 环境步，没有 formal 模式。

## 固定实验配置

- μ box=[0.080,0.200]，间隔0.010，共13点；默认μ=0.100。
- 环境控制周期0.2 s；控制在周期内保持不变，10个RK4子步仅作积分。
- Frenet MPCC v2，2 s/10段，SQP、EXACT Hessian、PROJECT正则化，tol_stat=1e-4。前向PROJECT与独立后向无正则化EXACT敏感度solver分离。
- 固定变化率权重 r_D=0.01、r_delta=0.05；其余原MPCC权重不变。这个调整是让0.2 s基线完赛的组成部分，不能解释成仅改变dt的实验。
- mismatch：Cm1×0.85、Cr0×1.30、Cr2×1.30，与此前race car设置一致。
- `120*ds - 186*dt + 30*completion - 150*violation`。
- 每个扫描μ、每次验证新建独立controller/solver；ctx从None开始。
- 环境从s=-2 m出发。`elapsed_s`包含起步段；`lap_time_interp_s`是s=0至s=L的线性插值一圈时间。

## 文件

- `common.py`：环境、控制器、轨迹记录和圈时定义。
- `baseline.py`：纯MPCC扫描，可用`--probe`做单点基线预检。
- `instrumented_trainer.py`：复制本地SAC-FOP更新循环并添加诊断，损失与更新顺序不变；全失败batch跳过，避免空均值NaN。
- `smoke.py`：唯一一次10k训练和独立验证。
- `audit.py`：无训练的积分加密、默认μ重复、中心差分灵敏度检查。
- `analyze.py`：只读CSV，生成中文报告、对照表及PNG/PDF图。

## 阅读结果

优先阅读输出目录的 [SUMMARY.md](../../../output/exp09_mpcc_mu/SUMMARY.md)，其中逐条列出23项原因、证据、改进与验证方法；补充数表在 `analysis/ANALYSIS.md`、`analysis/summary.json` 和 `analysis/offline_summary.json`，操作记录在 `EXPERIMENT_LOG.md`。

### 已完成实验的离线后处理（不训练、不调用solver）

```bash
cd /home/shuyan/thesis/external/leap-c
LD_LIBRARY_PATH=/home/shuyan/thesis/external/acados/lib /home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/offline_diagnostics.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/analyze.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/check_outputs.py
python3 scripts/race_car/exp09_mpcc_mu/write_report.py
python3 scripts/race_car/exp09_mpcc_mu/status.py
```

`offline_diagnostics.py`读取本地保存的replay/checkpoint，用已有critic权重做离线前向/梯度诊断；不创建环境或控制器、不更新权重。`write_report.py`汇总报告与输入哈希清单。前面的`audit.py`会调用solver，不属于这组离线命令。

**日志兼容性：** 上游 `zero_dudp_perc` 实际是**非零比例**。本轮保留此列以便对照cartpole，另记 `dudp_zero_fraction`、`physical_dudp_zero_fraction`。后者只统计真实的两维控制，排除虚拟v_theta。所有梯度比例都在求解成功样本中计算，失败比例单独记录。

**限制：** 一次10k smoke只能诊断当前设置，不是跨种子收敛结论。默认物理μ熵目标不可达的问题会保留在这一次训练中取证；没有额外的熵修复对照训练。
