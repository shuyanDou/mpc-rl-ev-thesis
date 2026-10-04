"""Assemble the detailed Chinese report from completed, offline-only analyses."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,hashlib,math,re

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'output/exp09_mpcc_mu'
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def main():
    a=OUT/'analysis'
    s=json.loads((a/'summary.json').read_text()); o=json.loads((a/'offline_summary.json').read_text())
    b=rows(OUT/'baseline_sweep/results.csv'); v=rows(OUT/'smoke_10k/val_log.csv')
    ep=rows(OUT/'smoke_10k/train_episode_log.csv')
    timing=json.loads((OUT/'smoke_10k/timing.json').read_text())
    now=datetime.now(ZoneInfo('Europe/Stockholm')).isoformat()
    lines=[f'''# exp09 完整分析：MPCC 参数扫描与 SAC-FOP 10k smoke

生成时间：{now}。本轮只读取已完成实验、checkpoint、replay buffer 和本地源码，未创建环境/控制器、未调用 solver、未启动任何训练。改进方法均为后续建议，未应用到本次结果。

## 1. 结论与证据边界

**MPCC 已能完成整圈；SAC-FOP 有局部、阶段性改善，但没有得到稳定优于可靠固定参数基线的策略。当前证据最支持的是：不可达目标熵与早期任务梯度弱相互作用，加上 MPCC 局部分支/数值敏感性，以及终止、奖励和重放语义问题。不是“绝大多数样本的 du/dμ 为零”。**

- 默认 μ=0.100：插值一圈 **7.733995 s**，49步，含起步段9.8s，最终solver零失败。
- 在“完赛、环境violation=0、最终solver零失败”标准下，13个扫描点只有μ=.08/.09/.10合格；最快是μ=.08，**6.951525 s**。但μ=.08的最大横向偏差0.13034m超过名义半宽0.12m，仍在环境容许的0.17m内。因此这里的“合格”不等于严格不越过名义赛道边界。
- 10k最终μ=0.134929：**7.408706 s**，比默认快4.206%，比上述μ=.08慢6.577%，同时有**5次最终求解失败**。如果再要求名义边界0.12m，它此次仍满足几何条件，但求解可靠性不合格。
- 最快学习checkpoint是4k：6.933979s，仅比μ=.08快约0.01755s（0.252%），且有1次求解失败；7k超时。**不能据这一个最好点声称已优化成功。**
- 真实两维控制零梯度比例（逐更新、成功求解样本内的比例再平均）为**{100*s['gradient']['physical_dudp_zero_fraction']['mean']:.5f}%**。上游`zero_dudp_perc`实际记录非零比例，名字反了。
- 理论上本配置日志熵最大约−4.24053，目标−2不可达。最终精确checkpoint α={o['final_policy']['alpha']:.6f}，比初始0.05增大44.54%。全程81.89%的更新中任务与熵梯度方向冲突；早期熵明显主导，后期不是始终主导。

这是一项单seed诊断，不能给各原因分配因果百分比，也不能证明SAC-FOP在race car任务上普遍无效。以下逐条区分“已确认的机制/缺陷”和“待检验的可能贡献”，覆盖当前源码、输出能够识别的主要解释，而不是声称已排除所有未知因素。

## 2. 输出完整性与实验口径

- `timing.json`确认10000步正常完成，耗时{timing['wall_time_s']/3600:.3f}小时；最终checkpoint齐全。
- replay buffer恰有10000条transition；gradient日志1187条，对应504、512、…、9992步的全部预定更新，没有整batch全失败而跳过的更新。
- 204个完整训练episode：181完赛、19越界、4超时，最后还有13步未结束的episode。训练完赛率88.725%，越界率9.314%，超时率1.961%。
- 0至10k共11次独立验证；9/10个训练后checkpoint完赛，10/10都至少有1次最终求解失败。step0与纯MPCC默认点精确一致。
- `loss_log.csv`为平滑窗口，最后一行9899；逐更新gradient到9992、checkpoint和timing到10000。因此loss末行不是10000不代表训练中断。原始最后窗口未写出的信息不能伪造补齐。
- 环境0.2s更新一次控制，周期内保持；plant用10个RK4子步，OCP每段用3个RK4子步。预测时域2s/10段，SQP+EXACT+PROJECT，tol_stat=1e-4，固定输入变化率权重[.01,.05]。这一基线同时改变了网格、时域、固定权重和求解配置，不能将效果只归因于dt。
- 起点s=−2m，赛道一圈为s=0到s=L。“含起步用时”=步数×0.2s；“一圈插值时间”由两次跨线的线性插值得到，不是高频精确计时。环境奖励覆盖起步段。
- 每个扫描μ、每个验证checkpoint均独立controller/solver，ctx=None起步；生成代码复用不等于solver内存复用。
- 原奖励逐条核对10000个training transition，最大误差为0；13条基线轨迹总回报恒等式误差小于1e-8。结果不是由奖励配置错用产生。

输入清单和SHA256见[输入文件清单](analysis/input_manifest.json)。[完整性检查](analysis/artifact_checks.json)覆盖60个checkpoint文件、45个原始CSV，checkpoint ZIP校验通过、网络和优化器张量均有限，控制台日志无Python traceback；未完赛圈时的NaN单独列出，未当成训练数值异常。编译产物仅清点、不执行。历史操作、删除清单和本次处理记录见[实验日志](EXPERIMENT_LOG.md)。

## 3. 纯 MPCC 扫描结果

| μ | 步数 | 含起步(s) | 一圈插值(s) | Return | 完赛 | 最终solver失败 | 最大绝对横向偏差(m) |
|---|---:|---:|---:|---:|---|---:|---:|''']
    for r in b:
        lap=f"{float(r['lap_time_interp_s']):.6f}" if r['lap_time_interp_s'] else '超时'
        lines.append(f"| {float(r['mu']):.2f} | {r['steps']} | {float(r['elapsed_s']):.1f} | {lap} | {float(r['score']):.3f} | {r['completion']} | {r['solver_failures']} | {float(r['max_abs_n']):.5f} |")
    lines.append('''
12/13点完赛，μ=.15超时，全部环境violation=0。但μ从.08增至.20时圈速并不单调：μ=.13比.12快，而.15完全停滞。这说明当前“μ→闭环圈时”受到局部解、约束与动力学耦合影响；不能以“提高进度权重就应更快”判断学习方向。

μ=.15最后10步几乎停在s=2.9177m，v≈0.0006m/s，α≈7.75rad；7k策略最后10步也停在s≈2.8291m，v≈0.0005m/s，α≈7.78rad。二者都进入了接近横向朝向、速度接近零的停滞状态。这是轨迹中可见的失败模式，不仅仅是计时阈值设得太短。

只有离散点被验证，不能由.08/.09/.10成功推断整个[.08,.10]连续区间都可靠。若采用“名义边界0.12m + 零最终solver失败”更严格标准，当前扫描只有默认μ=.10合格；应明确选择哪种验收标准。

### 基线预检历史

| 预检目录 | 结果 | 用途 |
|---|---|---|
''')
    for p in sorted(OUT.glob('probe_*')):
        if not p.is_dir():continue
        r=json.loads((p/'results.json').read_text())[0]
        lines.append(f"| {p.name} | {r['steps']}步，完赛={r['completion']}，越界={r['violation']}，最终求解失败={r['solver_failures']} | 0.2s基线修复过程；非SAC训练 |")
    lines.append('''
## 4. SAC-FOP 训练结果

| 训练步 | greedy μ | 一圈插值(s) | 含起步(s) | Return | 最终solver失败 |
|---:|---:|---:|---:|---:|---:|''')
    for r in v:
        lap='超时' if math.isnan(float(r['lap_time_interp_s'])) else f"{float(r['lap_time_interp_s']):.6f}"
        lines.append(f"| {float(r['timestamp']):.0f} | {float(r['mu']):.6f} | {lap} | {float(r['elapsed_s']):.1f} | {float(r['score']):.3f} | {float(r['solver_failures']):.0f} |")
    lines.append(f'''
1k和4k出现改善，随后退化并在7k超时；最终比默认略快但求解失败更多。4k的圈时比5k短，但5k的reward略高，显示训练/评价指标并非完全同一个目标（起步段与终点越过量也参与reward）。

训练不是固定μ逐圈搜索：actor有两个可学习标量（高斯均值、log_std），不读状态，每0.2s重新随机采μ。实际μ标准差{ o['mu']['std']:.5f}、相邻同episode步骤的μ平均绝对变化{ o['mu']['mean_absolute_step_change']:.5f}，约占整个box宽度32.9%。最终随机策略μ标准差{ o['final_policy']['stochastic_mu_std']:.5f}，P(μ>.10)={o['final_policy']['probability_mu_above_point10']:.2%}；探索没有收缩到稳定固定参数附近。

![扫描和验证](analysis/performance.png)

![闭环轨迹](analysis/trajectories.png)

轨迹图包含起步段，将s按一圈长度取模映射至赛道；黑实线为名义0.12m边界，点为0.2s步末位置，点间连线不能保证子步内一直满足边界。

![训练分布与失败位置](analysis/replay_health.png)

![checkpoint参数分布](analysis/policy_distribution.png)

![训练回报与提前失败的奖励排序](analysis/reward_ranking.png)

## 5. 熵矛盾与梯度证据

### 5.1 目标不可达的推导

代码对物理μ密度计算log_prob，包含区间缩放修正。μ支持宽度W=.12，任意连续分布的微分熵满足H(μ)≤ln(.12)=−2.120264。此结论可由对区间均匀分布的KL散度非负直接得到，与高斯参数化无关。

`entropy_norm=参数维度/动作维度=1/2`，所以代码使用H_log=2H(μ)，其上界为−4.240527；默认`target_entropy=−2`高于这个上界。

温度损失为`Lα=−α E[log_p+H_target]=α(H_log−H_target)`，故`dLα/dlogα=α(H_log−H_target)<0`，梯度下降在期望上不断增大α，没有可达的有限温度熵平衡。padding只带来很小的密度偏差，不会消除2.24的缺口。minibatch熵估计可短暂超过理论上界，不是分布真熵超过上界。

最终checkpoint直接积分得到H_log={o['final_policy']['entropy_normalized']:.6f}，接近上界而远低于−2；α从0.05到{o['final_policy']['alpha']:.6f}。这证明方向符合理论，但**本次没有α数值爆炸**，不能把“理论无有限平衡”说成“10k里已发散”。SAC的自动温度框架见[原始论文](https://arxiv.org/abs/1812.05905)；上述区间上界和代入数值为本报告推导。

### 5.2 全程与分阶段梯度

上游`zero_dudp_perc=1−mean(isclose(norm(du/dp),0))`是非零比例，且包含虚拟v_theta。本轮额外记录真实油门变化率与转向变化率的两维导数，实际零比例约0.02416%，不支持“绝大多数样本无可用导数”。

| 步数区间 | 更新数 | 熵/Q梯度范数比中位数 | 熵梯度更大占比 | 方向冲突占比 | 任务均值参数梯度均值 | 熵均值参数梯度均值 |
|---|---:|---:|---:|---:|---:|---:|''')
    for r in o['gradient_phases']:
        lines.append(f"| {r['start']}–{r['end']} | {r['updates']} | {r['entropy_Q_ratio_median']:.3f} | {r['entropy_larger_fraction']:.2%} | {r['opposing_fraction']:.2%} | {r['task_mean_gradient']:.5f} | {r['entropy_mean_gradient']:.5f} |")
    lines.append('''
这些是对网络参数的实际梯度分解，尚未经Adam预条件，因此比“仅比较loss”更直接，但不能将范数比等同于最终参数位移比。均值参数的正梯度经下降会拉低greedy μ，负梯度会拉高μ；各阶段任务项平均想降低μ，熵项平均想提高μ，形成竞争。最后阶段任务总梯度范数往往更大，其中还包括log_std分量，不能据此推断均值更新就完全由任务控制。

### 5.3 有限差分不能只看中位数

ε=1e−4时相对误差中位数3.98%、余弦中位数0.99977，但8个状态中仅5个相对误差<5%；s=2.7096m处约39.6%，起步s=−2m和s≈1.9397m处接近100%。例如起步解析导数d(u0)/dμ≈0.859，而FD≈1075.5。三次solver均返回0也没有消除这一差距。

ε=1e−3时误差中位数70.2%，s≈1.9397m的方向余弦约−0.986，甚至反向。最合理的解释是局部导数与有限容差/分支选择下实际执行的求解映射不一致；现有资料不足以进一步区分非唯一局部解、病态KKT及收敛精度各自贡献。不能把这项审计概括为“梯度全部正确”，也不能概括为“梯度全部错误”。

![梯度与熵](analysis/gradient_entropy.png)

![逐状态有限差分](analysis/finite_difference_audit.png)

## 6. 与 cartpole 的横向比较

参照的是`logs/exp03_cartpole_sac_fop/seed0_20000steps`，并核对归档git hash `cf0618fe137af930a5f2a94ac3d6a73463a86463`。该版本实际只学习xref1∈[−2π,2π]；Q/R是固定参数，脚本注释不能代替实现。

| 项目 | race car | cartpole |
|---|---|---|
| 参数/动作维度 | 1/2 | 1/1 |
| 参数盒宽度 | .12 | 4π≈12.566 |
| 日志熵上界/目标 | −4.2405 / −2，不可达 | 2.5310 / −1，可达 |
| actor | 两标量，观测无关 | 状态相关256×256×256 MLP |
| critic / actor学习率 | .0003 / .003 | .001 / .001 |
| batch / update_freq | 64 / 8 | 64 / 4 |
| 开始更新 | 504步，先收集500步数据 | 首个足量batch后约64步 |
| 更新预算 | 1187次 | 前10k约2484次，20k约4984次（按配置推算） |
| gamma / tau | .99 / .02 | .99 / .005 |
| loss日志平滑窗口 | 200环境步 | 10000环境步 |
| 验证rollout数 | 1，fresh solver | 配置20 |

| loss指标 | race首→尾窗口 | cartpole首→20k尾窗口 |
|---|---:|---:|''')
    for metric in ['q_loss','pi_loss','alpha','q','q_target','masked_samples_perc','zero_dudp_perc','entropy']:
        r=s['race_10k'][metric];c=s['cartpole_20k'][metric]
        lines.append(f"| {metric} | {r['first']:.6g} → {r['last']:.6g} | {c['first']:.6g} → {c['last']:.6g} |")
    lines.append('''
race的Q变负、pi_loss变大，与负回报尺度一致，不是单独的发散证据。平均Q接近平均target也不代表逐样本拟合好或dQ/du正确：race尾部q_loss≈449，TD RMSE约21.18，与每步奖励标准差13.61同量级。cartpole奖励、状态和目标尺度完全不同，原始MSE不能直接横比优劣。

cartpole归档的“zero_dudp”平均约29.23%其实是非零比例，即成功求解样本中约70.77%为零；它仍能优化。cartpole的masked比例还比race大。这两个反例都否定“只要零比例/solver失败比例高就必然解释训练差”的单指标推断。

cartpole验证回报从0.837到15.494，10k约9.419，但12k和14k也明显退化，并非单调稳定。比较既有成功案例有助于定位实现差异，但不是控制变量实验。完整首10k/全20k统计见[loss对照CSV](analysis/loss_comparison.csv)。

![Loss大小和趋势对比；Q/actor loss采用symlog](analysis/loss_comparison.png)

## 7. 逐项原因、证据和对应改进

等级说明：**已确认**表示源码或保存数据证实该机制存在，不等于已证明其独立因果贡献；**强线索**表示多个观测一致支持；**待验证**表示合理可能性，目前缺少受控比较。P0应先修复/明确，P1随后检查，P2为性能或证据完善。以下不启动任何新的训练。
''')
    causes=[]
    def cause(title,level,evidence,fix,check):causes.append((title,level,evidence,fix,check))
    cause('物理参数熵与默认目标不在可达范围内','P0，已确认',
        'H_log≤−4.2405却要求−2，1187次更新的熵gap均为负；α持续上升。它把策略推向较高熵分布而非稳定最优μ。',
        '选定一种一致约定：在z=(μ−.14)/.06空间计熵，目标仍用−2（当前归一化方式）；或保留物理密度，把目标改为2×(−1+ln .06)≈−7.626821。后者等价于归一化每参数目标−1的常用启发式。不能只把−2改成−1，也不能缩窄μ box而不重新计算目标。',
        '先做无需训练的分布积分与目标可达性检查；后续才用相同预算的单变量对照验证性能，不能预先保证修复后圈速提高。')
    cause('早期critic尚弱，actor更新被熵驱动','P0，强线索',
        '500–2000步，熵/Q梯度范数比中位数32.37，99.47%的更新熵更大；此时greedy μ从默认朝盒中心移动。actor lr=.003是critic的10倍，采样warm-up不等于critic已预训练。',
        '在奖励/target语义正确后，让critic先拟合再放开actor；减小actor lr到与critic同量级或采用延迟actor更新，先以梯度分解与离线误差阈值决定何时放开，而不是照搬cartpole步数。固定小α可以作为未来定位温度问题的对照，不应掩盖不可达目标。',
        '比较早期Q梯度、熵梯度及greedy μ轨迹；降低actor lr只是候选，不能从现有run判定最佳值。')
    cause('越界被当作可以继续bootstrap的截断','P0，已确认',
        '全部19条越界末步均done_buffer=False；环境把越界归truncated，buffer只保存terminated，target为r+γ(1−te)Q_next。对于“越界就是失败结束”的任务定义，学习目标与实际episode结束不一致。',
        '单独记录completion、violation、time_limit。若越界定义为吸收失败，done_for_value=completion OR violation；如果20s是任务的硬截止而非采样截断，还需显式处理截止并把剩余时间加入状态。若是外部采样time limit则继续bootstrap，不能一律把terminated OR truncated都当done。',
        '用保存的19条越界transition核对target mask，并为成功终止/失败终止/外部时间截断分别建立小型语义检验。Gymnasium约定区分真正终止与外部截断，而本任务当前的分类需要修正。')
    cause('指定reward允许提前失败优于完整完赛','P0，已确认的奖励排序反例',
        '181完赛、19越界中，有5次越界return高于默认完整完赛，2次高于μ=.08完赛。step738对应2.8s越界return≈−292.82，高于完整完赛−374.70；step3395越界return≈−351.65也更高。负时间成本累计后，150的失败惩罚并不自动保证完赛优先。',
        '在保留用户当前reward的前提下，采用完成/安全优先的约束或词典序评价，避免按单一return选策略；先联合修复失败终止语义。如果将来允许改reward，可依据回报边界增加失败代价/完成奖励，或明确失败吸收状态的剩余时间成本。不能偷偷改本轮reward。',
        '先对已有完整/失败轨迹做排序单元检查。只增加约81.89的惩罚可压低上述最高失败相对μ=.08的排序，但这是该数据样本的下界示例，不是普适安全惩罚设计。')
    cause('重放当前状态时错误地前移warm-start','P0，已确认的语义不一致；影响量待验证',
        'buffer保存的是在o_t求解得到的ctx_t；更新调用pi(o_t,ctx_t)和pi(o_{t+1},ctx_t)。planner只要ctx非空就shift一段，所以前者对同一时刻也shift，后者才符合在线推进一段的含义。',
        '给planner明确的初始化模式：在线下一步shift；重放当前状态使用原ctx_t而不shift；重放next-state再shift。或同时保存求解前后context并显式选择。不要依靠“有ctx”推断时间已前进。',
        '在固定保存状态比较o_t重求解的动作与导数，区别相同状态重优化和下一状态warm-start；当前没有执行新solver对照，所以不能宣称已测出它造成多少退化。')
    cause('隐式导数与实际有限容差求解映射不一致','P0，已确认的局部反例',
        'ε=1e−4在起步与s≈1.94m误差接近100%，即使所有返回状态为0；ε=1e−3可反向。批次全三维J范数最大值曾达1477，而典型批次中位范数约0.26，存在极端尾部。',
        '记录KKT残差、活动约束、后向factorization状态和条件数代理；用多个ε、float64与共同初始化核查关键状态。在局部解/精度明确前，不应靠放宽status或强行放大导数。必要时改善正则化、约束缩放与解选择连续性，并将不可靠敏感度明确标记。',
        '当前FD仅覆盖默认μ轨迹的8状态，不能推广到全部训练分布；从现有反例优先排查起步和弯道。梯度裁剪可抑制尖峰，但不能修正错误方向。')
    cause('μ box包含求解不可靠与停滞分支','P0，已确认',
        '除μ=.08/.09/.10外，其余扫描点均有最终solver失败或超时。μ=.15停滞；7k学到的μ=.124216也停滞，说明坏分支不能用单个μ阈值完全描述。',
        '先验证默认附近的鲁棒邻域及状态覆盖，再确定可学习box；用连续性、KKT、约束和完赛联合准入，而非只按某点最快圈时。缩窄box必须同步修正熵尺度。',
        '目前三个离散成功点不构成连续区间安全证明；后续如核查邻域属于控制器验证，不应直接跳到更大训练。')
    cause('求解失败动作仍进入环境，mask也会选择性排除困难状态','P0/P1，已确认机制',
        f"replay有{o['solver_status_counts']['2']}个MAXITER和{o['solver_status_counts']['4']}个QP_FAILURE，共5.23%动作来自最终非零状态。训练batch mask平均约7.74%，会让学习集中于能求解的样本。但19次真正越界全部发生在当前solver status=0之后，故status不是安全判据。",
        '设置明确的失败回退控制与紧急安全策略，记录是否回退；学习时区分solver失败、真实约束失败与可用导数。对困难状态做分层覆盖/诊断，不能仅丢掉它们然后报告“梯度健康”。若回退改变动作，buffer必须记录实际执行动作。',
        '分别报告环境失败率、rollout solver失败率、update筛除率，保持三个分母清晰；不能只用masked比例给整个算法定性。')
    cause('随机μ每步变化大，训练分布与固定μ验证不同','P1，已确认分布差异',
        '同episode每步|Δμ|均值0.03951，最终μ标准差0.03463；最终约80.26%采样μ>.1，包含大量未被扫描证明可靠的参数。训练学的是随机切换μ的soft回报，验证是单个greedy μ的整圈回报。',
        '首先修复目标熵，使探索强度可以下降；再考虑限制参数变化率、低频更新或episode级策略。若整圈锁存μ，critic状态和Bellman更新必须包含锁存μ/剩余持续时间，或使用一致的半马尔可夫/episode级目标。不能仅把rollout锁存而保持原逐步更新公式。',
        '本轮没有锁存，所以旧实验“锁存与更新不一致”不能直接套在本轮；这里的证据是逐步随机探索与greedy评估目标不同。')
    cause('参数盒缩放削弱任务梯度，而熵梯度不带同样缩放','P1，已确认的链式尺度机制',
        'μ=.14+.06tanh(z)，最大|dμ/dz|≈.06，默认附近约.0333；cartpole参数尺度2π，中心最大导数6.283。两个任务对actor网络的梯度尺度天然不同，不能只复制网络/目标熵启发式。',
        '统一参数和熵的归一化约定，记录完整链条dQ/du、du/dμ、dμ/dz；按这些尺度调整初始化、学习率与参数化。不要直接扩大μ box来放大梯度，因为这会引入更多不可靠控制器。',
        '缩放差异是可推导事实，但cartpole实际输入状态、Jacobian和网络不同，不能把两者最终梯度比简单断言为104.7倍。')
    cause('critic值拟合与动作梯度质量不足，尤其早期','P1，强线索；具体误差贡献未证实',
        f"早期任务梯度很弱，race尾部TD RMSE≈21.18；最终两个critic在replay上值差中位数{o['critics']['value_disagreement_median']:.3f}，动作梯度反向比例{o['critics']['opposed_action_gradient_fraction']:.2%}。两个critic通常方向相近，但一致不代表正确，训练分布窄时可共享偏差。",
        '先修复target与动作/context语义，再检查独立轨迹上的value误差和局部动作排序；可候选采用critic预热、延迟actor、合理reward/Q归一化或Huber loss。归一化reward时要同步考虑α，否则改变任务/熵相对权重。',
        '保存行为的折扣回报均值约−255，最终Q均值约−191，但它们对应不同策略且前者不含soft熵项，不能据64的差值直接宣布critic高估。当前未重新训练critic。')
    cause('相同10k环境步并不等于相同学习预算','P1/P2，已确认差异，是否不足待验证',
        'race仅1187次更新，cartpole前10k按配置约2484次；race critic lr更低，actor lr更高。race耗时约2.97小时并不意味着critic获得了更多训练，主要时间消耗在可微优化器。',
        '按优化器更新数、有效样本数、物理episode覆盖与墙钟同时比较。先修复机制，再决定是否增加critic相对更新量或优化batch并行；不应在目标熵错误时直接延长至50k。',
        '这是预算差异而非“10k必定不够”的证明；本次严格不续训、不启动更大实验。')
    cause('0.2s控制周期、积分精度与非线性闭环耦合','P1，已确认数值敏感性',
        '默认10子步可精确重复；改20子步仍完赛但圈时7.1800s而非7.7340s，并有1次求解失败，变化大于最终SAC相对默认0.3253s的改善。OCP用3子步，plant用10子步；低频控制还使一次动作影响较大。',
        '保持用户0.2s控制周期，统一/验证内部积分精度及模型数值精度；用收敛性检查确定积分设置，必要时在0.2s动作保持下细化预测积分和约束检查。区分控制更新周期与积分子步，不必擅自退回0.02s控制。',
        '只有两种积分精度且只测默认μ，不能证明SAC改进全部是数值伪影，但足以阻止把小差异解释为鲁棒物理圈速收益。')
    cause('名义模型/plant失配与饱和未完全一致','P1，已确认失配，影响量待验证',
        'plant motor×.85、阻力×1.30；即使solver成功，一步v预测RMSE约0.06146m/s。replay中steering状态饱和2.08%、throttle饱和0.07%；plant会截断D/δ，OCP主要通过软约束处理，并非完全相同的映射。',
        '核对饱和、执行器与约束模型；优先保证nominal控制器在目标plant中的鲁棒余量。可考虑offset-free补偿或更相关的可学习模型/约束参数，但应先用单因素验证其可优化性。',
        'FOP本来就允许critic从真实plant学习Q；失配不自动意味着链式法则错误。这里的问题是失配结合软约束/局部解可能使控制器性能对μ难以平滑改善。')
    cause('名义赛道约束、violation判据和学习安全目标不一致','P0/P1，已确认',
        '名义半宽0.12m，环境直到0.17m才处罚终止；μ=.08/.09各自最大|n|>.12m却报告无violation。训练中1.51%的步末状态越过名义边界，不能称为始终在赛道内。',
        '明确论文/实验中安全指哪一条边界，分别记录名义越界与容差越界；按所选标准筛选baseline和checkpoint。若将来要求严格0.12m，需修改约束/安全滤波与reward/终止的一致性，并重新定义比较协议。',
        '当前所有“环境无violation”保持原始定义，不回写原CSV；报告对μ=.08的称谓已限定为环境判据下的最优。')
    cause('heading超出声明观测范围，critic遇到范围外输入','P1，已确认输入问题；学习影响待验证',
        'replay的5.30%状态α超出[−π,π]；ScalingExtractor线性归一化但不裁剪，因此会送入超出[0,1]的heading特征。两个停滞轨迹α≈7.77rad，说明声明bounds并非实际保证。',
        '对critic使用sinα/cosα或一致的角度规范化，更新observation_space；避免简单clip掩盖不同朝向。若给MPCC加前向朝向约束/代价，需要考虑已失稳状态的可行恢复和fallback。',
        '范围外输入不等于NaN，且本轮actor不读状态；主要可能影响critic泛化和停滞区域的Q，不应误说成actor归一化直接出错。')
    cause('warm-start内部状态未进入critic，局部分支可形成隐状态','P1，强线索',
        '控制器动作依赖物理obs、μ及历史primal/dual iterate。若每次收敛到同一唯一解，历史不重要；现有FD和闭环分支敏感性说明不能假定如此。Q(o,u)没有显式表示后续控制所依赖的solver分支。',
        '优先让求解映射对初始化稳定；若仍保留强历史依赖，考虑一致的context特征/记忆策略，并保证replay及target带有对应状态。不要把任意旧context当成可交换的初始化。',
        '现有数据支持隐藏状态风险，但未在完全相同obs、不同历史下受控比较，不能称已证明POMDP是主因。')
    cause('观测无关、仅μ可学的策略能力有限','P2，可能贡献；不是解释默认被超越失败的充分理由',
        '网络只能调整一个全局参数分布，不能按直道/弯道/失配状态调节。μ只调虚拟进度收益，其余轮廓、滞后、输入和终端项固定，无法直接修正所有模型误差。',
        '先让标量策略可靠地利用已有固定μ改善空间，再考虑轻量状态/曲率相关μ策略；更换可学习参数前先验证动作灵敏度和安全区间，避免一开始高维化。',
        'μ=.08本身已是更快的固定点，当前标量actor足以表达其附近。因此“网络太小”不能解释为什么连此简单基线也没有稳定超过。')
    cause('折扣progress奖励不再只是固定距离常数','P1/P2，已确认目标差异，贡献待验证',
        '不折扣时Σds在完赛轨迹上近似固定；γ=.99后Σγ^t ds取决于推进时序，因此同样总距离、不同早晚速度的回报不同。相同γ在0.2s下约20s有效物理跨度，在旧0.02s下约2s。',
        '明确主要目标是折扣混合回报还是完整圈时。保留当前reward时以完成/圈时单独验收；若未来允许改变shaping，可考虑满足potential-based形式的γΦ(s_next)−Φ(s)，并正确处理终端势函数。',
        '不能把用户指定reward直接替换成−dt；建议涉及目标变更时应作为新协议，不能与当前结果混为单变量对照。')
    cause('起步段、终点超越量和离散计时造成排序偏差','P1/P2，已确认',
        'reward从s=−2m开始且支付超过终点的ds；圈时报告只算s=0至L。同一步数的不同终点越过量也改变score。4k/5k的score与一圈圈时排序相反，4k对μ=.08的时间优势仅0.01755s，远小于0.2s采样周期。',
        '固定明确的计时起终点，记录含起步和真实圈时；若以后修改环境，可在跨终点事件内插并按相同比例处理剩余dt/ds，或限制终点progress支付。评价时至少并列score、完赛、solver状态和圈时。',
        '线性插值可以给出亚步长估计，但不是亚步长测量精度保证；不能仅凭毫秒级差异选“最佳策略”。')
    cause('actor/Q/target更新时标与回放分布持续漂移','P2，可能贡献',
        'race τ=.02、每8步更新；target e-fold约49.5次更新即396环境步。cartpole τ=.005、每4步约798步。replay含早期μ分布及失败动作，后期策略已接近盒中心，Q目标也从接近0迁移到明显负值。',
        '先控制主要缺陷，再按Q误差和目标漂移调节target时标；记录分阶段、分轨道位置覆盖，必要时采用合理回放采样或较慢actor。不能凭τ不同就断言它一定过大或过小。',
        '本次没有τ/gamma/采样消融；该项优先级低于熵可达性和终止/context语义。')
    cause('参数熵不等于真实动作熵，盲目开启FOPC也不充分','P2，概念性限制',
        '固定状态下，一个μ映射到两维控制通常只形成一维曲线；本轮优化的是参数熵，再做维度归一化，并非二维动作空间的通常密度熵。较高参数熵不保证有效、安全的动作探索。',
        '先让参数空间熵和目标自洽；如研究动作探索，应明确采用曲线上的诱导测度/Jacobian还是独立动作噪声，并审查秩与退化情况。FOPC或FOA是不同方法对照，不能当作无条件开关式修复。',
        '此项本身不证明FOP设计无效；cartpole案例也不能替代race中参数-动作映射的检查。')
    cause('验证和日志限制掩盖失败或制造过强结论','P2，已确认证据限制',
        '只seed0，每次只有1个fresh验证；loss窗口在两任务差50倍；verbose=False没有train_trajectory/policy CSV，但完整replay可恢复。只看平均return会混合成功、越界与超时，只看median FD会漏掉关键坏状态。',
        '保留原始逐更新梯度、成功/失败分组、完整状态码、KKT与μ轨迹；报告最差及分位数。checkpoint按预先声明的安全/圈时准则筛选，不只挑最大reward。将来需要跨种子/扰动评估才能形成稳健结论。',
        '本轮已补做完整replay的离线分析、输入清单和图表；没有补造缺失日志，也没有将训练数据的离线critic检查称为独立测试。')
    for i,(title,level,evidence,fix,check) in enumerate(causes,1):
        lines.append(f'### {i}. {title}\n\n**等级：{level}。**\n\n证据与机制：{evidence}\n\n对应改进：{fix}\n\n如何确认及限制：{check}\n')
    lines.append('''
## 8. 不应继续当作主要原因的解释，以及低优先级代码问题

1. **“zero_dudp接近1，所以几乎全是零导数”——被实现和新日志否定。** 这个字段是非零比例；物理两维真实零比例仅0.02416%。
2. **“本次reward系数没按要求配置”——被全部10000条transition恒等式检查否定。** 问题是指定reward的目标排序，不是系数写错。
3. **“扫描复用同一个μ solver导致串扰”——本轮已独立构造对象。** 仍存在的是相同μ内部沿轨迹的历史/分支依赖。
4. **“前向用了正则化/近似Hessian，所以后向必定同样错误”——不成立。** 本地leap-c单独构造EXACT、无正则化的后向solver；正确性仍需检查残差、活动约束、分支和factorization。对应[acados灵敏度接口](https://docs.acados.org/python_interface/index.html)说明了参数化灵敏度计算所需的准备步骤，具体本地实现以源码为准。
5. **“params/actions越出box或原始动作被偷偷clip导致全部梯度失效”——不支持。** 实际μ始终在box内，10000条原始动作全部在动作bounds内；但D/δ状态饱和确实少量发生，已列入第14项。
6. **“多次validation复用context污染”——本轮每次fresh solver，只有1 rollout，step0精确匹配基线。** 这是旧版本曾有的风险，本轮不能重复当作已发生原因。
7. **“batch状态数组被下一次solve覆盖”——已核对acados的status属性返回`.copy()`，不是共享视图。** 没有证据存在该mask覆盖问题。
8. **“loss正数/上升、Q负数就是SAC发散”——不成立。** 必须结合奖励尺度、TD误差分布、梯度与独立性能；本轮没有checkpoint非有限值，也没有温度数值爆炸。
9. **广播和分布实现的小问题需要清理，但没有证据主导本次退化。** `log_p`形状(B,1)、`min_q_pi`形状(B,)形成(B,B)后取mean；无权重算术mean下恰好与期望分离后相同，所以当前梯度等价，主要是浪费内存且易在以后加权时出错。应统一为(B,1)。SquashedGaussian用clamp后的std采样却用未clamp的log_std算密度，触发边界时不一致；保存的10个checkpoint log_std均在[−4,2]内，尚无证据该分支造成当前问题。padding的密度缩放也有微小偏差，应统一，但不足以解释2.24的熵目标差距。deterministic路径的log_prob含变换项，也不是真实Dirac密度；本轮验证只用reward/轨迹，未据它更新温度。

## 9. 改进顺序：先让诊断对象一致，再讨论优化能力

**第一优先级：修复可推导/可定位的协议和实现问题。**

1. 固定环境、计时与“安全”的定义；保留本次0.2s和原reward作记录，明确是否接受0.05m边界容差。
2. 统一熵坐标与目标，先证明目标可达；将失败终止与外部time limit分开；修正replay当前状态的warm-start移位。
3. 处理reward对提前失败的偏好。若reward系数必须原样保留，优先引入可行/完成优先约束，不仅以scalar return作为成功准则。
4. 针对起步、s≈1.94m以及停滞位置做solver连续性/KKT/积分精度核查；设定真实安全fallback与独立状态码日志。不要把放宽tol当作稳定性修复。

**第二优先级：使有限更新预算用于可靠的任务梯度。**

5. critic充分预热、放慢actor或延迟更新；在自洽的熵目标下让随机μ变化收缩。根据实际梯度比而不是loss绝对大小调节。
6. 先验证标量μ能可靠接近已知可行固定点，再考虑曲率相关策略或扩大参数集合；任何缩窄/扩大box都同步变更熵尺度。
7. 如未来开展对照，保持相同环境、solver、奖励和计时口径，单项修复后再组合；先对比默认与固定参数最优，而非只与随机初始网络比较。

**本次没有执行以上修改后的训练、没有延长10k、没有启动新的solver rollout。** 现有证据能确定具体机制和排除若干错误解释，但无法证明任一修复单独足够恢复圈速优化。

## 10. 阅读路径与复现本次离线分析

- 本文：[SUMMARY.md](SUMMARY.md)；补充数表与通用说明：[analysis/ANALYSIS.md](analysis/ANALYSIS.md)。本文补充名义/环境安全判据、FD尾部、失败奖励排序的细化证据。
- 机器可读：[summary.json](analysis/summary.json)、[offline_summary.json](analysis/offline_summary.json)。
- 原始训练恢复表：[replay_diagnostics.csv](analysis/replay_diagnostics.csv)；checkpoint分布：[checkpoint_policy.csv](analysis/checkpoint_policy.csv)；梯度分段：[gradient_phases.csv](analysis/gradient_phases.csv)。
- critic离线表：[critic_replay_diagnostics.csv](analysis/critic_replay_diagnostics.csv)。它是训练回放数据上的描述性检查，不是新环境中的泛化测试。
- 实现核对入口：[训练循环与梯度记录](../../scripts/race_car/exp09_mpcc_mu/instrumented_trainer.py)、[本轮配置](../../scripts/race_car/exp09_mpcc_mu/smoke.py)、[环境与独立solver构造](../../scripts/race_car/exp09_mpcc_mu/common.py)、[warm-start调用](../../leap_c/examples/race_car/mpcc_learnable_planner_v2.py)、[上游熵约定](../../leap_c/torch/rl/sac_fop.py)。
- 图：[参数扫描与验证](analysis/performance.png)、[轨迹](analysis/trajectories.png)、[loss对照](analysis/loss_comparison.png)、[PDF版loss图](analysis/loss_comparison.pdf)、[梯度与熵](analysis/gradient_entropy.png)、[replay健康度](analysis/replay_health.png)、[参数分布](analysis/policy_distribution.png)、[逐状态FD](analysis/finite_difference_audit.png)。

```bash
cd /home/shuyan/thesis/external/leap-c
LD_LIBRARY_PATH=/home/shuyan/thesis/external/acados/lib /home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/offline_diagnostics.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/analyze.py
/home/shuyan/thesis/.venv/bin/python scripts/race_car/exp09_mpcc_mu/check_outputs.py
python3 scripts/race_car/exp09_mpcc_mu/write_report.py
python3 scripts/race_car/exp09_mpcc_mu/status.py
```

以上五个命令只做离线后处理。不要运行baseline.py、smoke.py或audit.py来复现本文分析；audit.py会调用solver做控制验证，而本次已经直接读取此前保存的audit结果。

外部来源仅用于解释一般算法语义：[SAC自动温度原论文](https://arxiv.org/abs/1812.05905)、[Gymnasium终止/截断约定](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)、[acados接口](https://docs.acados.org/python_interface/index.html)。具体问题、数值与优先级均来自本地实验和上述推导，不是从外部资料直接套用结论。
''')
    body='\n\n'.join(lines)+'\n'
    body=re.sub(r'(?m)(^\|[^\n]*\|)\n(?:[ \t]*\n)+(?=\|)',r'\1\n',body)
    (OUT/'SUMMARY.md').write_text(body)
    manifest=[]
    input_dirs=[p for p in OUT.iterdir() if p.is_dir() and (p.name.startswith('probe_') or p.name in ['baseline_sweep','smoke_10k','audit'])]
    for folder in input_dirs:
        for p in sorted(folder.rglob('*')):
            if p.is_file():manifest.append(dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    reference=[]
    cart=ROOT.parents[1]/'logs/exp03_cartpole_sac_fop/seed0_20000steps'
    for p in sorted(cart.glob('*')):
        if p.is_file() and p.suffix in ['.csv','.yaml','.json']:
            reference.append(dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    scripts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(Path(__file__).parent.glob('*.py'))]
    (a/'input_manifest.json').write_text(json.dumps(dict(generated_at=now,files=manifest,cartpole_reference_inputs=reference,experiment_and_analysis_scripts=scripts),indent=2))
    print(json.dumps(dict(report=str(OUT/'SUMMARY.md'),causes=len(causes),input_files=len(manifest)),ensure_ascii=False))

if __name__=='__main__':main()
