"""Read existing CSVs only; generate comparison tables, figures and a Chinese report."""
from pathlib import Path
import csv
import json
import os
import math
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'output/exp09_mpcc_mu'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(path):
    with path.open() as f:
        return [{k: (float(v) if v not in ('True','False','') else {'True':1.,'False':0.,'':float('nan')}[v])
                 for k,v in row.items()} for row in csv.DictReader(f)]

def col(rows,key): return np.array([r[key] for r in rows])

def main():
    dest=OUT/'analysis'; dest.mkdir(exist_ok=True)
    race=read(OUT/'smoke_10k/loss_log.csv')
    grad=read(OUT/'smoke_10k/gradient_log.csv')
    cartdir=ROOT.parents[1]/'logs/exp03_cartpole_sac_fop/seed0_20000steps'
    cart=read(cartdir/'loss_log.csv')
    baseline=read(OUT/'baseline_sweep/results.csv')
    val=read(OUT/'smoke_10k/val_log.csv')
    cv=read(cartdir/'val_log.csv')
    ep=read(OUT/'smoke_10k/train_episode_log.csv')
    default=next(r for r in baseline if abs(r['mu']-.1)<1e-12)
    safe=[r for r in baseline if r['completion'] and not r['violation'] and r['solver_failures']==0]
    best=min(safe,key=lambda r:r['lap_time_interp_s'])
    metrics=['q_loss','pi_loss','alpha','q','q_target','masked_samples_perc','zero_dudp_perc','entropy']
    summary={}
    table=[]
    for name,rows in [('race_10k',race),('cartpole_first10k',[r for r in cart if r['timestamp']<10000]),('cartpole_20k',cart)]:
        summary[name]={}
        for key in metrics:
            values=col(rows,key)
            item=dict(first=float(values[0]),last=float(values[-1]),mean=float(values.mean()),min=float(values.min()),max=float(values.max()))
            summary[name][key]=item
            table.append(dict(experiment=name,metric=key,**item))
    with (dest/'loss_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    summary['gradient']={k:dict(mean=float(np.mean(col(grad,k))),median=float(np.median(col(grad,k))),min=float(np.min(col(grad,k))),max=float(np.max(col(grad,k)))) for k in grad[0] if k!='timestamp'}
    summary.update(default=default,best_safe_fixed_mu=best,final_validation=val[-1],
        best_validation=min([r for r in val if r['terminated'] and not r['violation']],key=lambda r:r['lap_time_interp_s']),
        training_episodes=len(ep),training_success=float(col(ep,'success').mean()),training_violation=float(col(ep,'violation').mean()),
        safe_sweep_points=len(safe),gradient_updates=len(grad))
    summary['safety_definition']='completion, env violation=False (|n|<=0.17m at step endpoints), solver_failures=0; not strict nominal 0.12m boundary'
    summary['strict_nominal_qualified_mu']=[r['mu'] for r in safe if r['max_abs_n']<=.12]
    summary['entropy_dominates_fraction']=float(np.mean(col(grad,'actor_entropy_grad_norm')>col(grad,'actor_q_grad_norm')))
    summary['gradient_conflict_fraction']=float(np.mean(col(grad,'actor_grad_cosine')<0))
    summary['entropy_to_task_gradient_ratio_median']=float(np.median(col(grad,'actor_entropy_grad_norm')/np.maximum(col(grad,'actor_q_grad_norm'),1e-20)))
    summary['beats_default']=bool(val[-1]['terminated'] and not val[-1]['violation'] and val[-1]['solver_failures']==0 and val[-1]['lap_time_interp_s']<default['lap_time_interp_s'] and val[-1]['score']>default['score'])
    summary['beats_best_fixed']=bool(val[-1]['terminated'] and not val[-1]['violation'] and val[-1]['solver_failures']==0 and val[-1]['lap_time_interp_s']<best['lap_time_interp_s'] and val[-1]['score']>best['score'])
    audit_path=OUT/'audit/finite_difference.csv'
    if audit_path.exists():
        fd=read(audit_path)
        good=[r for r in fd if r['status']==r['status_minus']==r['status_plus']==0]
        summary['finite_difference']={str(eps):dict(samples=len(part),median_relative_error=float(np.median(col(part,'relative_error'))),median_cosine=float(np.median(col(part,'cosine'))))
            for eps in [1e-3,1e-4] if (part:=[r for r in good if r['eps']==eps])}
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))

    plt.rcParams.update({'font.size':10,'axes.grid':True})
    fig,axs=plt.subplots(4,2,figsize=(12,13),constrained_layout=True)
    for ax,key in zip(axs.flat,metrics):
        for label,rows in [('Race car (10k)',race),('Cartpole (20k)',cart)]:
            ax.plot(col(rows,'timestamp'),col(rows,key),label=label)
        ax.set_title(key+(' (NONZERO fraction)' if key=='zero_dudp_perc' else ''))
        if key in ['q_loss','alpha']: ax.set_yscale('log')
        if key in ['q','q_target','pi_loss']: ax.set_yscale('symlog',linthresh=.01)
        ax.set_xlabel('Environment steps'); ax.legend()
    fig.savefig(dest/'loss_comparison.png',dpi=160); fig.savefig(dest/'loss_comparison.pdf'); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for r in baseline:
        ok=r in safe
        axs[0,0].scatter(r['mu'],r['lap_time_interp_s'],c='tab:blue' if ok else 'tab:red',marker='o' if ok else 'x')
    axs[0,0].axvline(.15,c='tab:red',ls=':',alpha=.5)
    axs[0,0].text(.15,.98,'timeout at mu=.15',transform=axs[0,0].get_xaxis_transform(),va='top',ha='center',fontsize=8)
    axs[0,0].set(xlabel='Fixed mu',ylabel='Interpolated lap time [s]',title='Blue: completed, env violation=0, solver failures=0')
    axs[0,1].plot(col(val,'timestamp'),col(val,'mu'),'o-'); axs[0,1].axhline(best['mu'],ls='--',label='best fixed (env criterion)')
    axs[0,1].set(xlabel='Training steps',ylabel='Greedy mu'); axs[0,1].legend()
    axs[1,0].plot(col(val,'timestamp'),col(val,'lap_time_interp_s'),'o-',label='greedy SAC-FOP')
    axs[1,0].axhline(default['lap_time_interp_s'],ls='--',label='default MPCC'); axs[1,0].axhline(best['lap_time_interp_s'],ls=':',label='best fixed MPCC')
    axs[1,0].set(xlabel='Training steps',ylabel='Lap time [s]'); axs[1,0].legend()
    for v in val:
        if not v['terminated']:
            axs[1,0].axvline(v['timestamp'],c='tab:red',ls=':')
            axs[1,0].text(v['timestamp'],.98,'20s timeout',transform=axs[1,0].get_xaxis_transform(),va='top',ha='center',fontsize=8)
    axs[1,0].text(.5,.86,'All learned checkpoints have solver failures',transform=axs[1,0].transAxes,ha='center',fontsize=8,color='tab:red',bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
    axs[1,1].plot(col(cv,'timestamp'),col(cv,'score'),'o-'); axs[1,1].set(xlabel='Training steps',ylabel='Cartpole validation return')
    fig.savefig(dest/'performance.png',dpi=160); plt.close(fig)
    track=np.loadtxt(ROOT/'leap_c/examples/race_car/assets/LMS_Track.txt')
    fig,ax=plt.subplots(figsize=(8,7),constrained_layout=True)
    ax.plot(track[:,1],track[:,2],'k--',lw=.8,label='track centre')
    for side in [-1,1]:
        ax.plot(track[:,1]-side*.12*np.sin(track[:,3]),track[:,2]+side*.12*np.cos(track[:,3]),'k-',lw=.7)
    for label,path in [('MPCC mu=0.100',OUT/'baseline_sweep/trajectory_mu0.10.csv'),
                       (f'MPCC mu={best["mu"]:.3f}',OUT/f'baseline_sweep/trajectory_mu{best["mu"]:.2f}.csv'),
                       ('SAC-FOP final',OUT/'smoke_10k/validation_10000.csv')]:
        trajectory=read(path); ss=col(trajectory,'next_x0')%track[-1,0]; nn=col(trajectory,'next_x1')
        psi=np.interp(ss,track[:,0],np.unwrap(track[:,3]))
        xx=np.interp(ss,track[:,0],track[:,1])-nn*np.sin(psi)
        yy=np.interp(ss,track[:,0],track[:,2])+nn*np.cos(psi)
        ax.plot(xx,yy,'.-',ms=2,lw=1,label=label)
    ax.set_aspect('equal'); ax.set(xlabel='x [m]',ylabel='y [m]',title='Closed-loop trajectories (Frenet mapped to track)'); ax.legend()
    fig.savefig(dest/'trajectories.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for k in ['dudp_zero_fraction','physical_dudp_zero_fraction']:
        axs[0,0].plot(col(race,'timestamp'),col(race,k),label=k)
    axs[0,0].set_ylim(-.02,1.02); axs[0,0].legend(); axs[0,0].set_title('Actual zero sensitivity fractions')
    for k in ['actor_q_grad_norm','actor_entropy_grad_norm']:
        axs[0,1].semilogy(col(race,'timestamp'),col(race,k),label=k)
    axs[0,1].legend()
    axs[1,0].plot(col(race,'timestamp'),col(race,'critic_dqdmu_mean')); axs[1,0].axhline(0,c='k',lw=.7); axs[1,0].set_title('Critic local dQ/dmu')
    axs[1,1].plot(col(race,'timestamp'),col(race,'entropy'),label='observed')
    axs[1,1].axhline(2*math.log(.12),ls='--',label='maximum 2 ln(0.12)')
    axs[1,1].axhline(-2,ls=':',label='requested target'); axs[1,1].legend()
    for ax in axs.flat: ax.set_xlabel('Training steps')
    fig.savefig(dest/'gradient_entropy.png',dpi=160); plt.close(fig)
    lines=['# exp09：0.2 s MPCC 与一次 10k SAC-FOP 诊断','',
        '本报告由 `scripts/race_car/exp09_mpcc_mu/analyze.py` 读取 CSV 生成。详细原因与改进见[完整总结](../SUMMARY.md)，操作记录见上级 `EXPERIMENT_LOG.md`。本表无越界指环境0.17m判据；名义边界为0.12m，二者不同。','',
        '## 实测结果','',
        f'- 13 个 μ 点中，{len(safe)} 点完成、无越界且最终求解状态全部成功。',
        f'- 默认 μ=0.100：{default["steps"]:.0f} 步，含起步段 {default["elapsed_s"]:.3f} s，插值真实圈时 {default["lap_time_interp_s"]:.6f} s，return={default["score"]:.3f}。',
        f'- 环境判据下合格的最短固定圈时：μ={best["mu"]:.3f}，{best["lap_time_interp_s"]:.6f} s，return={best["score"]:.3f}；此点超出名义0.12m边界。',
        f'- 10k 最终验证：{json.dumps(val[-1],ensure_ascii=False)}。',
        f'- 训练完成 {len(ep)} 个 episode；成功 {col(ep,"success").mean():.2%}，越界 {col(ep,"violation").mean():.2%}；记录 {len(grad)} 次有效更新。','',
        f'- 最终同时满足圈时、score改善及环境/求解判据：相对默认{summary["beats_default"]}；相对环境判据下最佳固定μ{summary["beats_best_fixed"]}。','',
        '| μ | steps | 含起步(s) | 一圈插值(s) | return | 完赛 | 越界 | 最终求解失败数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in baseline:
        lines.append(f'| {r["mu"]:.2f} | {r["steps"]:.0f} | {r["elapsed_s"]:.2f} | {r["lap_time_interp_s"]:.4f} | {r["score"]:.2f} | {r["completion"]:.0f} | {r["violation"]:.0f} | {r["solver_failures"]:.0f} |')
    lines += ['', '## zero_dudp_perc：历史解释必须更正','',
        '`zero_dudp_perc = 1 - mean(isclose(norm(du/dp), 0))`，名字写反，值越接近1表示非零梯度越多。已核对 cartpole 归档 git hash `cf0618fe137af930a5f2a94ac3d6a73463a86463`，当时同样如此。',
        'race car 通用接口还包含第三个虚拟输入 v_theta，因此新增 physical_dudp_* 仅统计真实油门变化率/转向变化率两维。',
        f'本次真实控制零梯度比例均值 {summary["gradient"]["physical_dudp_zero_fraction"]["mean"]:.2%}；全三维零比例 {summary["gradient"]["dudp_zero_fraction"]["mean"]:.2%}。',
        f'cartpole 归档全程非零比例均值 {summary["cartpole_20k"]["zero_dudp_perc"]["mean"]:.2%}，即成功求解样本中零比例约 {1-summary["cartpole_20k"]["zero_dudp_perc"]["mean"]:.2%}。不能用旧列接近1证明race car梯度不可用。',
        '非零也不等于正确或足够有用：还需要检查数值精度、真实动作维度、critic梯度方向和参数到策略网络的链式缩放。有限差分另见 `../audit/finite_difference.csv`。','',
        f'全程熵梯度大于任务梯度的更新占比 {summary["entropy_dominates_fraction"]:.2%}，二者范数比中位数 {summary["entropy_to_task_gradient_ratio_median"]:.3g}，方向冲突占比 {summary["gradient_conflict_fraction"]:.2%}。这些是网络参数梯度的直接分解，不是从loss大小猜测。','',
        '## 默认目标熵存在可推导的矛盾','',
        '本实现对物理 μ 的密度计算 log_prob，包含区间缩放的 Jacobian。μ 的支持区间宽度 W=0.12，连续分布微分熵满足 H(μ)≤ln(W)=−2.120264（均匀分布达到上界）。',
        'SAC-FOP 用 entropy_norm=param_dim/action_dim=1/2，再用 log_p=log_prob/entropy_norm，因此日志熵 H_log=2H(μ)≤−4.240527；默认 target_entropy=−action_dim=−2，比理论上限高2.240527。padding引起约4e-4量级的差别不改变结论。',
        '温度损失 L_alpha=−α E[log_p+H_target]=α(H_log−H_target)，所以 dL/dlogα=α(H_log−H_target)<0；在期望意义下梯度下降持续推高α，无法达到有限温度的熵平衡。有限 minibatch 估计可以有波动。',
        f'实测 α（日志首尾窗口）{race[0]["alpha"]:.6f}→{race[-1]["alpha"]:.6f}，熵 {race[0]["entropy"]:.4f}→{race[-1]["entropy"]:.4f}。',
        'cartpole 实际只有参考角 xref1 可学习，区间宽度4π，动作维度1，故 H_max=ln(4π)=2.5310，目标−1可达。其 α 从约0.01787降至0.00270。实验脚本关于学习Q/R权重的文字描述与该归档实现不符。',
        '可检验的修复选择：在归一化 z∈[-1,1] 空间计算熵并保持归一化目标−2；或保持物理 μ 熵并将目标同步改成 2·(−1+ln(0.06))≈−7.6268。只改目标为−1仍不可达。此次只运行一个smoke，未做熵修复后的第二次训练，因此不能量化此项的独立因果贡献。','',
        '## loss_log.csv 横向比较','',
        '下表首尾值是各CSV保存的平滑窗口均值，并非精确的单次更新；cartpole window=10000、interval=1000，race window=200、interval=100。完整统计包含首10k公平步数窗口：`loss_comparison.csv`。',
        '| 指标 | race 首→尾 | cartpole 首→尾(20k) |','|---|---:|---:|']
    for k in metrics:
        lines.append(f'| {k} | {race[0][k]:.6g} → {race[-1][k]:.6g} | {cart[0][k]:.6g} → {cart[-1][k]:.6g} |')
    lines += ['',
        'q_loss 是平方误差，pi_loss 含−Q和温度项；两任务奖励单位、大小及目标值尺度不同，不能仅因race的loss大就断言发散。q与q_target需联合看，真正优化由独立验证圈时/完赛/越界判定。cartpole也有中途退化，不是全程单调上升。',
        'race为受限μ的标量策略，cartpole为256×256×256状态相关网络；学习率、更新频率和预算不同，因此横向比较提供机制证据，不是受控消融。','',
        '## 其它已确认机制与限制','',
        '- 物理 μ=loc+0.06 tanh(z)，所以 |dμ/dz|≤0.06（边界更小）；默认μ=.1时约0.0333。cartpole scale=2π，中心最大导数6.283。狭窄参数盒降低任务梯度，而熵对均值的导数不带同样的0.06因子。',
        '- MPCC的隐式梯度只描述当前状态、当前局部最优分支的动作敏感度；整圈固定μ扫描会改变后续状态和求解分支。非单调扫描与求解失败意味着它不是一个光滑、单峰的全局圈时函数。',
        '- 日志中的actor_q_grad_norm与actor_entropy_grad_norm直接分解实际网络梯度，可检查是否冲突；critic_dqdmu_mean是critic估计，不是环境真实回报梯度。',
        '- 上游buffer只把terminated写作done，而race越界设置truncated。越界后的TD target仍bootstrap，会影响失败附近Q估计；cartpole失败则terminated，语义不同。本次保留上游规则作诊断，未暗改算法。',
        '- 奖励严格使用120*ds−186*0.2+30*completion−150*violation。全episode总回报=120(s_end−s_start)−186T+30C−150V；0.2s终点越过量使相同步数的score仍不同，所以同时报告插值圈时。',
        '- 计时从s=-2m开始；真实圈时定义为s=0到s=L的线性插值时间。该插值不是高频计时测量。积分加密评估用于检查此近似和模型误差。',
        '- 新基线同时改变了预测网格、时域、输入惩罚和求解配置。所有13点和SAC使用同一新基线；不能与旧0.02s结果作单变量归因。',
        '- 积分核查：相同10子步、全新solver精确重复默认结果；20子步仍完赛且无越界，但圈时变为7.1800s且有1次最终求解失败。加密积分改变了非线性闭环分支，说明具体圈速排序具有数值敏感性，不能解释为高精度、对积分器鲁棒的物理圈速结论。',
        f'- 中心差分核查（仅汇总三次求解均成功的样本）：{json.dumps(summary.get("finite_difference",{}),ensure_ascii=False)}。FD扰动会跨越局部求解分支，必须同时看扰动尺度和状态码。',
        '- gamma=0.99在0.2s下约覆盖20s物理时间，在旧0.02s下约2s；同一gamma不等于相同物理折扣。这一点也限制与旧实验的直接比较。',
        '- 只运行seed0一次10k smoke，足以排查管线与明显机制，不能证明跨种子收敛或确定所有原因的贡献。','',
        '## 理论与实现来源','',
        '- [SAC原论文](https://proceedings.mlr.press/v80/haarnoja18b.html)：最大熵actor-critic目标与奖励尺度。',
        '- [SAC自动温度调整论文](https://arxiv.org/abs/1812.05905)：目标熵约束与自动温度更新。',
        '- [acados Python接口](https://docs.acados.org/python_interface/index.html)：解灵敏度接口及适用条件。本地leap-c生成单独EXACT、无正则化的后向solver，不能仅凭前向采用近似或正则化Hessian就断言梯度错误。',
        '- 本地源码：`leap_c/torch/rl/sac_fop.py`、`leap_c/torch/nn/bounded_distributions.py`、`leap_c/ocp/acados/utils/create_solver.py`、`leap_c/examples/cartpole/acados_ocp.py`。区间熵上界和两任务数值代入是本报告的推导。','',
        '## 图表','',
        '![Performance](performance.png)','![Trajectories](trajectories.png)','![Loss comparison](loss_comparison.png)','![Gradient and entropy](gradient_entropy.png)']
    (dest/'ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
