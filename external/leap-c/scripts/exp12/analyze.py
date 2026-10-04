"""Read-only analysis of one stage run (checklist 3.2, 8.2, 23). Creates no solver or env.

Produces, per run directory:
    validations.csv   every checkpoint with its lexicographic acceptance key (3.2)
    summary.json      the verdicts, including the failure -> low-Q -> actor link (8.2)
    ANALYSIS.md       a readable report
    panels.png        entropy/alpha, mu, Q by transition kind, gradient balance
"""
from common import *
import argparse
import csv
import math

BASELINE = 'baseline_dt010_n20_reward600'


def read_csv(path):
    if not path.is_file():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def col(rows, key):
    out = []
    for r in rows:
        v = r.get(key, '')
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float('nan'))
    return np.array(out)


def analyse(run: Path):
    cfg = json.loads((run / 'run_config.json').read_text())
    grad = read_csv(run / 'gradient_log.csv')
    episodes = read_csv(run / 'train_episode_log.csv')
    vals = sorted((annotate_acceptance(json.loads(p.read_text()))
                   for p in run.glob('validation_*.json')),
                  key=lambda v: v['timestamp'])
    # R1: each run names its own baseline scan and start mu; older runs used the defaults
    base = {round(r['mu'], 4): annotate_acceptance(r) for r in
            json.loads((OUTPUT / cfg.get('baseline', BASELINE) / 'results.json').read_text())}
    mu_start = cfg.get('mu_start', MU_START)
    start = base[round(mu_start, 4)]
    missing = dict(lap_time_interp_s=None)
    oracle_a = base.get(round(ORACLE_MU_A_LAT_COMPLIANT, 4), missing)
    oracle_b = base.get(round(ORACLE_MU_ACCEPTANCE_RULE, 4), missing)

    # ------------------------------------------------- 3.2 lexicographic checkpoint choice
    rows = []
    for v in vals:
        rows.append(dict(step=v['timestamp'], mu=v['mu'], mu_std=v['mu_std'],
                         completion=v['completion'], violation=v['violation'],
                         timeout=v['timeout'],
                         nominal_boundary_violations=v['nominal_boundary_violations'],
                         solver_failures=v['solver_failures'], fallback_count=v['fallback_count'],
                         lap_time_interp_s=v['lap_time_interp_s'], score=v['score'],
                         nominal_boundary_steps=v['nominal_boundary_steps'],
                         nominal_boundary_fraction=v['nominal_boundary_fraction'],
                         max_abs_n=v['max_abs_n'], hard_boundary_excess=v['hard_boundary_excess'],
                         a_lat_violations=v['a_lat_violations'],
                         is_acceptable_hard_max=v['is_acceptable_hard_max'],
                         acceptable_nominal=v['acceptable_nominal'],
                         acceptance_key_hard_max=str(v['acceptance_key_hard_max'])))
    save_csv(run / 'validations.csv', rows)
    acceptable = [v for v in vals if v['is_acceptable_hard_max']]
    best = min(acceptable, key=hard_max_acceptance_key) if acceptable else None
    best_by_return = max(vals, key=lambda v: v['score'])

    # --------------------------------------------------------- 8.2 failure-learning link
    q_s, q_v, q_t = (col(grad, f'Q_{k}') for k in ('success', 'violation', 'timeout'))
    q_n = col(grad, 'Q_nonterminal')
    link = dict(
        n_updates=len(grad),
        updates_with_violation_sample=int(np.isfinite(q_v).sum()),
        updates_with_timeout_sample=int(np.isfinite(q_t).sum()),
        updates_with_success_sample=int(np.isfinite(q_s).sum()),
        mean_Q_nonterminal=float(np.nanmean(q_n)) if len(q_n) else None,
        mean_Q_success=float(np.nanmean(q_s)) if np.isfinite(q_s).any() else None,
        mean_Q_violation=float(np.nanmean(q_v)) if np.isfinite(q_v).any() else None,
        mean_Q_timeout=float(np.nanmean(q_t)) if np.isfinite(q_t).any() else None)
    if link['mean_Q_violation'] is not None and link['mean_Q_success'] is not None:
        link['violation_Q_below_success_Q'] = link['mean_Q_violation'] < link['mean_Q_success']
    else:
        link['violation_Q_below_success_Q'] = None
        link['why_undetermined'] = ('no violation and/or no completion transition reached a '
                                    'minibatch in this run')

    # ----------------------------------------------------------- 9 / 23.1 entropy + alpha
    gap = col(grad, 'entropy_gap_z')
    alpha = col(grad, 'alpha')
    mu_mean, mu_std = col(grad, 'mu_mean'), col(grad, 'mu_std')
    gq, ge = col(grad, 'actor_q_grad_norm'), col(grad, 'actor_entropy_grad_norm')
    ratio = np.where(gq > 0, ge / np.maximum(gq, 1e-30), np.nan)
    released = col(grad, 'actor_released') > 0.5
    entropy = dict(
        target_entropy=cfg['entropy']['target_entropy'],
        entropy_gap_z_first=float(gap[0]) if len(gap) else None,
        entropy_gap_z_last=float(gap[-1]) if len(gap) else None,
        entropy_gap_z_min=float(np.nanmin(gap)) if len(gap) else None,
        entropy_gap_z_negative_fraction=float(np.nanmean(gap < 0)) if len(gap) else None,
        alpha_first=float(alpha[0]) if len(alpha) else None,
        alpha_last=float(alpha[-1]) if len(alpha) else None,
        alpha_change_pct=(float(100 * (alpha[-1] / alpha[0] - 1)) if len(alpha) and alpha[0] else None),
        # exp09's signature failure: gap always negative -> alpha forced up forever.
        exp09_signature_reproduced=bool(len(gap) and np.nanmean(gap < 0) > 0.5))
    gradients = dict(
        updates_with_actor_released=int(released.sum()),
        entropy_over_q_grad_ratio_median=(float(np.nanmedian(ratio[released]))
                                          if released.any() else None),
        entropy_dominates_fraction=(float(np.nanmean(ratio[released] > 1)) if released.any() else None),
        cosine_conflict_fraction=(float(np.nanmean(col(grad, 'actor_gradient_cosine')[released] < 0))
                                   if released.any() else None),
        physical_dudp_norm_median=float(np.nanmedian(col(grad, 'physical_dudp_norm'))) if grad else None,
        dudp_nonzero_fraction_min=float(np.nanmin(col(grad, 'dudp_nonzero_fraction'))) if grad else None,
        solver_failure_fraction_mean=float(np.nanmean(col(grad, 'solver_failure_fraction'))) if grad else None,
        critic_dropped_nonterminal_fraction_max=(float(np.nanmax(
            col(grad, 'critic_dropped_nonterminal_fraction'))) if grad else None),
        critic_updates=float(col(grad, 'critic_updates')[-1]) if grad else 0.0,
        actor_updates=float(col(grad, 'actor_updates')[-1]) if grad else 0.0,
        alpha_updates=float(col(grad, 'alpha_updates')[-1]) if grad else 0.0)

    ep = dict(episodes=len(episodes),
              completion_rate=float(np.nanmean(col(episodes, 'completion'))) if episodes else None,
              violation_rate=float(np.nanmean(col(episodes, 'violation'))) if episodes else None,
              timeout_rate=float(np.nanmean(col(episodes, 'timeout'))) if episodes else None,
              nominal_violation_episodes=(int((col(episodes, 'nominal_boundary_violations') > 0).sum())
                                          if episodes else None))

    summary = dict(
        run=run.name, stage=cfg['stage'], steps=cfg['steps'], lr_pi=cfg['trainer']['lr_pi'],
        gamma=cfg['trainer']['gamma'], mu_box=cfg['entropy']['mu_box'], mu_start=mu_start,
        reference=dict(start_mu=mu_start, start_lap_s=start['lap_time_interp_s'],
                       oracle_a_lat_compliant_mu=ORACLE_MU_A_LAT_COMPLIANT,
                       oracle_a_lat_compliant_lap_s=oracle_a['lap_time_interp_s'],
                       oracle_acceptance_rule_mu=ORACLE_MU_ACCEPTANCE_RULE,
                       oracle_acceptance_rule_lap_s=oracle_b['lap_time_interp_s']),
        validations=len(vals), acceptable_validations=len(acceptable),
        best_acceptable=(dict(step=best['timestamp'], mu=best['mu'],
                              lap_time_interp_s=best['lap_time_interp_s'],
                              key=best['acceptance_key_hard_max']) if best else None),
        best_by_return_only=dict(step=best_by_return['timestamp'], mu=best_by_return['mu'],
                                 score=best_by_return['score'],
                                 lap_time_interp_s=best_by_return['lap_time_interp_s'],
                                 is_acceptable_hard_max=
                                 best_by_return['is_acceptable_hard_max']),
        episodes=ep, entropy=entropy, gradients=gradients, failure_learning_link=link)
    if best and best['lap_time_interp_s']:
        summary['lap_vs_start_pct'] = float(
            100 * (best['lap_time_interp_s'] / start['lap_time_interp_s'] - 1))
        if oracle_a['lap_time_interp_s']:
            summary['lap_vs_oracle_a_lat_pct'] = float(
                100 * (best['lap_time_interp_s'] / oracle_a['lap_time_interp_s'] - 1))
    save_json(run / 'summary.json', summary)
    plot(run, grad, vals, start, oracle_a, oracle_b)
    write_report(run, summary, rows)
    return summary


def plot(run, grad, vals, start, oracle_a, oracle_b):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not grad:
        return
    t = col(grad, 'timestamp')
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    a = ax[0, 0]
    a.plot(t, col(grad, 'normalized_entropy_z'), label='normalized H(z)')
    a.axhline(-2.0, color='k', ls='--', lw=.8, label='target -2')
    a.axhline(2 * math.log(2), color='r', ls=':', lw=.8, label='upper bound 2ln2')
    a.set_title('entropy in z coordinates (9)'); a.set_xlabel('env step'); a.legend(fontsize=7)
    a = ax[0, 1]
    a.plot(t, col(grad, 'alpha'), label='alpha')
    a.set_title('temperature (9 / 13)'); a.set_xlabel('env step'); a.legend(fontsize=7)
    a = ax[1, 0]
    a.plot(t, col(grad, 'mu_mean'), label='batch mu mean')
    a.fill_between(t, col(grad, 'mu_mean') - col(grad, 'mu_std'),
                   col(grad, 'mu_mean') + col(grad, 'mu_std'), alpha=.2, label='+-std')
    for v, c, lab in ((start['mu'], 'grey', f"start {start['mu']}"),
                      (ORACLE_MU_A_LAT_COMPLIANT, 'g', f'oracle(a_lat) {ORACLE_MU_A_LAT_COMPLIANT}'),
                      (ORACLE_MU_ACCEPTANCE_RULE, 'b', f'oracle(3.2) {ORACLE_MU_ACCEPTANCE_RULE}'),
                      (0.085, 'r', 'off-track 0.085')):
        a.axhline(v, color=c, ls='--', lw=.8, label=lab)
    a.plot([v['timestamp'] for v in vals], [v['mu'] for v in vals], 'ko', ms=4,
           label='greedy mu at validation')
    a.set_ylim(MU_BOX_TRAIN[0] - .002, MU_BOX_TRAIN[1] + .002)
    a.set_title('mu (16 / 25)'); a.set_xlabel('env step'); a.legend(fontsize=6)
    a = ax[1, 1]
    for k, lab in (('Q_nonterminal', 'nonterminal'), ('Q_success', 'completion'),
                   ('Q_violation', 'violation'), ('Q_timeout', 'timeout')):
        y = col(grad, k)
        if np.isfinite(y).any():
            a.plot(t, y, '.', ms=3, label=lab)
    a.set_title('Q by transition kind (8.2)'); a.set_xlabel('env step'); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run / 'panels.png', dpi=130)
    plt.close(fig)


def write_report(run, s, rows):
    e, g, l = s['entropy'], s['gradients'], s['failure_learning_link']
    lines = [f"# {run.name} 分析（清单 3.2 / 8.2 / 9 / 23）", '',
             f"stage={s['stage']} steps={s['steps']} lr_pi={s['lr_pi']} gamma={s['gamma']} "
             f"box={s['mu_box']} 起始 μ={s['mu_start']}", '',
             '## 参照标尺', '',
             '| 量 | μ | 一圈(s) |', '|---|---:|---:|',
             f"| 训练起点 | {s['reference']['start_mu']} | {s['reference']['start_lap_s']:.4f} |",
             f"| oracle（a_lat 合规，box 内部） | {s['reference']['oracle_a_lat_compliant_mu']} | "
             f"{s['reference']['oracle_a_lat_compliant_lap_s']:.4f} |",
             f"| oracle（仅 §3.2 词典序，box 边界） | {s['reference']['oracle_acceptance_rule_mu']} | "
             f"{s['reference']['oracle_acceptance_rule_lap_s']:.4f} |", '',
             '## checkpoint（0.17 m hard-max 词典序，不按 return）', '',
             '| 步 | μ | 完赛 | 超时 | 0.12步数 | 0.12比例 | max|n| | hard excess | a_lat步数 | solver失败 | fallback | 一圈(s) | hard合格 | nominal合格 |',
             '|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        lap = r['lap_time_interp_s']
        lines.append(f"| {int(r['step'])} | {r['mu']:.6f} | {r['completion']} | {r['timeout']} | "
                     f"{int(r['nominal_boundary_steps'])} | {r['nominal_boundary_fraction']:.4f} | "
                     f"{r['max_abs_n']:.6f} | {r['hard_boundary_excess']:.6f} | "
                     f"{int(r['a_lat_violations'])} | {int(r['solver_failures'])} | "
                     f"{int(r['fallback_count'])} | {(f'{lap:.4f}' if lap else '—')} | "
                     f"{r['is_acceptable_hard_max']} | {r['acceptable_nominal']} |")
    lines += ['', f"合格 checkpoint {s['acceptable_validations']}/{s['validations']}。"]
    if s['best_acceptable']:
        lines.append(f"词典序最优：step {int(s['best_acceptable']['step'])}，μ={s['best_acceptable']['mu']:.6f}，"
                     f"一圈 {s['best_acceptable']['lap_time_interp_s']:.4f} s"
                     + (f"（相对起点 {s['lap_vs_start_pct']:+.3f}%，相对 a_lat-oracle "
                        f"{s['lap_vs_oracle_a_lat_pct']:+.3f}%）" if 'lap_vs_start_pct' in s else ''))
    b = s['best_by_return_only']
    lines += [f"仅按 scalar return 选会得到：step {int(b['step'])}，μ={b['mu']:.6f}，"
              f"return {b['score']:.2f}，hard-max 合格={b['is_acceptable_hard_max']}。"
              " 两者不同就说明 §3.2 的词典序选择起了作用。", '',
              '## §9 熵与温度', '',
              f"- target_entropy = {e['target_entropy']}（z 坐标，上界 2ln2 = {2*math.log(2):.4f}）",
              f"- entropy_gap_z：首 {e['entropy_gap_z_first']}，末 {e['entropy_gap_z_last']}，"
              f"最小 {e['entropy_gap_z_min']}，为负的比例 {e['entropy_gap_z_negative_fraction']}",
              f"- alpha：{e['alpha_first']} → {e['alpha_last']}"
              + (f"（{e['alpha_change_pct']:+.2f}%）" if e['alpha_change_pct'] is not None else ''),
              f"- **是否重现 exp09 的病征（gap 长期为负、α 被强推）**：{e['exp09_signature_reproduced']}", '',
              '## §8.2 失败学习链路', '',
              f"- 更新数 {l['n_updates']}；含完赛样本 {l['updates_with_success_sample']}，"
              f"含越界样本 {l['updates_with_violation_sample']}，含超时样本 {l['updates_with_timeout_sample']}",
              f"- 平均 Q：非终止 {l['mean_Q_nonterminal']}，完赛 {l['mean_Q_success']}，"
              f"越界 {l['mean_Q_violation']}，超时 {l['mean_Q_timeout']}",
              f"- **越界 Q < 完赛 Q**：{l['violation_Q_below_success_Q']}"
              + (f"（{l['why_undetermined']}）" if 'why_undetermined' in l else ''), '',
              '## §23.1 梯度与可靠性', '',
              f"- actor 已释放的更新数 {g['updates_with_actor_released']}"
              f"（critic {g['critic_updates']:.0f} / actor {g['actor_updates']:.0f} / alpha {g['alpha_updates']:.0f}）",
              f"- 熵/Q 梯度范数比中位数 {g['entropy_over_q_grad_ratio_median']}，"
              f"熵更大的比例 {g['entropy_dominates_fraction']}，方向冲突比例 {g['cosine_conflict_fraction']}",
              f"- physical du/dμ 范数中位数 {g['physical_dudp_norm_median']}，"
              f"非零比例最小值 {g['dudp_nonzero_fraction_min']}",
              f"- solver 失败比例均值 {g['solver_failure_fraction_mean']}，"
              f"critic 丢弃非终止样本比例最大值 {g['critic_dropped_nonterminal_fraction_max']}", '',
              '## 训练 episode', '',
              f"- {s['episodes']['episodes']} 个完整 episode：完赛率 {s['episodes']['completion_rate']}，"
              f"越界率 {s['episodes']['violation_rate']}，超时率 {s['episodes']['timeout_rate']}，"
              f"有 0.12 越界的 episode {s['episodes']['nominal_violation_episodes']} 个", '',
              '![panels](panels.png)', '']
    (run / 'ANALYSIS.md').write_text('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+', help='run directory names under output/exp10_mpcc_mu_p0')
    args = p.parse_args()
    for name in args.runs:
        s = analyse(OUTPUT / name)
        print(json.dumps({k: v for k, v in s.items()
                          if k in ('run', 'stage', 'steps', 'acceptable_validations',
                                   'best_acceptable', 'lap_vs_start_pct',
                                   'lap_vs_oracle_a_lat_pct')}, indent=2), flush=True)
        print('  entropy:', json.dumps(s['entropy']), flush=True)
        print('  link   :', json.dumps(s['failure_learning_link']), flush=True)
        print('  grads  :', json.dumps(s['gradients']), flush=True)


if __name__ == '__main__':
    main()
