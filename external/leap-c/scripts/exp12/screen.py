"""Stage 2/3 screening: one table over many runs, with plan 8's filters as explicit verdicts.

Plan stage 2 lists what screens a configuration OUT:

    F1 solver / fallback clearly more frequent than at the start
    F2 a_lat or n violation at the chosen checkpoint
    F3 mu output still essentially constant           (no state dependence was learned)
    F4 mu jitters at high frequency                   (rate large against the phase spread)
    F5 the Q failure gap does not close               (critic still blind to the -600 cliff)
    F6 the risk head is poor on the HELD-OUT boundary set

Each is turned into a number and a threshold below, so "P2 passed screening" is a row in a
file, not a judgement. ``analyze.analyse`` still produces each run's own report and panels;
this script only adds the exp11 quantities and the cross-run table.

Runs are grouped into CONFIGURATIONS (group, actor, lr_pi, mu box, init) so multi-seed runs of
the same configuration are aggregated into mean +- std -- plan stage 2's "入选配置再做至少
3 seeds" and stage 3's formal table both read from the same grouping.

Run:  python screen.py <run> [<run> ...] [--out screening]
"""
from common import *
from analyze import analyse, read_csv, col
import argparse

# F3: a global actor has mu_phase_spread == 0 by construction. 1e-3 is 2% of the 0.05 start --
# below it the "state dependence" is smaller than the step between two scanned baseline mus.
MIN_PHASE_SPREAD = 1e-3
# F4: mean |mu_t - mu_{t-1}| relative to the between-phase spread. Above 0.5 the policy changes
# mu from one step to the next by half of what separates a straight from a corner -- jitter.
MAX_JITTER_RATIO = 0.5
# F5: same bar as stage1_report.py -- at least half of the Q_violation-to-target gap closed.
GAP_CLOSED_FRACTION = 0.5
# F6: held-out AUROC.
MIN_HOLDOUT_AUROC = 0.7
# F1: the fixed-mu start lap has 0 solver failures and 0 fallbacks, so any at the chosen
# checkpoint is "more than the start"; in the training batches a failure fraction above 1% is.
MAX_BATCH_SOLVER_FAILURE = 0.01


def exact_fixed_mu_eval(mu: float, cfg: dict) -> dict | None:
    """The same-MEAN constant-mu control, measured, not interpolated (R1 section 8).

    Interpolating lap time between scan points assumed the lap time is smooth in mu, which the
    solution-map jumps (docs/06) contradict. The control is `evaluate.py --fixed-mu <mean>` on the
    same perturbation test set, looked up here under the run's switches; None if not run yet.
    """
    sw = cfg.get('switches') or {}
    root = OUTPUT / ('r1/eval_fixed' if sw else 'eval_fixed')
    for d in root.glob('mu*'):
        f = d / 'summary.json'
        if not f.is_file():
            continue
        try:
            m = float(d.name[2:].split('_')[0])
        except ValueError:
            continue
        summ = json.loads(f.read_text())
        same = all((summ.get('switches') or {}).get(k) == sw.get(k)
                   for k in ('alat_mode', 'plant_mode', 'warm_start_mode', 'solver_profile')) if sw else True
        if abs(m - mu) < 1e-9 and same:
            return summ
    return None


def config_label(cfg: dict) -> str:
    actor = (cfg.get('actor') or {}).get('kind', 'state')
    box = cfg.get('mu_box_used') or cfg['entropy']['mu_box']
    init = 'init' if cfg.get('init_from') else ('prefill' if cfg.get('prefill') else 'scratch')
    terms = cfg.get('actor_terms', 'all')
    return (f"{cfg.get('group', '?')}/{actor}/lr{cfg['trainer']['lr_pi']:g}/"
            f"box{box[1]:g}/{init}" + ('' if terms == 'all' else f'/{terms}'))


def first_last(x: np.ndarray, frac: float = 0.1):
    x = x[np.isfinite(x)]
    if not len(x):
        return float('nan'), float('nan')
    n = max(1, int(len(x) * frac))
    return float(np.mean(x[:n])), float(np.mean(x[-n:]))


def screen_run(run: Path) -> dict:
    base = analyse(run)
    cfg = json.loads((run / 'run_config.json').read_text())
    grad = read_csv(run / 'gradient_log.csv')
    val = read_csv(run / 'val_log.csv')
    episodes = read_csv(run / 'train_episode_log.csv')
    vals = sorted((annotate_acceptance(json.loads(p.read_text()))
                   for p in run.glob('validation_*.json')),
                  key=lambda v: v['timestamp'])
    if not vals:
        raise SystemExit(f'{run}: no validations')
    acceptable = [v for v in vals if v['is_acceptable_hard_max']]
    chosen = min(vals, key=hard_max_acceptance_key)
    last = vals[-1]
    released = [v for v in vals if v['timestamp'] > cfg.get('actor_start_step', 0)] or vals

    # F3/F4 on the CHOSEN checkpoint -- the one whose lap time is reported. (The first version
    # took the largest spread over all released checkpoints, i.e. judged state dependence on
    # one checkpoint and lap time on another.)
    chosen_spread = float(chosen.get('mu_phase_spread', np.nan))
    chosen_rate = float(chosen.get('mu_rate_mean', np.nan))
    jitter = (chosen_rate / max(chosen_spread, 1e-12)) if np.isfinite(chosen_spread) else float('nan')
    # kept as a separate diagnostic, never mixed with the chosen checkpoint's numbers
    spread = np.array([v.get('mu_phase_spread', np.nan) for v in released], dtype=float)

    # F5
    qv, tv = col(grad, 'Q_violation'), col(grad, 'target_violation')
    q0, q1 = first_last(qv)
    _, t1 = first_last(tv)
    gap_closed = (1 - abs(q1 - t1) / abs(q0 - t1)) if np.isfinite(q0 + q1 + t1) and q0 != t1 else float('nan')
    # F6
    auroc = col(val, 'holdout_risk_auroc')
    auroc = auroc[np.isfinite(auroc)]
    # F1
    sf = col(grad, 'solver_failure_fraction')
    fb_train = col(read_csv(run / 'train_step_log.csv'), 'fallback_used')

    verdict = {
        'F1_solver_fallback': bool(
            chosen['solver_failures'] == 0 and chosen['fallback_count'] == 0
            and (not len(sf) or float(np.nanmean(sf)) <= MAX_BATCH_SOLVER_FAILURE)),
        'F2_safety_at_chosen': bool(chosen['is_acceptable_hard_max']),
        'F3_mu_state_dependent': bool(chosen_spread >= MIN_PHASE_SPREAD) if np.isfinite(chosen_spread) else False,
        'F4_no_jitter': bool(jitter <= MAX_JITTER_RATIO) if np.isfinite(jitter) else False,
        'F5_q_failure_gap': (bool(gap_closed >= GAP_CLOSED_FRACTION) if np.isfinite(gap_closed) else None),
        'F6_risk_holdout': (bool(auroc[-1] > MIN_HOLDOUT_AUROC) if len(auroc) else None),
    }
    # None = not applicable to this group (p1 has no risk head, and may never sample a failure);
    # it neither passes nor fails the row, but it is printed as n/a so the gap is visible.
    passed = all(v for v in verdict.values() if v is not None)
    start_lap = base['reference']['start_lap_s']
    oracle_lap = base['reference']['oracle_a_lat_compliant_lap_s']
    lap = chosen['lap_time_interp_s'] if chosen['is_acceptable_hard_max'] else None
    control = exact_fixed_mu_eval(chosen['mu'], cfg) if lap else None
    # the control's lap on the SAME nominal start the validation lap uses
    equiv = control.get('lap_time_nominal') if control else None
    last_lap = last['lap_time_interp_s'] if last['is_acceptable_hard_max'] else None
    return dict(
        run=run.name, config=config_label(cfg), seed=cfg['trainer'].get('seed'),
        steps=cfg['steps'], group=cfg.get('group'), lr_pi=cfg['trainer']['lr_pi'],
        mu_box=cfg.get('mu_box_used'),
        online_env_steps=cfg['steps'],
        offline_env_steps=((cfg.get('prefill') or {}).get('offline_env_steps') or 0),
        pretrain_online_env_steps=((cfg.get('init_from') or {}).get('pretrain_online_env_steps') or 0),
        pretrain_critic_updates=((cfg.get('init_from') or {}).get('pretrain_critic_updates') or 0),
        critic_updates=base['gradients']['critic_updates'],
        actor_updates=base['gradients']['actor_updates'],
        validations=len(vals), acceptable_validations=len(acceptable),
        chosen_step=chosen['timestamp'],
        chosen_acceptable=chosen['is_acceptable_hard_max'],
        chosen_acceptable_nominal=chosen['acceptable_nominal'],
        chosen_lap_s=lap, chosen_mu_mean=chosen['mu'], chosen_mu_std=chosen['mu_std'],
        chosen_a_lat_violations=chosen['a_lat_violations'], chosen_max_abs_a_lat=chosen['max_abs_a_lat'],
        chosen_nominal_violations=chosen['nominal_boundary_steps'],
        chosen_nominal_boundary_fraction=chosen['nominal_boundary_fraction'],
        chosen_max_abs_n=chosen['max_abs_n'],
        chosen_hard_boundary_excess=chosen['hard_boundary_excess'],
        chosen_phase_mu={p: chosen.get(f'mu_{p}') for p in PHASE_NAMES},
        chosen_mu_kappa_far_corr=chosen.get('mu_kappa_far_corr'),
        lap_vs_start_pct=(100 * (lap / start_lap - 1)) if lap else None,
        lap_vs_oracle_pct=(100 * (lap / oracle_lap - 1)) if lap else None,
        last_step=last['timestamp'], last_acceptable=last['is_acceptable_hard_max'],
        last_lap_s=last['lap_time_interp_s'],
        # not plan filters -- reported next to them because the filters judge only the chosen
        # checkpoint and so cannot see a run that peaks and then decays
        last_vs_chosen_pct=(100 * (last_lap / lap - 1)) if lap and last_lap else None,
        fixed_mu_equivalent_lap_s=equiv,
        fixed_mu_control=(None if control else
                          f"missing: python evaluate.py --fixed-mu {chosen['mu']:.10g} "
                          + ' '.join(f"--{k.replace('_', '-')} {v}" for k, v in (cfg.get('switches') or {}).items()
                                     if k in ('alat_mode', 'plant_mode', 'warm_start_mode', 'solver_profile'))
                          + (" --out r1/eval_fixed/mu" + f"{chosen['mu']:.10g}" if cfg.get('switches') else '')),
        mu_s_gain_s=(equiv - lap) if equiv and lap else None,
        chosen_phase_spread=chosen_spread, chosen_rate_mean=chosen_rate,
        max_phase_spread_any_checkpoint=float(np.nanmax(spread)) if np.isfinite(spread).any() else float('nan'),
        jitter_ratio=jitter,
        mu_rate_max_any_checkpoint=float(np.nanmax([v.get('mu_rate_max', np.nan) for v in released])),
        q_violation_first_last=[q0, q1], target_violation_last=t1, gap_closed=gap_closed,
        holdout_auroc_last=float(auroc[-1]) if len(auroc) else None,
        batch_solver_failure_mean=float(np.nanmean(sf)) if len(sf) else None,
        train_fallback_steps=int(np.nansum(fb_train)) if len(fb_train) else 0,
        train_episodes=len(episodes),
        train_violation_rate=float(np.nanmean(col(episodes, 'violation'))) if episodes else None,
        train_a_lat_violation_episodes=(int((col(episodes, 'a_lat_violations') > 0).sum())
                                        if episodes else None),
        both_active_fraction_mean=float(np.nanmean(col(grad, 'both_active_fraction'))) if grad else None,
        verdict=verdict, passed=passed)


def aggregate(rows: list[dict]) -> list[dict]:
    out = []
    for label in sorted({r['config'] for r in rows}):
        sel = [r for r in rows if r['config'] == label]
        laps = [r['chosen_lap_s'] for r in sel if r['chosen_lap_s']]
        out.append(dict(
            config=label, seeds=len(sel), passed=sum(r['passed'] for r in sel),
            acceptable=sum(bool(r['chosen_acceptable']) for r in sel),
            lap_mean=float(np.mean(laps)) if laps else None,
            lap_std=float(np.std(laps, ddof=1)) if len(laps) > 1 else None,
            spread_mean=float(np.nanmean([r['chosen_phase_spread'] for r in sel])),
            runs=[r['run'] for r in sel]))
    return out


def fmt(x, spec='.4f'):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    return format(x, spec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--out', default='screening')
    args = p.parse_args()
    rows = [screen_run(Path(n) if Path(n).is_dir() else OUTPUT / n) for n in args.runs]
    agg = aggregate(rows)
    out = OUTPUT / args.out
    out.mkdir(exist_ok=True)
    save_json(out / 'screening.json', dict(runs=rows, configs=agg, thresholds=dict(
        MIN_PHASE_SPREAD=MIN_PHASE_SPREAD, MAX_JITTER_RATIO=MAX_JITTER_RATIO,
        GAP_CLOSED_FRACTION=GAP_CLOSED_FRACTION, MIN_HOLDOUT_AUROC=MIN_HOLDOUT_AUROC,
        MAX_BATCH_SOLVER_FAILURE=MAX_BATCH_SOLVER_FAILURE)))
    mark = lambda v: 'n/a' if v is None else ('✓' if v else '**✗**')
    lines = ['# 筛选表（plan 8 stage 2/3）', '',
             '选用 checkpoint = 0.17 m all-substep hard-max 字典序最优验证；0.12 m 与 a_lat 只报告。',
             f'起点 μ=0.05 一圈 9.3169 s；a_lat 合规 oracle μ=0.080 一圈 7.3810 s。', '',
             '"同均值定 μ" = `evaluate.py --fixed-mu <选用 checkpoint 的平均 μ>` 在同一起点上**实测**的圈时（不再插值，docs/06 的解跳变使插值不可信）；'
             'μ(s) 收益 = 它减去策略圈时（正 = 状态相关有用）；n/a = 对照尚未运行（命令见 screening.json 的 fixed_mu_control）。'
             'μ 相位差与抖动比取自**选用** checkpoint。'
             '"末/选" = 最后一次验证相对选用 checkpoint 的圈时变化（不可接受记 n/a）。', '',
             '| run | 配置 | 在线步 | 离线步 | 预训练更新 | actor 更新 | 选用步 | 圈时 s | vs 起点 | vs oracle '
             '| 同均值定 μ | μ(s) 收益 s | 末/选 | μ 相位差 | 抖动比 | F1 | F2 | F3 | F4 | F5 | F6 | 通过 |',
             '|' + '---|' * 22]
    for r in rows:
        v = r['verdict']
        lines.append(
            f"| {r['run']} | {r['config']} | {r['online_env_steps']} | {r['offline_env_steps']} "
            f"| {r['pretrain_critic_updates']} | {int(r['actor_updates'])} | {r['chosen_step']} "
            f"| {fmt(r['chosen_lap_s'])} | {fmt(r['lap_vs_start_pct'], '+.1f')}% "
            f"| {fmt(r['lap_vs_oracle_pct'], '+.1f')}% | {fmt(r['fixed_mu_equivalent_lap_s'])} "
            f"| {fmt(r['mu_s_gain_s'], '+.3f')} | {fmt(r['last_vs_chosen_pct'], '+.1f')}% "
            f"| {fmt(r['chosen_phase_spread'])} "
            f"| {fmt(r['jitter_ratio'], '.2f')} | {mark(v['F1_solver_fallback'])} "
            f"| {mark(v['F2_safety_at_chosen'])} | {mark(v['F3_mu_state_dependent'])} "
            f"| {mark(v['F4_no_jitter'])} | {mark(v['F5_q_failure_gap'])} "
            f"| {mark(v['F6_risk_holdout'])} | {'**通过**' if r['passed'] else '淘汰'} |")
    lines += ['', '## 按配置汇总', '',
              '| 配置 | seeds | 通过 | 可接受 | 圈时均值 s | 标准差 | μ 相位差均值 |', '|---|---|---|---|---|---|---|']
    for a in agg:
        lines.append(f"| {a['config']} | {a['seeds']} | {a['passed']} | {a['acceptable']} "
                     f"| {fmt(a['lap_mean'])} | {fmt(a['lap_std'])} | {fmt(a['spread_mean'])} |")
    lines += ['', '## 过滤条件', '',
              f'- F1 选用 checkpoint 无 solver 失败/fallback，训练 batch 失败率均值 ≤ {MAX_BATCH_SOLVER_FAILURE:.0%}',
              '- F2 选用 checkpoint 完赛、max|n|≤0.17 m、无超时/solver failure/fallback；0.12 m 与 a_lat 不 gate',
              f'- F3 选用 checkpoint 的 μ 相位差 ≥ {MIN_PHASE_SPREAD}（全局 actor 按构造为 0）',
              f'- F4 同一次验证的 mean|Δμ| / 相位差 ≤ {MAX_JITTER_RATIO}',
              f'- F5 Q_violation 到其 Bellman target 的差距至少缩小 {GAP_CLOSED_FRACTION:.0%}（n/a = 从未采到越界样本）',
              f'- F6 held-out 风险 AUROC > {MIN_HOLDOUT_AUROC}（n/a = 无风险头）', '']
    (out / 'SCREEN.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
