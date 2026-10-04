"""Summarize exp12 step-B fixed-mu scan without importing solver-side modules."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from acceptance import annotate_acceptance, hard_max_acceptance_key


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'output/exp12'
EXP11 = ROOT / 'output/exp11_mpcc_mu_state/r1'


def load_results(path: Path) -> list[dict]:
    return [annotate_acceptance(dict(row)) for row in json.loads(path.read_text())]


def compact(row: dict) -> dict:
    keys = (
        'mu', 'steps', 'lap_time_interp_s', 'score', 'completion', 'timeout',
        'solver_failures', 'fallback_count', 'max_kkt_stat', 'max_abs_n',
        'nominal_boundary_steps', 'nominal_boundary_fraction', 'hard_boundary_excess',
        'a_lat_violations', 'max_abs_a_lat', 'is_acceptable_hard_max',
        'acceptable_nominal',
    )
    return {key: row[key] for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan', default='r1/baseline_fixed_mu_fine')
    parser.add_argument('--repeat', default='r1/baseline_fixed_mu_repeat_seed1')
    parser.add_argument('--out', default='step_b/fixed_mu_baseline_summary.json')
    args = parser.parse_args()

    scan_dir = OUTPUT / args.scan
    repeat_dir = OUTPUT / args.repeat
    config = json.loads((scan_dir / 'config.json').read_text())
    rows = sorted(load_results(scan_dir / 'results.json'), key=lambda row: row['mu'])
    repeat_rows = load_results(repeat_dir / 'results.json')
    assert len(repeat_rows) == 1
    expected_switches = {
        'alat_mode': 'report', 'plant_mode': 'nominal',
        'warm_start_mode': 'shifted', 'solver_profile': 'smooth',
    }
    assert {key: config['switches'][key] for key in expected_switches} == expected_switches
    assert config['dt'] == 0.1 and config['n'] == 20 and config['horizon'] == 2.0
    assert config['plant_substeps'] == 5 and config['saturation'] == 'per_substep'

    eligible = [row for row in rows if row['is_acceptable_hard_max']]
    assert eligible
    best = min(eligible, key=lambda row: row['lap_time_interp_s'])
    ranked = sorted(eligible, key=lambda row: row['lap_time_interp_s'])
    repeat = repeat_rows[0]
    repeat_fields = ('lap_time_interp_s', 'max_abs_n', 'nominal_boundary_fraction',
                     'max_abs_a_lat', 'solver_failures', 'fallback_count')
    repeat_delta = {key: repeat[key] - best[key] for key in repeat_fields}
    assert repeat['mu'] == best['mu']
    assert all(value == 0 for value in repeat_delta.values())

    oracle_rows = load_results(EXP11 / 'phase_mu_oracle_base010/results.json')
    oracle = next(row for row in oracle_rows if row['label'] == 'apex_0.130')
    assert oracle['is_acceptable_hard_max']

    adjacent = []
    for left, right in zip(rows, rows[1:]):
        lap_jump = abs(right['lap_time_interp_s'] - left['lap_time_interp_s'])
        adjacent.append({
            'mu_low': left['mu'], 'mu_high': right['mu'], 'lap_time_jump_s': lap_jump,
            'large_lap_jump': lap_jump >= 0.05,
            'hard_acceptance_changed':
                left['is_acceptable_hard_max'] != right['is_acceptable_hard_max'],
            'solver_or_fallback': bool(left['solver_failures'] or left['fallback_count']
                                       or right['solver_failures'] or right['fallback_count']),
        })

    result = {
        'status': 'step_b_complete',
        'selection_rule': 'minimum real-rollout lap time among hard-max acceptable points',
        'config': config,
        'scan': {
            'path': str(scan_dir), 'points': len(rows),
            'mu_min': min(row['mu'] for row in rows),
            'mu_max': max(row['mu'] for row in rows),
            'hard_acceptable_points': len(eligible),
            'solver_failure_points': [row['mu'] for row in rows if row['solver_failures']],
            'fallback_points': [row['mu'] for row in rows if row['fallback_count']],
            'hard_boundary_points': [row['mu'] for row in rows if row['hard_boundary_excess'] > 0],
        },
        'best_fixed_mu': compact(best),
        'top_five_hard_acceptable': [compact(row) for row in ranked[:5]],
        'independent_repeat': {
            'path': str(repeat_dir), 'result': compact(repeat), 'delta_from_scan_best': repeat_delta,
        },
        'state_dependent_oracle_reference': {
            'label': oracle['label'], 'lap_time_interp_s': oracle['lap_time_interp_s'],
            'max_abs_n': oracle['max_abs_n'],
            'nominal_boundary_fraction': oracle['nominal_boundary_fraction'],
            'lap_advantage_over_fixed_s': best['lap_time_interp_s'] - oracle['lap_time_interp_s'],
        },
        'adjacent_diagnostics': adjacent,
        'all_points': [compact(row) for row in rows],
    }

    out = OUTPUT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')

    doc = OUTPUT / 'docs/03_step_b_fixed_mu_baseline.md'
    failure_mus = ', '.join(f"{mu:.4f}" for mu in result['scan']['solver_failure_points']) or 'none'
    hard_mus = ', '.join(f"{mu:.4f}" for mu in result['scan']['hard_boundary_points']) or 'none'
    lines = [
        '# 步骤 B：公平固定 μ MPCC baseline', '',
        '## 结论', '',
        f"在 {len(rows)} 个真实 rollout 点中，hard-max 合格且圈时最短的是 "
        f"**μ={best['mu']:.4f}，{best['lap_time_interp_s']:.9f} s**。",
        '独立 seed/新 controller 重跑的圈时、边界、a_lat、solver/fallback 指标逐位一致。', '',
        '## 最终基线', '',
        '| μ | lap (s) | max|n| (m) | nominal steps/fraction | a_lat steps/max | solver/fallback |',
        '|---:|---:|---:|---:|---:|---:|',
        f"| {best['mu']:.4f} | {best['lap_time_interp_s']:.9f} | {best['max_abs_n']:.9f} | "
        f"{best['nominal_boundary_steps']} / {best['nominal_boundary_fraction']:.6f} | "
        f"{best['a_lat_violations']} / {best['max_abs_a_lat']:.6f} | "
        f"{best['solver_failures']} / {best['fallback_count']} |", '',
        '配置：`report / nominal / shifted / smooth`，`dt=.1`，`N=20`，horizon=2 s，'
        '`plant_substeps=5`，per-substep saturation。', '',
        '## 扫描与非光滑性', '',
        '- 初扫 `.115-.120`，步长 `.0005`；随后在 `.1161-.1179` 以 `.0001` 局部精扫。',
        f"- solver failure/fallback 点：{failure_mus}。这些点不参与基线竞争。",
        f"- hard boundary 超限点：{hard_mus}。",
        '- `.1162→.1163` 圈时从约 7.146 s 跳到约 6.714 s；`.1177→.1178` 又从约 '
        '6.801 s 跳回约 7.147 s。解映射不能用平滑插值替代 rollout。', '',
        '## 与状态相关 oracle 的当前距离', '',
        f"exp11 apex `.130` oracle 为 {oracle['lap_time_interp_s']:.9f} s，仍比新 fixed baseline "
        f"快 **{best['lap_time_interp_s'] - oracle['lap_time_interp_s']:.9f} s**。",
        '这只是连续策略稳健性实验之前的目标 margin，不是最终学习成功结论。', '',
        f"机器可读汇总：`{out.relative_to(OUTPUT)}`。",
    ]
    doc.write_text('\n'.join(lines) + '\n')
    print(json.dumps({
        'best_mu': best['mu'], 'best_lap_s': best['lap_time_interp_s'],
        'repeat_exact': all(value == 0 for value in repeat_delta.values()),
        'oracle_advantage_s': best['lap_time_interp_s'] - oracle['lap_time_interp_s'],
        'points': len(rows),
    }, indent=2))


if __name__ == '__main__':
    main()
