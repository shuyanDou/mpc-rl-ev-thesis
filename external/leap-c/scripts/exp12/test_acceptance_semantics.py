"""Unit-style check of exp12 step-A semantics against existing exp11 oracle JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from acceptance import HARD_N_MAX, NOMINAL_N_MAX, annotate_acceptance


ROOT = Path(__file__).resolve().parents[2]
EXP11 = ROOT / 'output/exp11_mpcc_mu_state/r1'
DEFAULT_OUTPUT = ROOT / 'output/exp12/step_a/oracle_acceptance_check.json'
REQUIRED_FIELDS = {
    'is_acceptable_hard_max', 'acceptable_nominal', 'nominal_boundary_steps',
    'nominal_boundary_fraction', 'max_abs_n', 'max_nominal_boundary_excess',
    'hard_boundary_excess', 'a_lat_violations', 'max_abs_a_lat',
}


def load_label(path: Path, label: str) -> dict:
    rows = json.loads(path.read_text())
    matches = [row for row in rows if row.get('label') == label]
    assert len(matches) == 1, f'{path}: expected one {label}, found {len(matches)}'
    return annotate_acceptance(dict(matches[0]))


def compact(row: dict) -> dict:
    return {key: row[key] for key in (
        'label', 'steps', 'lap_time_interp_s', 'max_abs_n',
        'nominal_boundary_steps', 'nominal_boundary_fraction',
        'max_nominal_boundary_excess', 'hard_boundary_excess',
        'a_lat_violations', 'max_abs_a_lat',
        'is_acceptable_hard_max', 'acceptable_nominal',
    )}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    apex_source = EXP11 / 'phase_mu_oracle_base010/results.json'
    fixed_source = EXP11 / 'phase_mu_oracle_base0115/results.json'
    apex = load_label(apex_source, 'apex_0.130')
    fixed = load_label(fixed_source, 'fixed_0.120')

    assert REQUIRED_FIELDS <= apex.keys()
    assert REQUIRED_FIELDS <= fixed.keys()
    assert NOMINAL_N_MAX < apex['max_abs_n'] <= HARD_N_MAX
    assert apex['is_acceptable_hard_max'] is True
    assert apex['acceptable_nominal'] is False
    assert apex['a_lat_violations'] > 0, 'a_lat must remain report-only in this fixture'
    assert apex['is_acceptable'] == apex['is_acceptable_hard_max']
    assert apex['acceptable'] == apex['is_acceptable_hard_max']
    assert abs(apex['nominal_boundary_fraction']
               - apex['nominal_boundary_steps'] / apex['steps']) < 1e-15

    assert fixed['max_abs_n'] > HARD_N_MAX
    assert fixed['is_acceptable_hard_max'] is False
    assert fixed['acceptable_nominal'] is False
    assert fixed['hard_boundary_excess'] > 0
    assert fixed['is_acceptable'] == fixed['is_acceptable_hard_max']
    assert fixed['acceptable'] == fixed['is_acceptable_hard_max']

    report = {
        'contract': {
            'primary': 'all-substep max_abs_n <= 0.17 m',
            'nominal_boundary': '0.12 m report-only',
            'a_lat': 'report-only',
        },
        'sources': {'apex_0.130': str(apex_source), 'fixed_0.120': str(fixed_source)},
        'checks': {
            'apex_0.130_expected_hard_true_nominal_false': compact(apex),
            'fixed_0.120_expected_hard_false': compact(fixed),
        },
        'passed': True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
