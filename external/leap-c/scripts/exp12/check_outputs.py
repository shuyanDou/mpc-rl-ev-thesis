"""Validate the recorded artifacts without creating an environment, controller or solver.

Checks, read-only, over output/exp12:
    every checkpoint file opens, its ZIP CRC is intact and every tensor/float is finite
    every CSV has a complete header and no unexpected non-finite numeric cell
    every console log is free of Python tracebacks
    the replay buffer checkpoint's tuple schema matches what instrumented_trainer.py writes,
    including exp11's 18-field meta dict (plan 5), and every violation transition carries
    risk_label = 1 at distance 0 (plan 7)
"""
import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import torch

torch.set_num_threads(1)
OUT = Path(__file__).resolve().parents[2] / 'output/exp12'
REPLAY_FIELDS = ['obs', 'executed_action', 'reward', 'obs_prime', 'done_for_value', 'kind', 'ctx',
                 'meta']
# instrumented_trainer.META_FIELDS, repeated so this script needs no solver-side import.
META_FIELDS = {'mu_sampled', 'mu_deterministic', 'previous_mu', 'primary_status',
               'executed_status', 'kkt_stat', 'max_abs_a_lat', 'a_lat_excess', 'a_lat_violation',
               'max_abs_n', 'nominal_violation', 'near_boundary', 'fallback_used', 'episode_id',
               'step_id', 'global_step', 'risk_label', 'steps_to_violation'}
# A NaN in these columns is intentional, not a numerical fault.
EXPECTED_NAN = {'lap_time_interp_s', 'pi_loss', 'alpha_loss', 'actor_q_grad_norm',
                'actor_entropy_grad_norm', 'actor_gradient_cosine', 'entropy_gap_z',
                'target_entropy', 'critic_loss_success', 'critic_loss_violation',
                'critic_loss_timeout', 'critic_loss_nonterminal', 'Q_success', 'Q_violation',
                'Q_timeout', 'Q_nonterminal', 'target_success', 'target_violation',
                'target_timeout', 'target_nonterminal', 'max_v_theta_saturation',
                # exp11: nan when the risk head is off, the actor frozen, a class absent from
                # the batch, a track phase absent from the lap, or mu constant (no correlation)
                'actor_risk_grad_norm', 'actor_risk_q_cosine', 'risk_term', 'risk_loss',
                'risk_auroc', 'risk_recall', 'risk_precision', 'risk_p_mean_positive',
                'risk_p_mean_negative', 'holdout_risk_auroc', 'holdout_risk_recall',
                'holdout_risk_precision', 'holdout_risk_p_mean_positive',
                'holdout_risk_p_mean_negative', 'mu_kappa_corr', 'mu_kappa_far_corr',
                'mu_straight', 'mu_corner_entry', 'mu_apex', 'mu_corner_exit',
                'mu_phase_spread', 'mu_step_std', 'previous_mu', 'alpha_loss_value',
                'kkt_stat', 'batch_kkt_stat_max', 'batch_kkt_stat_median'}


def finite_tensors(obj):
    if isinstance(obj, torch.Tensor):
        assert torch.isfinite(obj).all(), 'Non-finite checkpoint tensor'
        return obj.numel()
    if isinstance(obj, dict):
        return sum(finite_tensors(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(finite_tensors(v) for v in obj)
    if isinstance(obj, float):
        assert math.isfinite(obj)
    return 0


def main():
    problems = []
    inventory = defaultdict(lambda: dict(files=0, bytes=0))
    for p in OUT.rglob('*'):
        if p.is_file():
            group = p.relative_to(OUT).parts[0]
            inventory[group]['files'] += 1
            inventory[group]['bytes'] += p.stat().st_size

    validations = []
    required_acceptance = {
        'is_acceptable_hard_max', 'acceptable_nominal', 'nominal_boundary_steps',
        'nominal_boundary_fraction', 'max_abs_n', 'max_nominal_boundary_excess',
        'hard_boundary_excess', 'a_lat_violations', 'max_abs_a_lat',
    }
    for p in sorted(OUT.rglob('validation_*.json')):
        data = json.loads(p.read_text())
        missing = sorted(required_acceptance - set(data))
        if missing:
            problems.append(f'{p}: missing exp12 acceptance fields {missing}')
        alias_ok = (data.get('is_acceptable') == data.get('is_acceptable_hard_max')
                    and data.get('acceptable') == data.get('is_acceptable_hard_max'))
        if not alias_ok:
            problems.append(f'{p}: compatibility acceptance aliases disagree with hard-max')
        validations.append(dict(file=str(p.relative_to(OUT)), missing=missing,
                                aliases_match_hard_max=alias_ok))

    checkpoints = []
    for p in sorted(OUT.rglob('ckpts/*.ckpt')):
        entry = dict(file=str(p.relative_to(OUT)), zip_crc_ok=None, finite_tensor_elements=None)
        try:
            with zipfile.ZipFile(p) as z:
                entry['zip_crc_ok'] = z.testzip() is None
        except Exception as exc:
            entry['zip_crc_ok'] = False
            problems.append(f'{p}: {exc}')
        # trainer_state and the replay buffer hold custom classes; container integrity only.
        if not any(k in p.name for k in ('trainer_state', 'buffer')):
            try:
                entry['finite_tensor_elements'] = finite_tensors(
                    torch.load(p, weights_only=True, map_location='cpu'))
            except Exception as exc:
                problems.append(f'{p}: {exc}')
        checkpoints.append(entry)

    replay = []
    for p in sorted([*OUT.rglob('ckpts/*buffer.ckpt'), *OUT.rglob('prefill_buffer.ckpt')]):
        try:
            d = torch.load(p, weights_only=False, map_location='cpu')
            buf = d['_extra_state']['buffer'] if '_extra_state' in d else d['buffer']
            kinds = Counter(float(t[5]) for t in buf)
            dfv_matches = all((float(t[4]) > 0.5) == (float(t[5]) > 0.5) for t in buf)
            meta_ok = all(isinstance(t[7], dict) and set(t[7]) == META_FIELDS for t in buf)
            label_ok = all(float(t[7]['risk_label']) >= 1.0 and float(t[7]['steps_to_violation']) == 0.0
                           for t in buf if float(t[5]) == 2.0)
            if not meta_ok:
                problems.append(f'{p}: a meta dict does not have exactly the 18 META_FIELDS')
            if not label_ok:
                problems.append(f'{p}: a violation transition is not risk-labelled at distance 0')
            replay.append(dict(file=str(p.relative_to(OUT)), transitions=len(buf),
                               arity=len(buf[0]), fields=REPLAY_FIELDS,
                               kind_histogram={int(k): v for k, v in sorted(kinds.items())},
                               done_for_value_consistent_with_kind=dfv_matches,
                               meta_schema_ok=meta_ok, violation_labels_ok=label_ok,
                               views={k: len(v) for k, v in d.get('_extra_state', {}).get('views', {}).items()}))
            if len(buf[0]) != len(REPLAY_FIELDS):
                problems.append(f'{p}: replay arity {len(buf[0])} != {len(REPLAY_FIELDS)}')
            if not dfv_matches:
                problems.append(f'{p}: done_for_value disagrees with kind')
        except Exception as exc:
            problems.append(f'{p}: {exc}')

    csvs = []
    for p in sorted(OUT.rglob('*.csv')):
        with p.open() as f:
            data = list(csv.DictReader(f))
        if not data:
            problems.append(f'{p}: empty CSV')
            continue
        if any(None in r or None in r.values() for r in data):
            problems.append(f'{p}: ragged row (header/row length mismatch)')
        nonfinite = Counter()
        for row in data:
            for key, value in row.items():
                try:
                    if not math.isfinite(float(value)):
                        nonfinite[key] += 1
                except (TypeError, ValueError):
                    pass
        unexpected = {k: v for k, v in nonfinite.items() if k not in EXPECTED_NAN}
        if unexpected:
            problems.append(f'{p}: unexpected non-finite cells {unexpected}')
        csvs.append(dict(path=str(p.relative_to(OUT)), rows=len(data),
                         nonfinite_expected={k: v for k, v in nonfinite.items() if k in EXPECTED_NAN},
                         nonfinite_unexpected=unexpected))

    consoles = []
    for p in sorted(OUT.glob('*.log')):
        content = p.read_text(errors='replace')
        n = content.count('Traceback (most recent call last)')
        consoles.append(dict(path=p.name, bytes=p.stat().st_size, traceback_count=n))
        if n:
            problems.append(f'{p}: {n} Python traceback(s)')

    result = dict(validation_files=len(validations), validations=validations,
                  checkpoint_files=len(checkpoints), checkpoints=checkpoints,
                  replay_buffers=replay, csv_files=csvs, console_logs=consoles,
                  output_inventory=dict(inventory), problems=problems,
                  notes=['All checks are read-only on raw artifacts.',
                         'A NaN lap time for a non-completing rollout is intentional.',
                         'NaN in a per-transition-kind or actor-gradient column means that '
                         'kind was absent from the minibatch, or the actor was still frozen; '
                         'those keys are emitted on every update so the CSV header stays stable.',
                         'Generated solver binaries are inventoried, not executed.'])
    (OUT / 'checks').mkdir(exist_ok=True)
    (OUT / 'checks' / 'artifact_checks.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(validations=len(validations), checkpoints=len(checkpoints),
                          replay_buffers=len(replay),
                          csvs=len(csvs), console_tracebacks=sum(c['traceback_count'] for c in consoles),
                          problems=len(problems)), indent=2))
    for prob in problems:
        print('  PROBLEM:', prob)
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
