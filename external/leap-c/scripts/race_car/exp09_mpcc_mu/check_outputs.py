"""Validate completed artifacts without creating an environment or solver."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import zipfile
import torch

torch.set_num_threads(1)
OUT = Path(__file__).resolve().parents[3] / 'output/exp09_mpcc_mu'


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
    inventory = defaultdict(lambda: dict(files=0, bytes=0))
    for p in OUT.rglob('*'):
        if p.is_file():
            group = p.relative_to(OUT).parts[0]
            inventory[group]['files'] += 1
            inventory[group]['bytes'] += p.stat().st_size
    checkpoints = []
    for step in range(1000, 10001, 1000):
        for kind in ['pi', 'q', 'q_target', 'log_alpha', 'optimizers', 'trainer_state']:
            p = OUT / f'smoke_10k/ckpts/{step}_{kind}.ckpt'
            assert p.is_file()
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
            # trainer_state contains a custom class; container integrity suffices here.
            n = None if kind == 'trainer_state' else finite_tensors(torch.load(p, weights_only=True, map_location='cpu'))
            checkpoints.append(dict(file=p.name, finite_tensor_elements=n, zip_crc_ok=True))
    with zipfile.ZipFile(OUT / 'smoke_10k/ckpts/last_buffer.ckpt') as z:
        assert z.testzip() is None
    csvs = []
    folders = [p for p in OUT.iterdir() if p.is_dir() and (p.name.startswith('probe_') or p.name in ['baseline_sweep', 'smoke_10k', 'audit'])]
    for folder in folders:
        for p in sorted(folder.rglob('*.csv')):
            with p.open() as f:
                data = list(csv.DictReader(f))
            assert data and all(None not in r and None not in r.values() for r in data), p
            nonfinite = Counter()
            for row in data:
                for key, value in row.items():
                    try:
                        if not math.isfinite(float(value)):
                            nonfinite[key] += 1
                    except ValueError:
                        pass
            csvs.append(dict(path=str(p.relative_to(OUT)), rows=len(data), nonfinite_numeric_cells=dict(nonfinite)))
    consoles = []
    for p in sorted(OUT.glob('*.log')):
        content = p.read_text(errors='replace')
        consoles.append(dict(path=p.name, bytes=p.stat().st_size, traceback_count=content.count('Traceback (most recent call last)')))
    result = dict(checkpoint_files_checked=len(checkpoints), checkpoints=checkpoints, csv_files=csvs,
                  console_logs=consoles, output_inventory=dict(inventory),
                  notes=['All checks are read-only on raw artifacts.',
                         'NaN lap time for a non-completing rollout is intentional; cells are listed, not silently discarded.',
                         'Generated solver binaries are inventoried, not executed.',
                         'Trainer-state and replay ZIP CRC checked; replay semantics checked separately by offline_diagnostics.py.'])
    (OUT / 'analysis/artifact_checks.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(checkpoints=len(checkpoints), csvs=len(csvs), console_tracebacks=sum(p['traceback_count'] for p in consoles))))


if __name__ == '__main__':
    main()
