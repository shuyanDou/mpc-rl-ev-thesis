"""Convert the completed deterministic h-sweep into disjoint pair train/holdout JSONL files.

This is a zero-environment-step bootstrap for testing the directional-loss implementation.  The
split is by *state*, not by pair, so the same state at another h can never leak into holdout.
For the final experiment, ``collect_pair_dataset.py`` will create a larger training set from replay
states excluded from the original 100-state gate; that gate then remains a fully untouched test.
"""
from common import *
from probe_h_sweep import GATE_N, N_STATES, MU0
from pathlib import Path
import argparse
import random


def load_rows(hs: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for path in sorted(hs.glob('det_shard*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            old = rows.get(int(row['j']))
            if old is not None and old != row:
                raise RuntimeError(f'conflicting duplicate state {row["j"]} in {path}')
            rows[int(row['j'])] = row
    return rows


def replay_states(run: Path, rows: dict[int, dict]) -> dict[int, tuple]:
    state = torch.load(run / 'ckpts' / 'last_buffer.ckpt', weights_only=False)
    entries = state['_extra_state']['buffer']
    pool = [d for d in entries if float(d[7]['episode_id']) >= 100_000]
    random.seed(0)
    sampled = random.sample(pool, min(GATE_N, len(pool)))[:N_STATES]
    js = sorted(rows)
    if len(sampled) != len(js):
        raise RuntimeError(f'replay gave {len(sampled)} states but sweep contains {len(js)}')
    out = dict(zip(js, sampled))
    for j, d in out.items():
        if abs(float(d[0][0]) - float(rows[j]['s'])) >= 1e-6:
            raise RuntimeError(f'state {j} does not match replay')
    return out


def pair(row: dict, replay: tuple, h: float, include_step_flips: bool) -> dict:
    lo_key, hi_key = f'{MU0 - h:.3f}', f'{MU0 + h:.3f}'
    lo, hi = row['cand'][lo_key], row['cand'][hi_key]
    g_lo, g_hi = float(lo['G'][0]), float(hi['G'][0])
    step_flip = bool(lo['steps'][0] != hi['steps'][0] or lo['end'][0] != hi['end'][0])
    valid = not (lo['fallback0'] or hi['fallback0'] or lo['status0'] or hi['status0'])
    return dict(
        schema='exp11_pair_v1', source_state=int(row['j']), phase=row['phase'],
        source_episode=int(replay[7]['episode_id']), source_step=int(replay[7]['step_id']),
        source_global_step=int(replay[7]['global_step']), obs=np.asarray(replay[0], np.float32).tolist(),
        h=float(h), mu_lo=float(MU0 - h), mu_hi=float(MU0 + h),
        u_lo=lo['u0'], u_hi=hi['u0'], g_lo=g_lo, g_hi=g_hi, dG=g_hi - g_lo,
        steps_lo=int(lo['steps'][0]), steps_hi=int(hi['steps'][0]),
        end_lo=lo['end'][0], end_hi=hi['end'][0], step_flip=step_flip,
        valid=valid, weight=float(valid and (include_step_flips or not step_flip)),
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        for record in records:
            f.write(json.dumps(record) + '\n')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('run', nargs='?', default='r1/p2_critic_only')
    p.add_argument('--h', nargs='+', type=float, default=[.005, .01, .02])
    p.add_argument('--holdout-mod', type=int, default=5,
                   help='state j %% holdout_mod == 0 is held out; split is by state')
    p.add_argument('--include-step-flips', action='store_true',
                   help='give nonzero weight to discontinuous completion-step pairs')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    if args.holdout_mod < 2:
        raise SystemExit('--holdout-mod must be >= 2')
    run = OUTPUT / args.run
    hs = run / 'h_sweep'
    rows = load_rows(hs)
    states = replay_states(run, rows)
    train, holdout = [], []
    for j, row in sorted(rows.items()):
        dest = holdout if j % args.holdout_mod == 0 else train
        dest.extend(pair(row, states[j], h, args.include_step_flips) for h in args.h)
    out = Path(args.out) if args.out else run / 'pair_bootstrap'
    write_jsonl(out / 'train.jsonl', train)
    write_jsonl(out / 'holdout.jsonl', holdout)
    summary = dict(schema='exp11_pair_v1', source=str(run), source_kind='existing deterministic h-sweep',
                   split='by source_state', holdout_rule=f'j % {args.holdout_mod} == 0',
                   h=args.h, include_step_flips=bool(args.include_step_flips),
                   train_records=len(train), holdout_records=len(holdout),
                   train_states=len({r['source_state'] for r in train}),
                   holdout_states=len({r['source_state'] for r in holdout}),
                   train_positive_weight=sum(r['weight'] > 0 for r in train),
                   holdout_positive_weight=sum(r['weight'] > 0 for r in holdout))
    save_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    print('->', out)


if __name__ == '__main__':
    main()
