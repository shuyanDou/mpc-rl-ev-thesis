"""Formal same-state pair data for exp12 Steps D/E.

The collector builds fresh source episodes in the final .10-.13 actor region, stores the
CURRENT-state solved MPC context, and re-solves every local candidate from a deep copy of that
same context with horizon shifting disabled.  Candidate returns use one candidate first action
followed by the same deterministic fixed-mu continuation.

Stages are resumable and shardable:
  python collect_pair_dataset.py --stage sources
  python collect_pair_dataset.py --stage collect --shard 0/4
  python collect_pair_dataset.py --stage aggregate

Run all four collect shards before aggregate.  Train/holdout are separated by complete source
episodes.  The exp11 100-state h-sweep is never read, so it remains an independent final gate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import copy

from common import *
from continuous_mu_oracle import ContinuousCurvatureMuPolicy, ContinuousMuConfig
from prefill_boundary import INIT_JITTER, make_perturbed_env, restore as restore_snapshot
from prefill_boundary import snapshot as snapshot_env


CENTERS = (0.1000, 0.1150, 0.1250, 0.1300)
H_VALUES = (0.0025, 0.0050, 0.0100)
CONTINUATION_MU = 0.1169
GAMMA = 0.995
MAP_JUMP_RATIO = 0.50
MAP_JUMP_MIN_SECANT = 1e-4
KKT_MAX = 1e-4
ORACLE_CFG = ContinuousMuConfig(
    base_mu=0.10, peak_mu=0.13, kappa_lo=0.25, kappa_hi=3.75,
    entry_gain=0.75, max_delta_mu=0.015,
)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    strategy: str
    split: str
    scales: tuple[float, float, float] = (1.0, 1.0, 1.0)
    jitter: tuple[float, float, float] | None = None
    seed: int = 0
    fixed_mu: float = CONTINUATION_MU


# Both splits contain fixed/continuous, nominal/jitter/mismatch episodes, but never share an
# episode.  Quantiles are varied below so repeated track phases come from different corners.
SOURCE_SPECS = (
    SourceSpec('nominal_fixed010', 'fixed', 'train', fixed_mu=0.10),
    SourceSpec('nominal_continuous', 'continuous', 'train'),
    SourceSpec('nominal_fixed1169', 'fixed', 'holdout'),
    SourceSpec('jitter101_fixed1169', 'fixed', 'train', jitter=INIT_JITTER, seed=101),
    SourceSpec('jitter101_continuous', 'continuous', 'holdout', jitter=INIT_JITTER, seed=101),
    SourceSpec('jitter102_continuous', 'continuous', 'train', jitter=INIT_JITTER, seed=102),
    SourceSpec('jitter102_fixed1169', 'fixed', 'holdout', jitter=INIT_JITTER, seed=102),
    SourceSpec('plus2_fixed1169', 'fixed', 'train', scales=(1.02, 0.98, 0.98)),
    SourceSpec('plus2_continuous', 'continuous', 'holdout', scales=(1.02, 0.98, 0.98)),
    SourceSpec('minus2_continuous', 'continuous', 'train', scales=(0.98, 1.02, 1.02)),
    SourceSpec('minus2_fixed1169', 'fixed', 'holdout', scales=(0.98, 1.02, 1.02)),
)


def mu_key(mu: float) -> str:
    return f'{float(mu):.4f}'


def pair_specs() -> list[tuple[float, float]]:
    return [(center, h) for center in CENTERS for h in H_VALUES]


def candidate_mus() -> list[float]:
    values = set(CENTERS)
    for center, h in pair_specs():
        values.update((center - h, center + h))
    return sorted({round(x, 6) for x in values})


def controller_config() -> dict:
    return controller_kwargs(
        threads=1, mu_bounds=MU_BOX_SCAN, warm_start_mode='shifted',
        solver_profile='smooth',
    )


def source_lap_time(states: list[float], pathlength: float) -> float | None:
    def crossing(level: float) -> float | None:
        x = np.asarray(states, dtype=float)
        ix = np.flatnonzero((x[:-1] <= level) & (x[1:] > level))
        if not len(ix):
            return None
        i = int(ix[0])
        return DT * (i + (level - x[i]) / (x[i + 1] - x[i]))
    t0, tf = crossing(0.0), crossing(pathlength)
    return None if t0 is None or tf is None else float(tf - t0)


def collect_one_source(spec: SourceSpec, spec_index: int, kwargs: dict) -> tuple[list[dict], dict]:
    controller = make_controller(**kwargs)
    env = make_perturbed_env(spec.scales, spec.jitter, seed=spec.seed, plant_mode='nominal')
    fallback = Fallback(kwargs, env.unwrapped.cfg)
    obs, _ = env.reset(seed=spec.seed)
    fallback.reset()
    ctx = None
    policy = (ContinuousCurvatureMuPolicy(controller, ORACLE_CFG)
              if spec.strategy == 'continuous' else None)
    steps: list[dict] = []
    rows: list[dict] = []
    arc = [float(obs[0])]
    done = False
    score = 0.0
    final_info: dict = {}
    while not done:
        before = np.asarray(obs, dtype=np.float64).copy()
        snap = snapshot_env(env)
        ob = torch.tensor(before, dtype=torch.float32)[None]
        with torch.no_grad():
            if policy is None:
                mu = float(spec.fixed_mu)
                solved_ctx, action = controller(
                    ob, torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
            else:
                result = policy(ob, ctx, deterministic=True)
                solved_ctx, action = result.ctx, result.action
                mu = float(result.param.item())
        status = int(np.asarray(solved_ctx.status).reshape(-1)[0])
        kkt = float(solver_residuals(controller)[0])
        u_primary = action.numpy()[0].astype(np.float64)
        executed, ctx_exec, fb = fallback.resolve(
            before, status, u_primary, solved_ctx, ctx_before=ctx)
        obs, reward, terminated, truncated, info = env.step(executed)
        done = bool(terminated or truncated)
        score += float(reward)
        arc.append(float(obs[0]))
        row = {
            'step': len(rows) + 1, 'mu': mu, 'status': status,
            'fallback_used': int(fb['fallback_used']), 'kkt_stat': kkt,
            **{f'x{i}': float(v) for i, v in enumerate(before)},
            'max_abs_n_substep': float(info['exp']['max_abs_n_substep']),
        }
        rows.append(row)
        steps.append({
            'obs': before.astype(np.float32), 'ctx': copy.deepcopy(solved_ctx),
            'snapshot': snap, 'source_status': status,
            'source_fallback': int(fb['fallback_used']), 'source_mu': mu,
            'source_kkt_stat': kkt,
        })
        ctx = ctx_exec
        final_info = info
    phases = classify_phases(rows)
    for i, phase in enumerate(phases):
        rows[i]['phase'] = str(phase)
    quantile = (0.25, 0.50, 0.75)[spec_index % 3]
    selected = select_track_phases(rows, quantile=quantile, near_rank=spec_index % 2)
    chosen: list[dict] = []
    used: set[int] = set()
    for label, index in selected.items():
        if index in used:
            continue
        used.add(index)
        state = steps[index]
        # A reference solve/fallback failure would not reproduce the actor's ordinary replay
        # path. Keep it in the episode report, but never make it a pair source.
        if state['source_status'] != 0 or state['source_fallback'] != 0:
            continue
        source_id = f'{spec.name}__{label}__{index:03d}'
        chosen.append({
            **state, 'source_id': source_id, 'source_episode': spec.name,
            'split': spec.split, 'selection': label, 'phase': rows[index]['phase'],
            'source_index': int(index), 'scales': tuple(spec.scales),
            'seed': int(spec.seed), 'strategy': spec.strategy,
        })
    summary = {
        **asdict(spec), 'steps': len(rows), 'score': score,
        'completion': bool(terminated),
        'violation': bool(final_info and final_info.get('task', {}).get('violation', False)),
        'lap_time_interp_s': source_lap_time(arc, env.unwrapped._pathlength),
        'max_abs_n': max(float(r['max_abs_n_substep']) for r in rows),
        'solver_failures': sum(int(r['status'] != 0) for r in rows),
        'fallback_count': sum(int(r['fallback_used']) for r in rows),
        'quantile': quantile, 'near_rank': spec_index % 2,
        'selected': len(chosen),
        'selected_ids': [x['source_id'] for x in chosen],
        'phase_counts': {name: int(sum(r['phase'] == name for r in rows))
                         for name in ('launch',) + PHASE_NAMES},
    }
    env.close()
    del policy, fallback, controller
    return chosen, summary


def collect_sources(output: Path, source_limit: int | None, force: bool) -> dict:
    dest = output / 'sources.pt'
    meta_path = output / 'sources_summary.json'
    if dest.is_file() and meta_path.is_file() and not force:
        print(f'[sources] resume {dest}', flush=True)
        return json.loads(meta_path.read_text())
    specs = SOURCE_SPECS if source_limit is None else SOURCE_SPECS[:source_limit]
    kwargs = controller_config()
    sources: list[dict] = []
    episodes: list[dict] = []
    for i, spec in enumerate(specs):
        selected, report = collect_one_source(spec, i, kwargs)
        sources.extend(selected)
        episodes.append(report)
        print(f"[source] {spec.name}: steps={report['steps']} lap={report['lap_time_interp_s']} "
              f"max|n|={report['max_abs_n']:.6f} selected={len(selected)}", flush=True)
    payload = {
        'schema': 'exp12_pair_sources_v2', 'switches': run_switches(),
        'controller': kwargs, 'oracle_config': asdict(ORACLE_CFG),
        'sources': sources,
    }
    torch.save(payload, dest)
    summary = {
        'schema': payload['schema'], 'sources_file': str(dest),
        'source_episodes': len(episodes), 'source_states': len(sources),
        'train_episodes': sum(x['split'] == 'train' for x in episodes),
        'holdout_episodes': sum(x['split'] == 'holdout' for x in episodes),
        'train_states': sum(x['split'] == 'train' for x in sources),
        'holdout_states': sum(x['split'] == 'holdout' for x in sources),
        'episodes': episodes,
    }
    save_json(meta_path, summary)
    return summary


def load_sources(output: Path) -> dict:
    path = output / 'sources.pt'
    if not path.is_file():
        raise SystemExit(f'missing {path}; run --stage sources first')
    payload = torch.load(path, weights_only=False)
    if payload.get('schema') != 'exp12_pair_sources_v2':
        raise RuntimeError(f'unsupported source schema in {path}')
    return payload


def candidate_return(source: dict, mu_first: float, controller, continuation_mu: float,
                     gamma: float) -> dict:
    obs0 = np.asarray(source['obs'], dtype=np.float32)
    ob = torch.tensor(obs0, dtype=torch.float32)[None]
    with torch.no_grad(), no_shift(controller):
        ctx, action = controller(
            ob, torch.tensor([[float(mu_first)]], dtype=torch.float32),
            ctx=copy.deepcopy(source['ctx']))
    status0 = int(np.asarray(ctx.status).reshape(-1)[0])
    residual0 = np.asarray(solver_residuals(controller), dtype=float)
    u0 = action.numpy()[0].astype(np.float64)
    base = {
        'mu': float(mu_first), 'u0': u0.tolist(), 'status0': status0,
        'kkt0': residual0.tolist(),
    }
    if status0 != 0 or not np.isfinite(u0).all():
        return {
            **base, 'G': None, 'steps': 0, 'end': 'first_solver_failure',
            'solver_failures': 1, 'max_abs_n': None,
        }

    env = make_perturbed_env(
        tuple(source['scales']), None, seed=int(source['seed']), plant_mode='nominal')
    env.reset(seed=int(source['seed']))
    obs = restore_snapshot(env, source['snapshot'])
    obs, reward, terminated, truncated, info = env.step(u0)
    total = float(reward)
    discount = 1.0
    steps = 1
    failures = 0
    max_abs_n = float(info['exp']['max_abs_n_substep'])
    done = bool(terminated or truncated)
    while not done:
        ob = torch.tensor(obs, dtype=torch.float32)[None]
        with torch.no_grad():
            ctx, action = controller(
                ob, torch.tensor([[float(continuation_mu)]], dtype=torch.float32), ctx=ctx)
        status = int(np.asarray(ctx.status).reshape(-1)[0])
        u = action.numpy()[0].astype(np.float64)
        if status != 0 or not np.isfinite(u).all():
            failures += 1
            break
        obs, reward, terminated, truncated, info = env.step(u)
        discount *= float(gamma)
        total += discount * float(reward)
        steps += 1
        max_abs_n = max(max_abs_n, float(info['exp']['max_abs_n_substep']))
        done = bool(terminated or truncated)
    if failures:
        end = 'continuation_solver_failure'
    elif terminated:
        end = 'lap'
    elif info['task']['violation']:
        end = 'off_track'
    else:
        end = 'timeout'
    env.close()
    return {
        **base, 'G': float(total), 'steps': int(steps), 'end': end,
        'solver_failures': int(failures), 'max_abs_n': float(max_abs_n),
    }


def completed_source_ids(output: Path) -> set[str]:
    done: set[str] = set()
    for path in sorted((output / 'raw').glob('raw_shard*.jsonl')):
        for line in path.open():
            if line.strip():
                done.add(str(json.loads(line)['source_id']))
    return done


def collect_raw(output: Path, shard: str, continuation_mu: float, gamma: float,
                limit_sources: int | None) -> dict:
    payload = load_sources(output)
    sources = payload['sources']
    if limit_sources is not None:
        sources = sources[:limit_sources]
    shard_index, shard_count = (int(x) for x in shard.split('/'))
    if not (0 <= shard_index < shard_count):
        raise SystemExit('--shard must be i/n with 0 <= i < n')
    raw_dir = output / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f'raw_shard{shard_index}of{shard_count}.jsonl'
    done = completed_source_ids(output)
    kwargs = controller_config()
    controller = make_controller(**kwargs)
    mus = candidate_mus()
    wrote = 0
    for source_index, source in enumerate(sources):
        if source_index % shard_count != shard_index or source['source_id'] in done:
            continue
        cand = {}
        for mu in mus:
            cand[mu_key(mu)] = candidate_return(
                source, mu, controller, continuation_mu, gamma)
        row = {
            'schema': 'exp12_pair_raw_v2', 'source_id': source['source_id'],
            'source_episode': source['source_episode'], 'split': source['split'],
            'selection': source['selection'], 'phase': source['phase'],
            'source_index': source_index, 'strategy': source['strategy'],
            'scales': list(source['scales']), 'seed': source['seed'],
            'source_mu': source['source_mu'],
            'source_kkt_stat': source['source_kkt_stat'],
            'obs': np.asarray(source['obs'], dtype=np.float32).tolist(),
            'continuation_mu': float(continuation_mu), 'gamma': float(gamma),
            'cand': cand,
        }
        with dest.open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        wrote += 1
        print(f"[pair {shard_index}/{shard_count}] {source['source_id']} "
              f"({wrote} new; {len(mus)} candidates)", flush=True)
    return {'shard': shard, 'new_sources': wrote, 'destination': str(dest)}


def load_raw(output: Path) -> list[dict]:
    rows: dict[str, dict] = {}
    for path in sorted((output / 'raw').glob('raw_shard*.jsonl')):
        for line in path.open():
            if not line.strip():
                continue
            row = json.loads(line)
            source_id = str(row['source_id'])
            if source_id in rows and rows[source_id] != row:
                raise RuntimeError(f'conflicting raw duplicate {source_id} in {path}')
            rows[source_id] = row
    return [rows[key] for key in sorted(rows)]


def pair_record(row: dict, center: float, h: float, action_scale: np.ndarray) -> dict:
    lo = row['cand'][mu_key(center - h)]
    mid = row['cand'][mu_key(center)]
    hi = row['cand'][mu_key(center + h)]
    candidates = (lo, mid, hi)
    solver_failure = any(
        int(c['status0']) != 0 or int(c['solver_failures']) != 0 or c['G'] is None
        for c in candidates)
    kkt_values = [abs(float(x)) for c in candidates for x in c['kkt0']
                  if x is not None and np.isfinite(float(x))]
    max_kkt = max(kkt_values, default=float('inf'))
    kkt_bad = bool(max_kkt > KKT_MAX)
    step_flip = bool(
        lo['steps'] != hi['steps'] or lo['end'] != hi['end'])
    u_lo = np.asarray(lo['u0'], dtype=float)
    u_mid = np.asarray(mid['u0'], dtype=float)
    u_hi = np.asarray(hi['u0'], dtype=float)
    secant = float(np.linalg.norm((u_hi - u_lo) / action_scale))
    midpoint_error = float(np.linalg.norm((0.5 * (u_hi + u_lo) - u_mid) / action_scale))
    map_jump_ratio = midpoint_error / max(secant, 1e-12)
    solution_map_jump = bool(
        secant > MAP_JUMP_MIN_SECANT and map_jump_ratio > MAP_JUMP_RATIO)
    finite_return = not solver_failure and np.isfinite(float(lo['G'])) and np.isfinite(float(hi['G']))
    valid = bool(finite_return and not kkt_bad)
    weight = float(valid and not step_flip and not solution_map_jump)
    g_lo = float(lo['G']) if lo['G'] is not None else None
    g_hi = float(hi['G']) if hi['G'] is not None else None
    return {
        'schema': 'exp12_pair_v2', 'source_state': row['source_id'],
        'source_episode': row['source_episode'], 'split': row['split'],
        'phase': row['phase'], 'selection': row['selection'],
        'strategy': row['strategy'], 'scales': row['scales'], 'seed': row['seed'],
        'obs': row['obs'], 'mu_center': float(center), 'h': float(h),
        'mu_lo': float(center - h), 'mu_hi': float(center + h),
        'u_lo': lo['u0'], 'u_mid': mid['u0'], 'u_hi': hi['u0'],
        'g_lo': g_lo, 'g_hi': g_hi, 'dG': (g_hi - g_lo) if g_lo is not None and g_hi is not None else None,
        'steps_lo': int(lo['steps']), 'steps_hi': int(hi['steps']),
        'end_lo': lo['end'], 'end_hi': hi['end'],
        'solver_failure': solver_failure, 'max_kkt': float(max_kkt),
        'kkt_bad': kkt_bad, 'step_flip': step_flip,
        'du_scaled': secant, 'midpoint_error_scaled': midpoint_error,
        'solution_map_jump_ratio': float(map_jump_ratio),
        'solution_map_jump': solution_map_jump,
        'valid': valid, 'weight': weight,
        'continuation_mu': row['continuation_mu'], 'gamma': row['gamma'],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')


def aggregate(output: Path, allow_partial: bool) -> dict:
    payload = load_sources(output)
    raw = load_raw(output)
    expected_ids = {x['source_id'] for x in payload['sources']}
    found_ids = {x['source_id'] for x in raw}
    missing = sorted(expected_ids - found_ids)
    if missing and not allow_partial:
        raise SystemExit(
            f'{len(missing)} source states are missing raw results; finish all shards first')
    env = make_env()
    action_scale = (
        np.asarray(env.action_space.high, dtype=float)
        - np.asarray(env.action_space.low, dtype=float)
    ) / 2.0
    env.close()
    records = [
        pair_record(row, center, h, action_scale)
        for row in raw for center, h in pair_specs()
    ]
    train_all = [r for r in records if r['split'] == 'train']
    holdout_all = [r for r in records if r['split'] == 'holdout']
    train_episodes = {r['source_episode'] for r in train_all}
    holdout_episodes = {r['source_episode'] for r in holdout_all}
    overlap = sorted(train_episodes & holdout_episodes)
    if overlap:
        raise RuntimeError(f'train/holdout episode leakage: {overlap}')
    # Filtered records remain auditable but never enter PairDataset. This also guarantees every
    # exported training label is finite, which PairDataset validates even for zero weights.
    train = [r for r in train_all if r['weight'] > 0]
    holdout = [r for r in holdout_all if r['weight'] > 0]
    filtered = [r for r in records if r['weight'] <= 0]
    write_jsonl(output / 'train.jsonl', train)
    write_jsonl(output / 'holdout.jsonl', holdout)
    write_jsonl(output / 'filtered_pairs.jsonl', filtered)

    def group(rows: list[dict]) -> dict:
        positive = [r for r in rows if r['weight'] > 0]
        return {
            'records': len(rows), 'source_states': len({r['source_state'] for r in rows}),
            'episodes': len({r['source_episode'] for r in rows}),
            'positive_weight': len(positive),
            'solver_failure': sum(bool(r['solver_failure']) for r in rows),
            'kkt_bad': sum(bool(r['kkt_bad']) for r in rows),
            'step_flip': sum(bool(r['step_flip']) for r in rows),
            'solution_map_jump': sum(bool(r['solution_map_jump']) for r in rows),
            'truth_prefers_higher_mu': (
                float(np.mean([r['dG'] > 0 for r in positive])) if positive else None),
            'mean_dG': float(np.mean([r['dG'] for r in positive])) if positive else None,
            'median_abs_dG': float(np.median([abs(r['dG']) for r in positive]))
            if positive else None,
            'median_du_scaled': float(np.median([r['du_scaled'] for r in positive]))
            if positive else None,
        }

    cells = {}
    for split_name, split_rows in (('train', train_all), ('holdout', holdout_all)):
        for center, h in pair_specs():
            subset = [r for r in split_rows
                      if r['mu_center'] == center and r['h'] == h]
            cells[f'{split_name}_c{center:.3f}_h{h:.4f}'] = group(subset)
    summary = {
        'schema': 'exp12_pair_v2', 'switches': payload['switches'],
        'controller': payload['controller'],
        'centers': list(CENTERS), 'h_values': list(H_VALUES),
        'candidate_mus': candidate_mus(),
        'continuation': {'kind': 'fixed_deterministic',
                         'mu': raw[0]['continuation_mu'] if raw else CONTINUATION_MU,
                         'gamma': raw[0]['gamma'] if raw else GAMMA},
        'filters': {
            'solver_failure': True, 'kkt_max': KKT_MAX,
            'completion_step_flip': True,
            'solution_map_jump_ratio_max': MAP_JUMP_RATIO,
            'solution_map_jump_min_secant': MAP_JUMP_MIN_SECANT,
        },
        'split': 'by complete source episode', 'episode_overlap': overlap,
        'expected_source_states': len(expected_ids), 'raw_source_states': len(found_ids),
        'missing_source_states': missing, 'filtered_records': len(filtered),
        'train': group(train_all) | {'exported_records': len(train)},
        'holdout': group(holdout_all) | {'exported_records': len(holdout)},
        'cells': cells,
        'independent_final_gate': {
            'path': 'output/exp11_mpcc_mu_state/r1/p2_critic_only/h_sweep',
            'used_for_exp12_pair_training': False,
            'description': 'original 100-state deterministic h-sweep remains untouched',
        },
    }
    save_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def configure_step_d(name: str) -> dict:
    switches = configure_run(
        alat_mode='report', plant_mode='nominal', warm_start_mode='shifted',
        solver_profile='smooth', log_file=log_file_for(name))
    expected = {
        'alat_mode': 'report', 'plant_mode': 'nominal',
        'warm_start_mode': 'shifted', 'solver_profile': 'smooth',
    }
    if {key: switches[key] for key in expected} != expected:
        raise RuntimeError(f'Step D switch mismatch: {switches}')
    return switches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='r1/pair_formal_v2')
    parser.add_argument('--stage', choices=('sources', 'collect', 'aggregate', 'all'),
                        default='all')
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--source-limit', type=int, default=None)
    parser.add_argument('--limit-sources', type=int, default=None)
    parser.add_argument('--continuation-mu', type=float, default=CONTINUATION_MU)
    parser.add_argument('--gamma', type=float, default=GAMMA)
    parser.add_argument('--force-sources', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    switches = configure_step_d(args.name)
    output = OUTPUT / args.name
    output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('sources', 'all'):
        summary = collect_sources(output, args.source_limit, args.force_sources)
        print(json.dumps(summary, indent=2), flush=True)
    if args.stage in ('collect', 'all'):
        print(json.dumps(collect_raw(
            output, args.shard, args.continuation_mu, args.gamma,
            args.limit_sources), indent=2), flush=True)
    if args.stage in ('aggregate', 'all'):
        aggregate(output, args.allow_partial)
    save_json(output / 'run_config.json', {
        'schema': 'exp12_pair_collection_v2', 'switches': switches,
        'controller': controller_config(), 'centers': list(CENTERS),
        'h_values': list(H_VALUES), 'candidate_mus': candidate_mus(),
        'continuation_mu': args.continuation_mu, 'gamma': args.gamma,
        'source_specs': [asdict(x) for x in SOURCE_SPECS],
        'source_limit': args.source_limit,
    })


if __name__ == '__main__':
    main()
