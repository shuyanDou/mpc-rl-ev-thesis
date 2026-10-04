"""Pure-MPCC mu scan for the P0-fixed configuration (checklist 16, 17, 21). No training.

A fresh controller/solver per mu, ctx starting from None, the layered fallback armed, and the
full mu -> predicted-progress diagnostic recorded at every step.

Stages
    coarse  0.01 ... 0.20 step 0.01                              (16, first bullet)
    fine    step 0.005 across the acceptable region and one      (16, second bullet)
            coarse step beyond each of its edges
Both stages write into one directory so the summary sees every point.
"""
from common import *
import argparse

FINE_STEP = 0.005
# Declared before looking at the data: adjacent-mu trajectories are called discontinuous when
# their state distance exceeds this multiple of the median adjacent distance of the scan.
CONTINUITY_OUTLIER_FACTOR = 5.0


def scan_point(kwargs, mu, out, substeps, saturation, seed):
    controller = make_controller(**kwargs)
    fallback = Fallback(kwargs, make_env(substeps, saturation).unwrapped.cfg)
    result, rows = rollout(controller, mu=mu, substeps=substeps, saturation=saturation,
                           seed=seed, fallback=fallback)
    result['acceptable'] = is_acceptable(result)
    result['acceptable_hard_only'] = is_acceptable(result, nominal_boundary=False)
    save_csv(out / f'trajectory_mu{mu:.4f}.csv', rows)
    del controller, fallback
    return result, rows


def trajectory_distance(rows_a, rows_b):
    n = min(len(rows_a), len(rows_b))
    if n == 0:
        return float('inf')
    keys = [f'x{i}' for i in range(6)]
    a = np.array([[r[k] for k in keys] for r in rows_a[:n]])
    b = np.array([[r[k] for k in keys] for r in rows_b[:n]])
    return float(np.linalg.norm(a - b, axis=1).max())


def connected_component(values, acceptable, anchor):
    """Longest run of acceptable, adjacent scan points that contains `anchor`."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ok = {i: acceptable[i] for i in order}
    anchor_idx = min(order, key=lambda i: abs(values[i] - anchor))
    if not ok[anchor_idx]:
        return []
    pos = order.index(anchor_idx)
    lo = hi = pos
    while lo > 0 and ok[order[lo - 1]]:
        lo -= 1
    while hi < len(order) - 1 and ok[order[hi + 1]]:
        hi += 1
    return [values[i] for i in order[lo:hi + 1]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--solver', default='SQP', choices=['SQP', 'SQP_RTI'])
    p.add_argument('--n', type=int, default=None)                   # 4.3
    p.add_argument('--horizon', type=float, default=T_HORIZON)
    p.add_argument('--tol', type=float, default=.0001)
    p.add_argument('--rate-scale', type=float, default=10000.)
    p.add_argument('--exact', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--substeps', type=int, default=None)
    p.add_argument('--saturation', default=None, choices=['per_substep', 'per_step'])
    # dt/N ablation (checklist has no such item; added to answer "why was exp09 safe up to
    # mu=0.20?"). --dt changes the ENVIRONMENT control period; --n/--horizon the OCP grid.
    # They are normally locked together (shooting interval == control period); --allow-mismatch
    # deliberately unlocks them so the two effects can be separated.
    p.add_argument('--dt', type=float, default=None)
    p.add_argument('--max-steps', type=int, default=None)
    p.add_argument('--allow-mismatch', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--stage', default='coarse', choices=['probe', 'coarse', 'fine', 'summary'])
    # 16: the fine grid defaults to the acceptable region +/- one coarse step, but can be
    # restricted so a known-bad interval inside that span is not re-scanned point by point.
    p.add_argument('--fine-lo', type=float, default=None)
    p.add_argument('--fine-hi', type=float, default=None)
    p.add_argument('--fine-step', type=float, default=FINE_STEP)
    p.add_argument('--name', default='baseline_dt010_n20_reward600')   # 21
    args = p.parse_args()

    # Keep 20 s of physical time per episode whatever the control period is.
    if args.dt is not None and args.max_steps is None:
        args.max_steps = int(round(20.0 / args.dt))
    resolved = configure(dt=args.dt, max_steps=args.max_steps,
                         substeps=args.substeps, saturation=args.saturation)
    if args.n is None:
        args.n = int(round(args.horizon / resolved['dt']))

    out = OUTPUT / args.name
    out.mkdir(exist_ok=True)   # resumable: already-scanned mu are skipped below
    kwargs = dict(solver=args.solver, n=args.n, horizon=args.horizon, tol=args.tol,
                  rate_scale=args.rate_scale, exact=args.exact, mu_bounds=MU_BOX_SCAN)
    shooting = args.horizon / args.n
    if abs(shooting - resolved['dt']) > 1e-12 and not args.allow_mismatch:
        raise SystemExit(f'shooting interval {shooting} != control period {resolved["dt"]}; '
                         'pass --allow-mismatch if that decoupling is the point of the run')

    cfg_path = out / 'config.json'
    if args.stage in ('probe', 'coarse') and not cfg_path.is_file():
        save_json(cfg_path, dict(**kwargs, **resolved, shooting_interval=shooting,
            default_mu=MU_DEFAULT, seed=args.seed,
            nominal_n_max=NOMINAL_N_MAX, hard_n_max=HARD_N_MAX,
            reward=dict(w_progress=REWARD.w_progress, w_time=REWARD.w_time, w_bonus=REWARD.w_bonus,
                        w_violation=REWARD.w_violation), timeout_penalty=TIMEOUT_PENALTY,
            fine_step=FINE_STEP, continuity_outlier_factor=CONTINUITY_OUTLIER_FACTOR,
            acceptance_order=ACCEPT_ORDER))

    results_path, rows_cache = out / 'results.json', {}
    results = json.loads(results_path.read_text()) if results_path.is_file() else []
    for mu_file in out.glob('trajectory_mu*.csv'):
        import csv as _csv
        with mu_file.open() as f:
            rows_cache[round(float(mu_file.stem[len('trajectory_mu'):]), 4)] = [
                {k: float(v) if k not in ('fallback_type',) else v for k, v in r.items()}
                for r in _csv.DictReader(f)]

    if args.stage == 'probe':
        todo = [MU_DEFAULT]
    elif args.stage == 'coarse':
        done = [r['mu'] for r in results]
        todo = [m for m in MU_COARSE if not any(abs(m - d) < 1e-9 for d in done)]
    elif args.stage == 'fine':
        done = [r['mu'] for r in results]
        ok = [r['mu'] for r in results if r['acceptable']]
        if not ok:
            raise SystemExit('No acceptable coarse point: refine nothing, inspect the coarse scan.')
        lo = min(ok) - 0.01 if args.fine_lo is None else args.fine_lo
        hi = max(ok) + 0.01 if args.fine_hi is None else args.fine_hi
        grid = np.arange(round(lo, 4), round(hi + args.fine_step / 2, 4), args.fine_step)
        todo = [round(float(m), 4) for m in grid if m > 0
                and not any(abs(m - d) < 1e-9 for d in done)]
    else:
        todo = []

    for mu in todo:
        result, rows = scan_point(kwargs, mu, out, args.substeps, args.saturation, args.seed)
        results = [r for r in results if abs(r['mu'] - mu) > 1e-9] + [result]
        results.sort(key=lambda r: r['mu'])
        rows_cache[round(mu, 4)] = rows
        save_json(results_path, results)
        save_csv(out / 'results.csv', [{k: v for k, v in r.items() if not isinstance(v, dict)}
                                       for r in results])
        print('[mu]', {k: result[k] for k in ['mu', 'steps', 'completion', 'violation', 'timeout',
              'lap_time_interp_s', 'score', 'solver_failures', 'fallback_count', 'max_abs_n',
              'nominal_boundary_violations', 'stalled', 'acceptable', 'max_kkt_stat']}, flush=True)

    # ------------------------------------------------------------------- summary (16)
    values = [r['mu'] for r in results]
    acceptable = [bool(r['acceptable']) for r in results]
    distances = []
    for a, b in zip(sorted(values), sorted(values)[1:]):
        if round(a, 4) in rows_cache and round(b, 4) in rows_cache:
            distances.append(dict(mu_low=a, mu_high=b,
                distance=trajectory_distance(rows_cache[round(a, 4)], rows_cache[round(b, 4)])))
    finite = [d['distance'] for d in distances if np.isfinite(d['distance'])]
    median = float(np.median(finite)) if finite else float('nan')
    for d in distances:
        d['discontinuous'] = bool(np.isfinite(median) and
                                  d['distance'] > CONTINUITY_OUTLIER_FACTOR * median)
    component = connected_component(values, acceptable, MU_DEFAULT)
    # A discontinuity inside the component truncates it on the side away from the default.
    for d in distances:
        if d['discontinuous'] and component and d['mu_low'] in component and d['mu_high'] in component:
            if d['mu_high'] <= MU_DEFAULT:
                component = [m for m in component if m > d['mu_low']]
            elif d['mu_low'] >= MU_DEFAULT:
                component = [m for m in component if m < d['mu_high']]
    ranked = sorted([r for r in results if r['acceptable']], key=acceptance_key)
    summary = dict(
        scanned=len(results), acceptable=[r['mu'] for r in results if r['acceptable']],
        acceptable_hard_only=[r['mu'] for r in results if r['acceptable_hard_only']],
        default_mu_result=next((r for r in results if abs(r['mu'] - MU_DEFAULT) < 1e-9), None),
        connected_component_with_default=component,
        proposed_actor_box=[min(component), max(component)] if component else None,
        best_safe_fixed_mu=ranked[0]['mu'] if ranked else None,
        best_safe_lap_time_s=ranked[0]['lap_time_interp_s'] if ranked else None,
        adjacent_trajectory_distances=distances, median_adjacent_distance=median,
        ready_to_train=bool(component and
                            next((r['acceptable'] for r in results
                                  if abs(r['mu'] - MU_DEFAULT) < 1e-9), False)))
    save_json(out / 'summary.json', summary)
    print('[summary]', json.dumps({k: v for k, v in summary.items()
          if k not in ('adjacent_trajectory_distances', 'default_mu_result')}, indent=2), flush=True)
    log(f'{args.name} / {args.stage}',
        f'纯 MPCC 扫描，无训练。dt={DT}，N={args.n}，substeps={args.substeps}，'
        f'saturation={args.saturation}，reward w_violation={REWARD.w_violation}，'
        f'timeout_penalty={TIMEOUT_PENALTY}，fallback 已启用。\n\n'
        f'本次新扫 {len(todo)} 个 μ。结果：`{args.name}/results.csv`、`{args.name}/summary.json`')


if __name__ == '__main__':
    main()
