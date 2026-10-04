"""Why was exp09's mu safe up to 0.20 while dt=0.1/N=20 turns into a sieve above mu=0.080?

Read-only: recomputes derived quantities from the two already-recorded mu scans. No solver,
no environment, no training. Not a checklist item -- it answers a question the checklist's
prescribed configuration raised.

For every scanned mu it reports
    lap time, completion / env violation
    max |n| at STEP ENDS      <- what exp09 (and the environment) actually looks at
    max |n| over SUB-STEPS    <- what the plant really did inside the 0.1 / 0.2 s step
    max |a_lat|, steps above the 4 m/s^2 limit   <- the soft grip constraint
    max predicted contour error                  <- what the MPC PLANNED to do
"""
from common import *
import csv
import argparse
import casadi as ca
from leap_c.examples.race_car.bicycle_model import define_a_long_a_lat_exprs, ALAT_MAX_DEFAULT

_x = ca.SX.sym('x', 6)
_al, _at = define_a_long_a_lat_exprs(_x, None)
_accel = ca.Function('accel', [_x], [_al, _at])


def load(folder: Path):
    out = {}
    for path in sorted(folder.glob('trajectory_mu*.csv')):
        with path.open() as f:
            out[round(float(path.stem[len('trajectory_mu'):]), 4)] = list(csv.DictReader(f))
    return out


def summarise(rows):
    X = np.array([[float(r[f'next_x{i}']) for i in range(6)] for r in rows])
    A = np.array([[float(v) for v in _accel(X[k])] for k in range(len(X))])
    g = lambda k: np.array([float(r[k]) for r in rows])
    return dict(
        steps=len(rows),
        max_abs_n_step_end=float(np.abs(X[:, 1]).max()),
        max_abs_n_substep=float(g('max_abs_n_substep').max()),
        nominal_violations=int(g('nominal_boundary_violation').sum()),
        hard_exceeded_substep=bool(g('max_abs_n_substep').max() > HARD_N_MAX),
        hard_exceeded_step_end=bool(np.abs(X[:, 1]).max() > HARD_N_MAX),
        max_abs_a_lat=float(np.abs(A[:, 1]).max()),
        steps_over_a_lat=int((np.abs(A[:, 1]) > ALAT_MAX_DEFAULT).sum()),
        max_abs_a_long=float(np.abs(A[:, 0]).max()),
        max_predicted_contour=float(g('max_contour_error').max()),
        max_predicted_lag=float(g('max_lag_error').max()),
        max_v_theta_saturation=float(g('v_theta_saturation_fraction').max()),
        max_v=float(X[:, 3].max()),
        solver_failures=int((g('status') != 0).sum()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fine', default='baseline_dt010_n20_reward600')
    p.add_argument('--coarse', default='ablation_dt020_n10')
    p.add_argument('--out', default='analysis_why_exp09_safe')
    args = p.parse_args()
    out = OUTPUT / args.out
    out.mkdir(exist_ok=True)

    tables = {}
    for tag, folder in [('dt010_n20', args.fine), ('dt020_n10', args.coarse)]:
        results = {round(r['mu'], 4): annotate_acceptance(r)
                       for r in json.loads((OUTPUT / folder / 'results.json').read_text())}
        rows = []
        for mu, traj in sorted(load(OUTPUT / folder).items()):
            s = summarise(traj)
            r = results.get(mu, {})
            rows.append(dict(config=tag, mu=mu, lap_time_interp_s=r.get('lap_time_interp_s'),
                             completion=r.get('completion'), env_violation=r.get('violation'),
                             timeout=r.get('timeout'),
                             is_acceptable_hard_max=r.get('is_acceptable_hard_max'),
                             fallback_count=r.get('fallback_count'), **s))
        tables[tag] = rows
        save_csv(out / f'{tag}.csv', rows)

    combined = tables['dt010_n20'] + tables['dt020_n10']
    save_csv(out / 'combined.csv', combined)

    header = (f"{'cfg':>10} {'mu':>6} {'lap':>7} {'done':>5} {'envV':>5} {'ok':>5} "
              f"{'n@end':>7} {'n@sub':>7} {'hardEnd':>7} {'hardSub':>7} {'nom#':>4} "
              f"{'a_lat':>6} {'>4#':>4} {'planN':>6} {'maxV':>5} {'sf':>3}")
    for tag in ('dt020_n10', 'dt010_n20'):
        print(f'\n===== {tag} =====')
        print(header)
        for r in tables[tag]:
            lap = r['lap_time_interp_s']
            print(f"{r['config']:>10} {r['mu']:6.3f} {(f'{lap:.3f}' if lap else '—'):>7} "
                  f"{str(r['completion'])[:5]:>5} {str(r['env_violation'])[:5]:>5} "
                  f"{str(r['is_acceptable_hard_max'])[:5]:>5} "
                  f"{r['max_abs_n_step_end']:7.4f} {r['max_abs_n_substep']:7.4f} "
                  f"{str(r['hard_exceeded_step_end'])[:5]:>7} {str(r['hard_exceeded_substep'])[:5]:>7} "
                  f"{r['nominal_violations']:4d} {r['max_abs_a_lat']:6.3f} {r['steps_over_a_lat']:4d} "
                  f"{r['max_predicted_contour']:6.4f} {r['max_v']:5.2f} {r['solver_failures']:3d}")

    # The two headline claims, computed rather than asserted.
    verdict = {}
    for tag in ('dt020_n10', 'dt010_n20'):
        rows = tables[tag]
        safe_by_a_lat = [r['mu'] for r in rows if r['steps_over_a_lat'] == 0 and r['completion']]
        hidden = [r['mu'] for r in rows if r['hard_exceeded_substep'] and not r['env_violation']]
        verdict[tag] = dict(
            largest_mu_within_a_lat_limit=max(safe_by_a_lat) if safe_by_a_lat else None,
            mu_with_hidden_hard_excursion=hidden,
            n_mu_env_says_ok=sum(1 for r in rows if r['completion'] and not r['env_violation']),
            n_mu_acceptable=sum(1 for r in rows if r['is_acceptable_hard_max']),
            max_v_theta_saturation=max(r['max_v_theta_saturation'] for r in rows))
    save_json(out / 'verdict.json', verdict)
    print('\n[verdict]', json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
