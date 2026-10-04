"""Sensitivity audit redone for the P0 configuration (checklist 20). No training.

Required by 20 to be rerun after dt=0.1, N=20, the new integration precision, the new mu box,
the warm-start fix and the terminal/replay fix -- all of which are in place.

Per probe state: the analytic du/dmu from the backward solver against central finite
differences at seven epsilons, in float32 and float64, with mu+eps and mu-eps each starting
from an INDEPENDENT deepcopy of the same warm-start context and using their own solver, so
neither can see the other's iterate.
"""
from common import *
from copy import deepcopy
import argparse
import csv
import casadi as ca
from leap_c.examples.race_car.bicycle_model import (
    define_a_long_a_lat_exprs, ALAT_MAX_DEFAULT, ALONG_MAX_DEFAULT, N_MAX_DEFAULT,
    THROTTLE_MIN_DEFAULT, THROTTLE_MAX_DEFAULT, DELTA_MIN_DEFAULT, DELTA_MAX_DEFAULT,
)

EPSILONS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
PROBE_MUS = [0.05, 0.08, 0.085]     # training start, oracle, the sieve hole that crashes
# R1 classification (declared before running): an epsilon is VALID only if it is at least
# VALID_EPS_FACTOR x the profile's stationarity tolerance -- below that the finite difference
# measures solver error, and is kept only to show the noise. With >= 2 valid epsilons a point is
#   smooth  if every consecutive pair of valid FDs agrees (cosine > 0.9, relative diff < 0.5)
#   jump    if the FD norm varies by more than JUMP_RATIO across the valid epsilons
#   mixed   otherwise
# and "analytic gradient points the wrong way" is only ever counted on smooth points.
VALID_EPS_FACTOR = 3.0
JUMP_RATIO = 10.0
S_COUNTEREXAMPLE = 1.94             # exp09's worst finite-difference state

_x = ca.SX.sym('x', 6)
_al, _at = define_a_long_a_lat_exprs(_x, None)
_accel = ca.Function('accel', [_x], [_al, _at])
_LH = np.array([-ALONG_MAX_DEFAULT, -ALAT_MAX_DEFAULT, -N_MAX_DEFAULT,
                THROTTLE_MIN_DEFAULT, DELTA_MIN_DEFAULT])
_UH = np.array([ALONG_MAX_DEFAULT, ALAT_MAX_DEFAULT, N_MAX_DEFAULT,
                THROTTLE_MAX_DEFAULT, DELTA_MAX_DEFAULT])
_H_NAMES = ['a_long', 'a_lat', 'e_c', 'D', 'delta']


def select_probe_steps(traj: list[dict]) -> dict[str, int]:
    """Pick one step index per state category required by 20 (0-based into ``traj``)."""
    s = np.array([float(r['x0']) for r in traj])
    n = np.array([float(r['x1']) for r in traj])
    v = np.array([float(r['x3']) for r in traj])
    delta = np.array([float(r['x5']) for r in traj])
    a_lat = np.array([float(_accel(np.array([float(r[f'x{i}']) for i in range(6)]))[1])
                      for r in traj])
    on_track = s > 0.0
    idx = np.flatnonzero(on_track)
    pick = lambda arr, want_max: int(idx[np.argmax(arr[idx])] if want_max
                                     else idx[np.argmin(arr[idx])])
    return {
        'launch': 0,
        's_1p94_counterexample': int(np.argmin(np.abs(s - S_COUNTEREXAMPLE))),
        'straight': pick(np.abs(delta), False),
        'corner': pick(np.abs(a_lat), True),
        'slowest': pick(v, False),
        'near_boundary': pick(np.abs(n), True),
    }


def active_constraint_summary(ctx, n_horizon, index=0):
    """Which soft path constraints are at (or past) their bound along the plan."""
    x = np.asarray(ctx.iterate.x).reshape(-1, n_horizon + 1, NX_MPCC_V2)[index]
    h = np.empty((n_horizon + 1, 5))
    for k in range(n_horizon + 1):
        al, at = _accel(x[k, :6])
        h[k] = [float(al), float(at), x[k, 1], x[k, 4], x[k, 5]]
    tol = 1e-6
    near = (h >= _UH - tol) | (h <= _LH + tol)
    beyond = (h > _UH + tol) | (h < _LH - tol)
    sl = np.asarray(ctx.iterate.sl).reshape(len(np.atleast_2d(ctx.iterate.sl)), -1)[index]
    su = np.asarray(ctx.iterate.su).reshape(len(np.atleast_2d(ctx.iterate.su)), -1)[index]
    return dict(
        active_names='|'.join(nm for j, nm in enumerate(_H_NAMES) if near[:, j].any()) or 'none',
        beyond_names='|'.join(nm for j, nm in enumerate(_H_NAMES) if beyond[:, j].any()) or 'none',
        n_active_stage_constraints=int(near.sum()),
        n_beyond_stage_constraints=int(beyond.sum()),
        max_slack_lower=float(np.abs(sl).max()), max_slack_upper=float(np.abs(su).max()))


def snapshots_for(mu, steps, kwargs, dtype):
    """Re-run the deterministic rollout and deepcopy the warm-start ctx at the wanted steps.

    ``ctx_before`` is the context the ONLINE solve used at that step, i.e. the previous
    step's solution; the audit re-solves from exactly that, so it audits the sensitivity at
    the state/warm-start pair that deployment actually visits.
    """
    controller = make_controller(**kwargs)
    env = make_env()
    obs, _ = env.reset(seed=0)
    ctx = None
    out = {}
    wanted = {v: k for k, v in steps.items()}
    for step in range(max(steps.values()) + 1):
        if step in wanted:
            out[wanted[step]] = (obs.copy(), deepcopy(ctx))
        with torch.no_grad():
            ctx, u = controller(torch.tensor(obs, dtype=dtype)[None],
                                torch.tensor([[mu]], dtype=dtype), ctx=ctx)
        obs, _, te, tr, _ = env.step(u.numpy()[0])
        if te or tr:
            break
    env.close()
    del controller
    return out


def audit_one(mu, dtype, kwargs, out_rows, baseline='baseline_dt010_n20_reward600'):
    base = OUTPUT / baseline
    with (base / f'trajectory_mu{mu:.4f}.csv').open() as f:
        traj = list(csv.DictReader(f))
    steps = select_probe_steps(traj)
    snaps = snapshots_for(mu, steps, kwargs, dtype)
    analytic_controller = make_controller(**kwargs)
    fd_controllers = {sign: make_controller(**kwargs) for sign in (-1, 1)}
    tag = 'float64' if dtype == torch.float64 else 'float32'
    for name, (obs, prior) in snaps.items():
        ob = torch.tensor(obs, dtype=dtype)[None]
        ctx_a, u_a = analytic_controller(ob, torch.tensor([[mu]], dtype=dtype, requires_grad=True),
                                        ctx=deepcopy(prior))
        jac = analytic_controller.jacobian_action_param(ctx_a)[0, :, 0]
        residuals = solver_residuals(analytic_controller)
        active = active_constraint_summary(ctx_a, kwargs['n'])
        status_a = int(np.asarray(ctx_a.status).reshape(-1)[0])
        for eps in EPSILONS:
            actions, statuses = [], []
            for sign in (-1, 1):
                with torch.no_grad():
                    ct, act = fd_controllers[sign](
                        ob, torch.tensor([[mu + sign * eps]], dtype=dtype),
                        ctx=deepcopy(prior))   # independent copy per side, per epsilon
                actions.append(act.numpy()[0].astype(np.float64))
                statuses.append(int(np.asarray(ct.status).reshape(-1)[0]))
            fd = (actions[1] - actions[0]) / (2 * eps)
            ja = np.asarray(jac[:2], dtype=np.float64)
            out_rows.append(dict(
                probe_mu=mu, dtype=tag, state=name, step=steps[name], s=float(obs[0]),
                n=float(obs[1]), v=float(obs[3]), eps=eps,
                status=status_a, status_minus=statuses[0], status_plus=statuses[1],
                analytic_du0_dmu=float(ja[0]), analytic_du1_dmu=float(ja[1]),
                analytic_dvtheta_dmu=float(jac[2]),
                fd_du0_dmu=float(fd[0]), fd_du1_dmu=float(fd[1]),
                relative_error=float(np.linalg.norm(ja - fd) / (np.linalg.norm(fd) + 1e-12)),
                cosine=float(np.dot(ja, fd) / (np.linalg.norm(ja) * np.linalg.norm(fd) + 1e-20)),
                analytic_norm=float(np.linalg.norm(ja)), fd_norm=float(np.linalg.norm(fd)),
                kkt_stat=float(residuals[0]), kkt_eq=float(residuals[1]),
                kkt_ineq=float(residuals[2]), kkt_comp=float(residuals[3]), **active))
    del analytic_controller, fd_controllers


def classify_point(sel: list[dict], tol_stat: float) -> dict:
    """R1 two-level FD verdict for one (state, mu) over its epsilon sweep."""
    # (1 - 1e-9): 3.0 * 1e-4 is 3.0000000000000003e-4 in floating point, which silently
    # excluded eps = 3e-4 for the 'current' profile in the first run of this rule
    valid = sorted([r for r in sel if r['eps'] >= VALID_EPS_FACTOR * tol_stat * (1 - 1e-9)
                    and not (r['status_minus'] or r['status_plus'])], key=lambda r: r['eps'])
    out = dict(valid_eps=[r['eps'] for r in valid])
    if len(valid) < 2:
        out['class'] = 'undetermined (fewer than 2 valid epsilons)'
        return out
    g = [np.array([r['fd_du0_dmu'], r['fd_du1_dmu']]) for r in valid]
    norms = [float(np.linalg.norm(x)) for x in g]
    agree = []
    for a, b in zip(g, g[1:]):
        big = max(np.linalg.norm(a), np.linalg.norm(b))
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))
        agree.append(cos > 0.9 and float(np.linalg.norm(a - b)) / (big + 1e-12) < 0.5)
    ratio = max(norms) / max(min(norms), 1e-12)
    out['fd_norm_ratio'] = ratio
    if all(agree):
        out['class'] = 'smooth'
        ref = valid[-1]                 # the largest valid epsilon: least noise
        out['analytic_vs_fd_cosine'] = ref['cosine']
        out['analytic_vs_fd_relative_error'] = ref['relative_error']
        out['wrong_direction'] = bool(ref['cosine'] < 0)
        out['usable'] = bool(ref['cosine'] > 0.9 and ref['relative_error'] < 0.2)
    elif ratio > JUMP_RATIO:
        out['class'] = 'jump'
    else:
        out['class'] = 'mixed'
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='audit_sensitivity')
    p.add_argument('--baseline', default='baseline_dt010_n20_reward600',
                   help='fixed-mu scan whose trajectories provide the probe states')
    p.add_argument('--probe-mus', type=float, nargs='+', default=PROBE_MUS)
    p.add_argument('--dtypes', nargs='+', default=['float32', 'float64'],
                   choices=['float32', 'float64'])
    add_run_arguments(p)
    args = p.parse_args()
    sw = configure_run(alat_mode=args.alat_mode, plant_mode=args.plant_mode,
                       warm_start_mode=args.warm_start_mode, solver_profile=args.solver_profile,
                       log_file=log_file_for(args.name))
    tol_stat = SOLVER_PROFILES[sw['solver_profile']]['tol_stat']
    out = OUTPUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    # Resumable: a (dtype, mu) block already on disk is not recomputed. Each block writes
    # 6 states x 7 epsilons, so a block is complete iff it has that many rows.
    fd_path = out / 'finite_difference.csv'
    rows = []
    if fd_path.is_file():
        with fd_path.open() as f:
            for r in csv.DictReader(f):
                for k, v in r.items():
                    if k not in ('dtype', 'state', 'active_names', 'beyond_names'):
                        try:
                            r[k] = float(v)
                        except (TypeError, ValueError):
                            pass
                rows.append(r)
        print(f'[audit] resuming from {len(rows)} existing rows', flush=True)
    expected_per_block = 6 * len(EPSILONS)
    for tag in args.dtypes:
        dtype = torch.float64 if tag == 'float64' else torch.float32
        kwargs = controller_kwargs(mu_bounds=MU_BOX_TRAIN, mu_default=MU_START, threads=1,
                                   warm_start_mode=sw['warm_start_mode'],
                                   solver_profile=sw['solver_profile'])
        for mu in args.probe_mus:
            have = sum(1 for r in rows if r['dtype'] == tag and abs(r['probe_mu'] - mu) < 1e-12)
            if have >= expected_per_block:
                print(f'[audit] mu={mu} {tag} already complete ({have} rows), skipped', flush=True)
                continue
            rows = [r for r in rows if not (r['dtype'] == tag and abs(r['probe_mu'] - mu) < 1e-12)]
            audit_one(mu, dtype, kwargs, rows, args.baseline)
            save_csv(fd_path, rows)
            print(f'[audit] mu={mu} {tag} done ({len(rows)} rows)', flush=True)
    save_csv(fd_path, rows)

    summary = []
    for tag in args.dtypes:
        for mu in args.probe_mus:
            for state in sorted({r['state'] for r in rows}):
                sel = [r for r in rows if r['dtype'] == tag and abs(r['probe_mu'] - mu) < 1e-12
                       and r['state'] == state]
                if not sel:
                    continue
                c = classify_point(sel, tol_stat)
                noise = [r for r in sel if r['eps'] < VALID_EPS_FACTOR * tol_stat * (1 - 1e-9)]
                summary.append(dict(
                    dtype=tag, probe_mu=mu, state=state, s=sel[0]['s'], cls=c['class'],
                    valid_eps=' '.join(f'{e:g}' for e in c['valid_eps']),
                    fd_norm_ratio=c.get('fd_norm_ratio'),
                    analytic_vs_fd_cosine=c.get('analytic_vs_fd_cosine'),
                    analytic_vs_fd_relative_error=c.get('analytic_vs_fd_relative_error'),
                    wrong_direction=c.get('wrong_direction'), usable=c.get('usable'),
                    noise_eps_min_cosine=min((r['cosine'] for r in noise), default=None),
                    analytic_norm=sel[0]['analytic_norm'], kkt_stat=sel[0]['kkt_stat'],
                    active=sel[0]['active_names'],
                    any_solver_failure=int(any(r['status'] or r['status_minus'] or r['status_plus']
                                               for r in sel))))
    save_csv(out / 'summary.csv', summary)
    smooth = [x for x in summary if x['cls'] == 'smooth']
    verdict = dict(
        switches=sw, tol_stat=tol_stat, valid_eps_rule=f'eps >= {VALID_EPS_FACTOR} x tol_stat',
        jump_ratio=JUMP_RATIO, points=len(summary),
        classes={c: sum(1 for x in summary if x['cls'] == c) for c in sorted({x['cls'] for x in summary})},
        smooth_wrong_direction=sum(1 for x in smooth if x['wrong_direction']),
        smooth_usable=sum(1 for x in smooth if x['usable']),
        smooth_points=len(smooth),
        by_mu={f'{mu:g}': {c: sum(1 for x in summary if x['probe_mu'] == mu and x['cls'] == c)
                           for c in sorted({x['cls'] for x in summary})} for mu in args.probe_mus},
        solver_failures=sum(x['any_solver_failure'] for x in summary))
    save_json(out / 'verdict.json', verdict)
    print('[verdict]', json.dumps(verdict, indent=1), flush=True)
    log(f'R1 有限差分审计（{args.name}）',
        f"开关 {sw['plant_mode']}/{sw['warm_start_mode']}/{sw['solver_profile']}，probe μ={args.probe_mus}，"
        f"有效 ε ≥ {VALID_EPS_FACTOR}×tol_stat={VALID_EPS_FACTOR * tol_stat:g}。分类 {verdict['classes']}；"
        f"光滑点中方向相反 {verdict['smooth_wrong_direction']}/{verdict['smooth_points']}、"
        f"可用 {verdict['smooth_usable']}/{verdict['smooth_points']}。\n\n产物：`{args.name}/`")


if __name__ == '__main__':
    main()
