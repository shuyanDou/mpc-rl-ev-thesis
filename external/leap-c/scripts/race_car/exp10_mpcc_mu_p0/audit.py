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


def audit_one(mu, dtype, kwargs, out_rows):
    base = OUTPUT / 'baseline_dt010_n20_reward600'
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='audit_sensitivity')
    args = p.parse_args()
    out = OUTPUT / args.name
    out.mkdir(exist_ok=True)
    # Resumable: a (dtype, mu) block already on disk is not recomputed. Each block writes
    # 6 states x 7 epsilons, so a block is complete iff it has that many rows.
    fd_path = out / 'finite_difference.csv'
    rows = []
    if fd_path.is_file():
        with fd_path.open() as f:
            for r in csv.DictReader(f):
                r['probe_mu'] = float(r['probe_mu'])
                r['eps'] = float(r['eps'])
                for k, v in r.items():
                    if k not in ('dtype', 'state', 'active_names', 'beyond_names'):
                        try:
                            r[k] = float(v)
                        except (TypeError, ValueError):
                            pass
                rows.append(r)
        print(f'[audit] resuming from {len(rows)} existing rows', flush=True)
    expected_per_block = 6 * len(EPSILONS)
    for dtype in (torch.float32, torch.float64):
        tag = 'float64' if dtype == torch.float64 else 'float32'
        kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
                      exact=True, mu_bounds=MU_BOX_TRAIN, mu_default=MU_START, threads=1)
        for mu in PROBE_MUS:
            have = sum(1 for r in rows if r['dtype'] == tag and abs(r['probe_mu'] - mu) < 1e-12)
            if have >= expected_per_block:
                print(f'[audit] mu={mu} {tag} already complete ({have} rows), skipped', flush=True)
                continue
            rows = [r for r in rows if not (r['dtype'] == tag and abs(r['probe_mu'] - mu) < 1e-12)]
            audit_one(mu, dtype, kwargs, rows)
            save_csv(fd_path, rows)
            print(f'[audit] mu={mu} {tag} done ({len(rows)} rows)', flush=True)
    save_csv(fd_path, rows)

    # ---------------------------------------------------------------- summary per state
    summary = []
    for dtype in ('float32', 'float64'):
        for mu in PROBE_MUS:
            for state in sorted({r['state'] for r in rows}):
                sel = [r for r in rows if r['dtype'] == dtype and r['probe_mu'] == mu
                       and r['state'] == state]
                if not sel:
                    continue
                best = min(sel, key=lambda r: r['relative_error'])
                summary.append(dict(
                    dtype=dtype, probe_mu=mu, state=state, s=sel[0]['s'],
                    best_eps=best['eps'], best_relative_error=best['relative_error'],
                    best_cosine=best['cosine'],
                    worst_relative_error=max(r['relative_error'] for r in sel),
                    min_cosine=min(r['cosine'] for r in sel),
                    sign_flips=int(sum(1 for r in sel if r['cosine'] < 0)),
                    analytic_norm=sel[0]['analytic_norm'],
                    fd_norm_range=f"{min(r['fd_norm'] for r in sel):.4g}..{max(r['fd_norm'] for r in sel):.4g}",
                    kkt_stat=sel[0]['kkt_stat'], active=sel[0]['active_names'],
                    beyond=sel[0]['beyond_names'],
                    any_solver_failure=int(any(r['status'] or r['status_minus'] or r['status_plus']
                                               for r in sel))))
    save_csv(out / 'summary.csv', summary)
    verdict = dict(
        rows=len(rows), probe_states=sorted({r['state'] for r in rows}), epsilons=EPSILONS,
        probe_mus=PROBE_MUS,
        # 20, last bullet: a wrong DIRECTION cannot be fixed by clipping; only a right
        # direction with an extreme magnitude is a clipping candidate.
        wrong_direction_cases=[dict(dtype=r['dtype'], mu=r['probe_mu'], state=r['state'],
                                    eps=r['eps'], cosine=r['cosine'])
                               for r in rows if r['cosine'] < 0],
        best_achievable_relative_error=min(s['best_relative_error'] for s in summary),
        worst_best_relative_error=max(s['best_relative_error'] for s in summary),
        states_with_any_negative_cosine=sorted({s['state'] for s in summary if s['sign_flips']}),
        float64_improves=[dict(state=s['state'], mu=s['probe_mu'],
                               f32=next(t['best_relative_error'] for t in summary
                                        if t['dtype'] == 'float32' and t['state'] == s['state']
                                        and t['probe_mu'] == s['probe_mu']),
                               f64=s['best_relative_error'])
                          for s in summary if s['dtype'] == 'float64'])
    save_json(out / 'verdict.json', verdict)
    print('[verdict]', json.dumps({k: v for k, v in verdict.items()
                                   if k != 'float64_improves'}, indent=2)[:2000], flush=True)
    log('灵敏度审计重做（清单二十）',
        f'无训练。dt={DT}、N={N_HORIZON}、substeps={PLANT_SUBSTEPS}、box={MU_BOX_TRAIN}、'
        f'warm-start 已修、terminal/replay 已修。探测 μ={PROBE_MUS}，'
        f'状态类别 {sorted({r["state"] for r in rows})}，ε={EPSILONS}，float32 与 float64 对照。'
        f'\n\n结果：`{args.name}/finite_difference.csv`、`{args.name}/summary.csv`、`{args.name}/verdict.json`')


if __name__ == '__main__':
    main()
