"""R1 Phase 1: does the warm start pick the MPC's solution branch?  (and what does a profile cost)

exp11 measured that 14 of 36 crash-anchor branch outcomes flip from the first solve's warm
start alone. The critic only sees (s, u), so if the initial guess h_t decides which local
solution u_t is, the policy the critic evaluates depends on a hidden state.

For N_STATES states along one fixed-mu lap (driven exactly as deployment drives it: shifted
warm start, fallback armed), each state is solved three times, each on its own solver:

    shifted     the ctx the deployed controller actually used there (previous solution,
                horizon-shifted)                                   -- what the policy does
    canonical   ctx = None: the feasible initializer from the current state only
    self        the shifted solve's own solution as initial guess, no shift
                (a fixed-point check: a converged solution re-solved from itself must stay)

Per state and mode: u0 = [derD, derDelta], status, the four KKT residuals, objective value,
SQP iterations, wall time, the full predicted state trajectory, active constraints and slacks.
Differences are reported against 'shifted'. A closed-loop lap in canonical mode is driven too,
so a branch difference that matters shows up as a lap-time difference.

Decision rule (R1 plan section 3):
    u0 essentially identical across modes   -> keep 'shifted'; the critic needs no context
    u0 often clearly different              -> run the main experiment in 'canonical'
    canonical much slower / failing more    -> only then consider context features

Run:  python audit_warmstart.py --solver-profile current --plant-mode nominal [--mu 0.06]
"""
from common import *
from audit import active_constraint_summary
from copy import deepcopy
import argparse
import time

N_STATES = 20
# |du0| is on the rate scale of the actuators (derD, derDelta in [-10, 10]); a branch
# difference that matters is orders of magnitude above the solver tolerance. Declared before
# looking at the data.
U0_DIFF_THRESHOLD = 1e-2


def solve_stats(controller):
    planner = controller.planner
    s0 = planner.diff_mpc.diff_mpc_fun.forward_batch_solver.ocp_solvers[0]
    res = solver_residuals(controller)
    try:
        it = int(s0.get_stats('nlp_iter'))
    except Exception:
        try:
            it = int(s0.get_stats('sqp_iter'))
        except Exception:
            it = -1
    return res, it


def one_solve(controller, ob, mu, ctx, no_shift_flag=False):
    planner = controller.planner
    t0 = time.perf_counter()
    with torch.no_grad():
        if no_shift_flag:
            with planner.no_shift():
                c, u0, x_plan, u_plan, value = planner(ob, param=torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
        else:
            c, u0, x_plan, u_plan, value = planner(ob, param=torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
    dt = time.perf_counter() - t0
    res, it = solve_stats(controller)
    n = planner.cfg.N_horizon
    return dict(ctx=c, u0=u0.numpy()[0].astype(np.float64), x_plan=np.asarray(c.iterate.x).reshape(-1, n + 1, NX_MPCC_V2)[0],
                status=int(np.asarray(c.status).reshape(-1)[0]), kkt=res, iters=it, time_s=dt,
                value=float(np.asarray(value).reshape(-1)[0]), active=active_constraint_summary(c, n))


def drive(kwargs, mu, warm_start_mode):
    """One deployed lap; returns (rows, per-step (obs, ctx_before, ctx_after))."""
    kw = dict(kwargs, warm_start_mode=warm_start_mode, threads=1)
    controller = make_controller(**kw)
    fallback = Fallback(kw, make_env().unwrapped.cfg)
    env = make_env()
    obs, _ = env.reset(seed=0)
    ctx, rows, snaps, steps_t = None, [], [], []
    while True:
        before = deepcopy(ctx)
        t0 = time.perf_counter()
        with torch.no_grad():
            ctx, act = controller(torch.tensor(obs, dtype=torch.float32)[None],
                                  torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
        steps_t.append(time.perf_counter() - t0)
        status = int(np.asarray(ctx.status).reshape(-1)[0])
        u_np, ctx, fb = fallback.resolve(obs, status, act.numpy()[0].astype(np.float64), ctx,
                                         ctx_before=before)
        snaps.append((obs.copy(), before, deepcopy(ctx), status))
        obs_n, r, te, tr, info = env.step(u_np)
        rows.append(dict(s=float(obs[0]), status=status, fallback=int(fb['fallback_used'])))
        obs = obs_n
        if te or tr:
            break
    lap = dict(steps=len(rows), completion=bool(te), violation=bool(info['task']['violation']),
               solver_failures=int(sum(r['status'] != 0 for r in rows)),
               fallbacks=int(sum(r['fallback'] for r in rows)),
               mean_solve_s=float(np.mean(steps_t)), max_solve_s=float(np.max(steps_t)),
               max_abs_a_lat=float(info['train_episode']['max_abs_a_lat']) if 'train_episode' in info else None)
    # lap time from the recorded s trajectory (same crossing rule as rollout)
    s = np.array([r['s'] for r in rows] + [float(obs[0])])
    def cross(level):
        ix = np.flatnonzero((s[:-1] <= level) & (s[1:] > level))
        return None if not len(ix) else DT * (ix[0] + (level - s[ix[0]]) / (s[ix[0] + 1] - s[ix[0]]))
    t0, tf = cross(0.0), cross(env.unwrapped._pathlength)
    lap['lap_time_interp_s'] = (tf - t0) if (t0 is not None and tf is not None) else None
    env.close()
    return lap, snaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mu', type=float, default=0.06)
    p.add_argument('--n-states', type=int, default=N_STATES)
    p.add_argument('--name', default=None)
    add_run_arguments(p)
    args = p.parse_args()
    name = args.name or f'r1/phase1/warmstart_{args.solver_profile or "current"}_{args.plant_mode or "mismatch"}'
    sw = configure_run(alat_mode=args.alat_mode, plant_mode=args.plant_mode,
                       warm_start_mode='shifted', solver_profile=args.solver_profile,
                       log_file=log_file_for(name))
    out = OUTPUT / name
    out.mkdir(parents=True, exist_ok=True)
    kwargs = controller_kwargs(mu_default=0.06, mu_bounds=MU_BOX_SCAN,
                               solver_profile=sw['solver_profile'])

    lap_shifted, snaps = drive(kwargs, args.mu, 'shifted')
    lap_canonical, _ = drive(kwargs, args.mu, 'canonical')
    print('[lap] shifted  ', lap_shifted, flush=True)
    print('[lap] canonical', lap_canonical, flush=True)

    on = [i for i, (o, *_rest) in enumerate(snaps) if o[0] > 0 and _rest[0] is not None]
    pick = [on[int(k)] for k in np.linspace(0, len(on) - 1, min(args.n_states, len(on)))]
    ctrls = {m: make_controller(**dict(kwargs, warm_start_mode='shifted', threads=1))
             for m in ('shifted', 'canonical', 'self')}
    rows = []
    for i in pick:
        obs, before, after, status = snaps[i]
        ob = torch.tensor(obs, dtype=torch.float32)[None]
        sol = {'shifted': one_solve(ctrls['shifted'], ob, args.mu, deepcopy(before)),
               'canonical': one_solve(ctrls['canonical'], ob, args.mu, None)}
        sol['self'] = one_solve(ctrls['self'], ob, args.mu, deepcopy(sol['shifted']['ctx']),
                                no_shift_flag=True)
        ref = sol['shifted']
        row = dict(step=i + 1, s=float(obs[0]), v=float(obs[3]), n=float(obs[1]),
                   deployed_status=status,
                   deployed_u0_reproduced=float(np.abs(ref['u0'] - np.asarray(after.iterate.u).reshape(-1, NU_MPCC_V2)[0, :2]).max()))
        for m, r in sol.items():
            row.update({f'{m}_u0_derD': float(r['u0'][0]), f'{m}_u0_derDelta': float(r['u0'][1]),
                        f'{m}_status': r['status'], f'{m}_kkt_stat': float(r['kkt'][0]),
                        f'{m}_kkt_eq': float(r['kkt'][1]), f'{m}_kkt_ineq': float(r['kkt'][2]),
                        f'{m}_kkt_comp': float(r['kkt'][3]), f'{m}_value': r['value'],
                        f'{m}_iters': r['iters'], f'{m}_time_s': r['time_s'],
                        f'{m}_active': r['active']['active_names'],
                        f'{m}_max_slack': max(r['active']['max_slack_lower'], r['active']['max_slack_upper'])})
            if m != 'shifted':
                row[f'{m}_du0_vs_shifted'] = float(np.abs(r['u0'] - ref['u0']).max())
                row[f'{m}_dplan_vs_shifted'] = float(np.abs(r['x_plan'] - ref['x_plan']).max())
                row[f'{m}_dvalue_vs_shifted'] = float(r['value'] - ref['value'])
                row[f'{m}_same_active_set'] = int(r['active']['active_names'] == ref['active']['active_names'])
        rows.append(row)
    save_csv(out / 'states.csv', rows)
    d = lambda m, k: np.array([r[f'{m}_{k}'] for r in rows])
    summary = dict(
        switches=sw, mu=args.mu, controller=kwargs, n_states=len(rows),
        u0_diff_threshold=U0_DIFF_THRESHOLD,
        lap_shifted=lap_shifted, lap_canonical=lap_canonical,
        lap_time_difference_s=(None if not (lap_shifted['lap_time_interp_s'] and lap_canonical['lap_time_interp_s'])
                               else lap_canonical['lap_time_interp_s'] - lap_shifted['lap_time_interp_s']),
        **{f'{m}_{stat}': val for m in ('canonical', 'self') for stat, val in dict(
            u0_differs_fraction=float((d(m, 'du0_vs_shifted') > U0_DIFF_THRESHOLD).mean()),
            u0_diff_median=float(np.median(d(m, 'du0_vs_shifted'))),
            u0_diff_max=float(d(m, 'du0_vs_shifted').max()),
            plan_diff_max=float(d(m, 'dplan_vs_shifted').max()),
            value_diff_median=float(np.median(d(m, 'dvalue_vs_shifted'))),
            same_active_set_fraction=float(d(m, 'same_active_set').mean())).items()},
        **{f'{m}_{stat}': val for m in ('shifted', 'canonical', 'self') for stat, val in dict(
            failure_fraction=float((d(m, 'status') != 0).mean()),
            median_time_s=float(np.median(d(m, 'time_s'))),
            median_iters=float(np.median(d(m, 'iters'))),
            max_kkt_stat=float(d(m, 'kkt_stat').max()),
            max_kkt_comp=float(d(m, 'kkt_comp').max())).items()},
        deployed_reproduced_max=float(max(r['deployed_u0_reproduced'] for r in rows)))
    c = summary['canonical_u0_differs_fraction']
    summary['decision'] = ('keep shifted: canonical gives the same first control'
                           if c <= 0.1 else 'warm start selects the branch: prefer canonical'
                           if summary['canonical_failure_fraction'] <= summary['shifted_failure_fraction'] + 0.05
                           else 'branch-selecting AND canonical fails more: consider context features')
    save_json(out / 'summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('controller', 'switches')}, indent=1))
    log(f'R1 warm-start 审计（{name}）',
        f"开关 {sw['plant_mode']}/{sw['solver_profile']}，μ={args.mu}，{len(rows)} 个状态。"
        f"canonical 与 shifted 首控差 >{U0_DIFF_THRESHOLD} 的比例 {100*c:.0f}%（中位 {summary['canonical_u0_diff_median']:.2e}），"
        f"self 的比例 {100*summary['self_u0_differs_fraction']:.0f}%；闭环圈时 shifted {lap_shifted['lap_time_interp_s']} vs "
        f"canonical {lap_canonical['lap_time_interp_s']}；中位求解时间 shifted {summary['shifted_median_time_s']:.3f} s / "
        f"canonical {summary['canonical_median_time_s']:.3f} s。判定：{summary['decision']}。\n\n产物：`{name}/`")


if __name__ == '__main__':
    main()
