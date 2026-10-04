"""R1: verify the gradient the actor is ACTUALLY trained on, end to end.

The actor update uses   dL_Q/dmu = -(dQ/du)(du/dmu),   L_Q(mu) = -min(Q1, Q2)(s, u_MPC(s, mu)).
The layer-1 benchmark (test_diff_mpc_scalar_qp.py) checks du/dmu on a toy; audit.py checks
du/dmu on the real MPCC. Neither checks the product the optimiser sees, and a correct du/dmu
multiplied by a critic whose dQ/du is wrong still trains the actor the wrong way. This checks the
product directly against central differences of L_Q itself, with the critic FIXED.

States and warm starts are exactly the actor update's: replay transitions, their stored ctx,
no horizon shift. For each state (batched, one independent solver per side):

    analytic   autograd of L_Q through the differentiable MPC (what pi_loss.backward() gets)
    fd(h)      (L_Q(mu+h) - L_Q(mu-h)) / 2h,  h in H_LIST
    factors    |dQ/du| and du/dmu, so a disagreement can be attributed to the critic or the MPC

A state is 'smooth' if the FDs at all h agree with each other (same rule as audit_policy.py),
'jump' if they differ by more than 10x; only smooth states are graded, by sign agreement and
relative error against the FD at the largest h.

Run:  python audit_actor_chain.py <run> [--step N] [--mu 0.06 | --mu actor] [--n 128]
"""
from common import *
from boundary import StratifiedReplayBuffer
from probe_critic import load_critic
from copy import deepcopy
import argparse
import random
import sys

H_LIST = (1e-4, 3e-4, 1e-3)
CHUNK = 64


def loss_q(controller, critic, obs, mu, ctx):
    with no_shift(controller):
        c, u = controller(obs, mu, ctx=ctx)
    q = torch.min(torch.cat(critic(obs, u), dim=1), dim=1).values
    return -q, u, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--step', type=int, default=None)
    p.add_argument('--mu', default='0.06', help="a number, or 'actor' for the checkpoint actor's mu(s)")
    p.add_argument('--n', type=int, default=128)
    p.add_argument('--source', default='online', choices=['online', 'prefill', 'all'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gate', action='store_true',
                   help='exit non-zero unless the full analytic-chain release criteria pass')
    p.add_argument('--min-smooth', type=int, default=32)
    p.add_argument('--min-smooth-fraction', type=float, default=.50)
    p.add_argument('--min-sign-agreement', type=float, default=.95)
    p.add_argument('--max-median-rel-err', type=float, default=.25)
    p.add_argument('--min-corr', type=float, default=.90)
    p.add_argument('--max-factor-product-rel-err', type=float, default=1e-4)
    args = p.parse_args()
    candidate = Path(args.run)
    run = (candidate if candidate.is_dir() else OUTPUT / args.run).resolve()
    critic, cfg, step = load_critic(run, args.step)
    from evaluate import apply_run_switches, load_actor
    sw = apply_run_switches(cfg)
    configure_run(log_file=log_file_for(str(run.relative_to(OUTPUT))))
    kwargs = dict(cfg['controller'])
    kwargs['mu_bounds'] = tuple(kwargs['mu_bounds'])
    ctrl = {k: make_controller(**kwargs) for k in ('analytic', 'plus', 'minus')}
    buf = StratifiedReplayBuffer(200_000, torch.device('cpu'), torch.float32,
                                 ctrl['analytic'].collate_fn_map)
    buf.load_state_dict(torch.load(run / 'ckpts' / 'last_buffer.ckpt', weights_only=False))
    online = lambda d: float(d[7]['episode_id']) >= 100_000
    pool = [d for d in buf.buffer if args.source == 'all' or (args.source == 'online') == online(d)]
    random.seed(args.seed)
    sample = random.sample(pool, min(args.n, len(pool)))
    pi = load_actor(run, step)[0] if args.mu == 'actor' else None

    rows = []
    for i in range(0, len(sample), CHUNK):
        o, a, r, o2, dfv, kind, ctx, meta = buf.collate(sample[i:i + CHUNK])
        if pi is not None:
            with torch.no_grad():
                mu0 = pi(o, deterministic=True, only_param=True).param.detach()
        else:
            mu0 = torch.full((len(o), 1), float(args.mu))
        mu = mu0.clone().requires_grad_(True)
        L, u, c = loss_q(ctrl['analytic'], critic, o, mu, deepcopy(ctx))
        ok = np.asarray(c.status).reshape(-1) == 0
        L.sum().backward()
        g_chain = mu.grad.detach().numpy().reshape(-1)
        # factors: dQ/du at the solution, and du/dmu from the backward solver
        u_leaf = u.detach().clone().requires_grad_(True)
        q_leaf = torch.min(torch.cat(critic(o, u_leaf), dim=1), dim=1).values
        q_leaf.sum().backward()
        dq_du = u_leaf.grad.detach().numpy()
        du_dmu = np.asarray(ctrl['analytic'].jacobian_action_param(ctx=c))[:, :2, 0]
        fd = {}
        with torch.no_grad():
            for h in H_LIST:
                Lp, _, cp = loss_q(ctrl['plus'], critic, o, mu0 + h, deepcopy(ctx))
                Lm, _, cm = loss_q(ctrl['minus'], critic, o, mu0 - h, deepcopy(ctx))
                okp = (np.asarray(cp.status).reshape(-1) == 0) & (np.asarray(cm.status).reshape(-1) == 0)
                fd[h] = ((Lp - Lm).numpy() / (2 * h), okp)
        for j in range(len(o)):
            f = [fd[h][0][j] for h in H_LIST]
            fd_ok = all(fd[h][1][j] for h in H_LIST) and ok[j]
            big = max(abs(x) for x in f)
            small = max(min(abs(x) for x in f), 1e-12)
            consistent = all(np.sign(x) == np.sign(y) and abs(x - y) <= 0.5 * max(abs(x), abs(y), 1e-12)
                             for x, y in zip(f, f[1:]))
            cls = ('solver_failure' if not fd_ok else 'smooth' if consistent
                   else 'jump' if big / small > 10 else 'mixed')
            ref = f[-1]
            rows.append(dict(
                s=float(o[j, 0]), v=float(o[j, 3]), mu=float(mu0[j, 0]), cls=cls,
                analytic=float(g_chain[j]), **{f'fd_{h:g}': float(x) for h, x in zip(H_LIST, f)},
                sign_agree=int(np.sign(g_chain[j]) == np.sign(ref)) if cls == 'smooth' else None,
                rel_err=float(abs(g_chain[j] - ref) / max(abs(ref), 1e-12)) if cls == 'smooth' else None,
                dq_du_norm=float(np.linalg.norm(dq_du[j])), du_dmu_norm=float(np.linalg.norm(du_dmu[j])),
                # the product of the factors must equal the analytic chain (wiring check)
                factor_product=float(-np.dot(dq_du[j], du_dmu[j]))))
        print(f'  {len(rows)} states', flush=True)

    out = run / f'audit_actor_chain_{step}_mu{args.mu}'
    out.mkdir(exist_ok=True)
    save_csv(out / 'rows.csv', rows)
    sm = [x for x in rows if x['cls'] == 'smooth']
    an = np.array([x['analytic'] for x in sm]); fd_ref = np.array([x[f'fd_{H_LIST[-1]:g}'] for x in sm])
    fp = np.array([x['factor_product'] for x in rows]); an_all = np.array([x['analytic'] for x in rows])
    smooth_fraction = len(sm) / max(len(rows), 1)
    factor_error = float(np.max(np.abs(fp - an_all)) /
                         max(np.max(np.abs(an_all)), 1e-12))
    sign_agreement = float(np.mean([x['sign_agree'] for x in sm])) if sm else None
    median_rel_err = float(np.median([x['rel_err'] for x in sm])) if sm else None
    corr = (float(np.corrcoef(an, fd_ref)[0, 1])
            if len(sm) > 2 and an.std() > 0 and fd_ref.std() > 0 else None)
    criteria = dict(
        min_smooth=args.min_smooth,
        min_smooth_fraction=args.min_smooth_fraction,
        min_sign_agreement=args.min_sign_agreement,
        max_median_rel_err=args.max_median_rel_err,
        min_corr=args.min_corr,
        max_factor_product_rel_err=args.max_factor_product_rel_err,
    )
    gate_passed = bool(
        len(sm) >= args.min_smooth
        and smooth_fraction >= args.min_smooth_fraction
        and sign_agreement is not None and sign_agreement >= args.min_sign_agreement
        and median_rel_err is not None and median_rel_err <= args.max_median_rel_err
        and corr is not None and corr >= args.min_corr
        and factor_error <= args.max_factor_product_rel_err
    )
    verdict = dict(
        run=run.name, step=step, mu=args.mu, states=len(rows), switches=sw,
        classes={c: sum(1 for x in rows if x['cls'] == c) for c in sorted({x['cls'] for x in rows})},
        smooth_fraction=smooth_fraction,
        smooth_sign_agreement=sign_agreement,
        smooth_median_rel_err=median_rel_err,
        smooth_corr=corr,
        smooth_analytic_says_raise_mu=float(np.mean(an < 0)) if sm else None,
        smooth_fd_says_raise_mu=float(np.mean(fd_ref < 0)) if sm else None,
        factor_product_matches_chain=factor_error,
        release_gate_criteria=criteria,
        release_gate_passed=gate_passed,
        h_list=list(H_LIST))
    save_json(out / 'verdict.json', verdict)
    print(json.dumps(verdict, indent=1))
    log(f'R1 actor 链式梯度审计（{run.name} @ {step}, μ={args.mu}）',
        f"{len(rows)} 个 replay 状态，critic 固定。分类 {verdict['classes']}；光滑状态上解析 dL/dμ 与 L_Q 有限差分符号一致 "
        f"{verdict['smooth_sign_agreement']}，中位相对误差 {verdict['smooth_median_rel_err']}，相关 {verdict['smooth_corr']}。"
        f"解析梯度要求升 μ 的比例 {verdict['smooth_analytic_says_raise_mu']}，差分 {verdict['smooth_fd_says_raise_mu']}。\n\n产物：`{out.relative_to(OUTPUT)}/`")
    if args.gate and not gate_passed:
        print('ACTOR RELEASE GATE: FAIL', file=sys.stderr)
        raise SystemExit(2)
    if args.gate:
        print('ACTOR RELEASE GATE: PASS')


if __name__ == '__main__':
    main()
