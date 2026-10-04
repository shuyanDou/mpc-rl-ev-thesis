"""Does a trained critic rank mu correctly?  (actor-release gate, R1 section 6)

The actor only sees the critic through dQ/du * du/dmu, so the question is whether
Q(s, u(s, mu)) orders nearby mu the way the true return does. Two parts:

1. **Q-vs-mu curve** (no rollouts): for replay states, with the actor update's own warm start
   (stored ctx, no horizon shift), solve the MPC for each mu on MU_GRID and read
   min(Q1, Q2)(s, u(s, mu)).

2. **Monte Carlo ground truth** (``--mc N``): restore the plant to each of N replay states, take
   ONE step at a candidate mu, then continue to the end of the episode under

       fixed                      a constant mu (``--continue-mu``, default mu0)
       checkpoint-deterministic   the checkpoint actor's greedy mu(s)
       checkpoint-stochastic      the checkpoint actor, sampling mu (``--rollouts-per-state``)

   With ``--soft-return`` the return is the one the critic's Bellman target defines:

       G_soft = r_0 + sum_{k>=1} gamma^k ( r_k - alpha' log pi(mu_k | s_k) ),
       alpha' log pi = alpha * (log_prob + log_scale) * entropy_reward_bonus / entropy_norm

   (the trainer's z-coordinate entropy, alpha from the checkpoint). Rollout r of every candidate
   uses the same random seed (common random numbers), so candidate differences are not noise
   between rollouts.

   Candidates: LOCAL  mu0 - h, mu0, mu0 + h  (h = LOCAL_H) -- what the actor gradient sees,
               GLOBAL 0.03 vs 0.09                          -- the earlier, coarse diagnostic.
   A state is FLAT if the confidence interval of the return difference contains 0 (or, for a
   single deterministic rollout, if |dG| < FLAT_ABS); flat states carry no sign to agree with.

Version 1 of this script (2026-09-27, docs/07) used only the fixed continuation at mu = 0.05 and
the global pair; its conclusion (critic ranking uncorrelated with truth) is what this version is
built to re-test properly.

Gate numbers (R1, recorded by stage1_report.py): sign agreement of dQ vs dG on non-flat LOCAL
states, their correlation, and whether the critic's global preference leans to the lower bound
while the truth does not.

Run:  python probe_critic.py <run> [--step N] [--n 256] [--mc 30 --continuation checkpoint-stochastic
                                    --soft-return --rollouts-per-state 5]
"""
from common import *
from boundary import StratifiedReplayBuffer
from leap_c.torch.rl.sac import SacCritic
from leap_c.torch.nn.extractor import get_extractor_cls
from leap_c.torch.nn.mlp import MlpConfig
import argparse
import copy
import random

MU_GRID = (0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07, 0.08, 0.09)
CHUNK = 64
LOCAL_H = 0.002
GLOBAL_LOW, GLOBAL_HIGH = 0.03, 0.09
FLAT_ABS = 1e-3
T_95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def load_critic(run: Path, step: int | None):
    cfg = json.loads((run / 'run_config.json').read_text())
    env = make_env()
    m = cfg['trainer']['critic_mlp']
    critic = SacCritic(get_extractor_cls(cfg['trainer']['critic_extractor_name']), env.action_space,
                       env.observation_space,
                       MlpConfig(hidden_dims=tuple(m['hidden_dims']), activation=m['activation'],
                                 weight_init=m['weight_init'], batchnorm=m['batchnorm']),
                       cfg['trainer']['num_critics'])
    ck = run / 'ckpts'
    if step is None:
        step = max(int(p.name.split('_')[0]) for p in ck.glob('*_q.ckpt'))
    critic.load_state_dict(torch.load(ck / f'{step}_q.ckpt', weights_only=False))
    critic.eval()
    env.close()
    return critic, cfg, step


def min_q(critic, obs, u):
    return torch.min(torch.cat(critic(obs, u), dim=1), dim=1).values


def restore(obs0, meta):
    env = make_env()
    env.reset(seed=0)
    ue = env.unwrapped
    ue.x = np.asarray(obs0[:6], dtype=np.float64).copy()
    ue._step = int(meta['step_id']) - 1
    ue.x_trajectory = [ue.x.copy()]
    return env, ue._obs()


def one_return(obs0, ctx0, meta, mu_first, first_ctrl, critic, cont, pi, cont_ctrl, fallback,
               gamma, soft_coef, seed):
    """Discounted (soft) return of: one step at mu_first, then the continuation policy."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env, obs = restore(obs0, meta)
    fallback.reset()
    ob = torch.tensor(obs, dtype=torch.float32)[None]
    with torch.no_grad(), no_shift(first_ctrl):
        ctx, act = first_ctrl(ob, torch.tensor([[mu_first]], dtype=torch.float32),
                              ctx=copy.deepcopy(ctx0))
        q0 = float(min_q(critic, ob, act))
    u0 = act.numpy()[0].astype(np.float64)
    a_np, ctx, _ = fallback.resolve(obs, int(np.asarray(ctx.status).reshape(-1)[0]), u0, ctx,
                                    ctx_before=ctx0)
    obs, r, te, tr, _ = env.step(a_np)
    G = G_soft = float(r)
    disc, k = 1.0, 1
    while not (te or tr):
        disc *= gamma
        ob = torch.tensor(obs, dtype=torch.float32)[None]
        prev = ctx
        with torch.no_grad():
            if cont == 'fixed':
                ctx, act = cont_ctrl(ob, torch.tensor([[pi]], dtype=torch.float32), ctx=ctx)
                logp = 0.0
            else:
                res = pi(ob, ctx, deterministic=(cont == 'checkpoint-deterministic'))
                ctx, act = res.ctx, res.action
                logp = float(res.log_prob.reshape(-1)[0]) if res.log_prob is not None else 0.0
        a_np, ctx, _ = fallback.resolve(obs, int(np.asarray(ctx.status).reshape(-1)[0]),
                                        act.numpy()[0].astype(np.float64), ctx, ctx_before=prev)
        obs, r, te, tr, _ = env.step(a_np)
        G += disc * float(r)
        G_soft += disc * (float(r) - soft_coef(logp))
        k += 1
    env.close()
    return dict(G=G, G_soft=G_soft, q=q0, u0=u0, steps=k)


def monte_carlo(sample, critic, kwargs, cfg, run, step, args, mu0) -> dict:
    gamma = float(cfg['trainer']['gamma'])
    first_ctrl = make_controller(**kwargs)
    fallback = Fallback(kwargs, make_env().unwrapped.cfg)
    pi, cont_ctrl, soft = None, None, lambda logp: 0.0
    if args.continuation == 'fixed':
        cont_ctrl = make_controller(**kwargs)
        pi = float(args.continue_mu if args.continue_mu is not None else mu0)
    else:
        from evaluate import load_actor
        pi = load_actor(run, step)[0]
    if args.soft_return:
        if args.continuation != 'checkpoint-stochastic':
            raise SystemExit('--soft-return is defined for the stochastic continuation only')
        alpha = float(torch.exp(torch.as_tensor(
            torch.load(run / 'ckpts' / f'{step}_log_alpha.ckpt', weights_only=False))).reshape(-1)[0])
        e = cfg['entropy']
        coef = alpha * float(cfg['trainer'].get('entropy_reward_bonus', True)) / float(e['entropy_norm'])
        soft = lambda logp: coef * (logp + float(e['log_scale']))
    R = int(args.rollouts_per_state)
    cands = {'low': GLOBAL_LOW, 'minus': mu0 - LOCAL_H, 'mid': mu0, 'plus': mu0 + LOCAL_H,
             'high': GLOBAL_HIGH}
    key = 'G_soft' if args.soft_return else 'G'
    rows = []
    for j, d in enumerate(sample[:args.mc]):
        res = {c: [one_return(d[0], d[6], d[7], m, first_ctrl, critic, args.continuation, pi,
                              cont_ctrl, fallback, gamma, soft, seed=args.seed * 100_000 + 1000 * j + r)
                   for r in range(R)] for c, m in cands.items()}
        row = dict(s=float(d[0][0]), v=float(d[0][3]), mu0=mu0)
        for c in cands:
            row[f'Q_{c}'] = res[c][0]['q']
            row[f'G_{c}_mean'] = float(np.mean([x[key] for x in res[c]]))
        for c in ('minus', 'mid', 'plus'):
            row[f'u0_{c}'] = res[c][0]['u0'].tolist()
        row['du_local'] = float(np.linalg.norm(res['plus'][0]['u0'] - res['minus'][0]['u0']))
        for tag, (a, b) in dict(local=('plus', 'minus'), global_=('low', 'high')).items():
            diffs = np.array([x[key] - y[key] for x, y in zip(res[a], res[b])])
            dq = row[f'Q_{a}'] - row[f'Q_{b}']
            m = float(diffs.mean())
            half = (T_95.get(R - 1, 1.96) * float(diffs.std(ddof=1)) / np.sqrt(R)) if R > 1 else 0.0
            flat = (abs(m) < FLAT_ABS) if R == 1 else (m - half <= 0.0 <= m + half)
            row.update({f'dQ_{tag}': dq, f'dG_{tag}': m, f'dG_{tag}_ci': half, f'flat_{tag}': int(flat),
                        f'agree_{tag}': (None if flat else int(np.sign(dq) == np.sign(m)))})
        rows.append(row)
        print(f"  state {j}: s={row['s']:.2f} local dQ={row['dQ_local']:+.4f} dG={row['dG_local']:+.4f}"
              f"+-{row['dG_local_ci']:.4f}{' flat' if row['flat_local'] else ''} | global dQ={row['dQ_global_']:+.3f}"
              f" dG={row['dG_global_']:+.3f}", flush=True)

    def gate(tag):
        nf = [r for r in rows if not r[f'flat_{tag}']]
        dq = np.array([r[f'dQ_{tag}'] for r in nf]); dg = np.array([r[f'dG_{tag}'] for r in nf])
        return dict(states=len(rows), non_flat=len(nf),
                    sign_agreement=float(np.mean([r[f'agree_{tag}'] for r in nf])) if nf else None,
                    corr=(float(np.corrcoef(dq, dg)[0, 1]) if len(nf) > 2 and dq.std() > 0 and dg.std() > 0
                          else None),
                    critic_prefers_first=float(np.mean(np.array([r[f'dQ_{tag}'] for r in rows]) > 0)),
                    truth_prefers_first_non_flat=float(np.mean(dg > 0)) if nf else None)
    return dict(rows=rows, continuation=args.continuation, soft_return=bool(args.soft_return),
                rollouts_per_state=R, local_h=LOCAL_H, mu0=mu0, candidates=cands,
                local=gate('local'), global_=gate('global_'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--step', type=int, default=None)
    p.add_argument('--n', type=int, default=256)
    p.add_argument('--source', default='online', choices=['online', 'prefill', 'all'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mc', type=int, default=0)
    p.add_argument('--continuation', default='fixed',
                   choices=['fixed', 'checkpoint-deterministic', 'checkpoint-stochastic'])
    p.add_argument('--continue-mu', type=float, default=None)
    p.add_argument('--soft-return', action='store_true')
    p.add_argument('--rollouts-per-state', type=int, default=1)
    p.add_argument('--mu0', type=float, default=None,
                   help='centre of the local comparison; default: mean greedy mu of the checkpoint '
                        'actor over the sampled states')
    p.add_argument('--tag', default='')
    args = p.parse_args()
    run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
    critic, cfg, step = load_critic(run, args.step)
    from evaluate import apply_run_switches, load_actor
    sw = apply_run_switches(cfg)
    configure_run(log_file=log_file_for(str(run.relative_to(OUTPUT))))
    kwargs = dict(cfg['controller'])
    kwargs['mu_bounds'] = (min(MU_GRID), max(max(MU_GRID), kwargs['mu_bounds'][1]))
    controller = make_controller(**kwargs)
    buf = StratifiedReplayBuffer(200_000, torch.device('cpu'), torch.float32,
                                 controller.collate_fn_map)
    buf.load_state_dict(torch.load(run / 'ckpts' / 'last_buffer.ckpt', weights_only=False))
    online = lambda d: float(d[7]['episode_id']) >= 100_000
    pool = [d for d in buf.buffer if args.source == 'all' or (args.source == 'online') == online(d)]
    random.seed(args.seed)
    sample = random.sample(pool, min(args.n, len(pool)))
    chunks = [buf.collate(sample[i:i + CHUNK]) for i in range(0, len(sample), CHUNK)]
    o = torch.cat([c[0] for c in chunks])
    phase = classify_phases([{f'x{i}': float(v) for i, v in enumerate(x)} for x in o.numpy()])
    if args.mu0 is not None:
        mu0 = float(args.mu0)
    else:
        pi = load_actor(run, step)[0]
        with torch.no_grad():
            mu0 = float(pi(o, deterministic=True, only_param=True).param.mean())

    q_rows, ok_rows = [], []
    for mu in MU_GRID:
        qs, oks = [], []
        for ob, _, _, _, _, _, ctx, _ in chunks:
            with no_shift(controller), torch.no_grad():
                c, u = controller(ob, torch.full((len(ob), 1), float(mu)), ctx=ctx)
                qs.append(min_q(critic, ob, u).numpy())
            oks.append(np.asarray(c.status).reshape(-1) == 0)
        q_rows.append(np.concatenate(qs)); ok_rows.append(np.concatenate(oks))
        print(f'  mu={mu:.3f}: mean Q {q_rows[-1].mean():9.3f}   solver ok {ok_rows[-1].mean():.3f}', flush=True)
    Q, OK = np.array(q_rows), np.array(ok_rows).all(axis=0)
    best = np.array(MU_GRID)[np.argmax(Q, axis=0)]
    groups = {'all': OK, **{ph: OK & (phase == ph) for ph in PHASE_NAMES}}
    out = dict(run=run.name, step=step, source=args.source, n=int(len(o)), usable=int(OK.sum()),
               switches=sw, mu_grid=list(MU_GRID), mu0=mu0, groups={})
    ref = int(np.argmin(np.abs(np.array(MU_GRID) - mu0)))
    for name, sel in groups.items():
        if sel.any():
            out['groups'][name] = dict(
                n=int(sel.sum()),
                mean_dQ_vs_mu0={f'{m:.3f}': float((Q[i] - Q[ref])[sel].mean()) for i, m in enumerate(MU_GRID)},
                argmax_mu_histogram={f'{m:.3f}': int((best[sel] == m).sum()) for m in MU_GRID},
                fraction_argmax_at_lower_bound=float((best[sel] == MU_GRID[0]).mean()),
                fraction_argmax_at_upper_bound=float((best[sel] == MU_GRID[-1]).mean()))
    if args.mc:
        out['monte_carlo'] = monte_carlo(sample, critic, kwargs, cfg, run, step, args, mu0)
        mc = out['monte_carlo']
        print(f"[mc] local: {json.dumps(mc['local'])}\n[mc] global: {json.dumps(mc['global_'])}", flush=True)
    tag = f"_{args.tag}" if args.tag else ''
    dest = run / f'probe_critic_{step}_{args.source}{tag}.json'
    save_json(dest, out)
    print(json.dumps(out['groups']['all'], indent=1))
    print('->', dest)
    if args.mc:
        mc = out['monte_carlo']
        log(f'R1 critic 排序探针（{run.name} @ {step}{tag}）',
            f"continuation={mc['continuation']}，soft={mc['soft_return']}，每状态 {mc['rollouts_per_state']} 次 rollout，μ0={mu0:.4f}。"
            f"局部 ±{LOCAL_H}：非 flat {mc['local']['non_flat']}/{mc['local']['states']}，符号一致 {mc['local']['sign_agreement']}，"
            f"相关 {mc['local']['corr']}。全局 0.03 vs 0.09：critic 偏好低 μ {mc['global_']['critic_prefers_first']}，"
            f"真值（非 flat）{mc['global_']['truth_prefers_first_non_flat']}。argmax 在下界的状态比例 "
            f"{out['groups']['all']['fraction_argmax_at_lower_bound']:.2f}。\n\n产物：`{dest.relative_to(OUTPUT)}`")


if __name__ == '__main__':
    main()
