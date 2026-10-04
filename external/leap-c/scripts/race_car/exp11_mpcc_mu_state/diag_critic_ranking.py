"""Why does the critic rank adjacent mu against the Monte Carlo truth?  (R1 phase 2, diagnosis)

Reuses the gate probe's Monte Carlo truth (probe_critic_<step>_online_gate.json) on the SAME 30
states (same seed, same sampling) -- no new rollouts -- and asks four questions:

1. twin-min pessimism: does Q1, Q2, their mean, the target critic or min(Q1, Q2) agree better
   with the truth?  If only the min is wrong, the clipped double-Q penalty is the cause.
2. disagreement vs mu: does |Q1 - Q2| grow with mu?  A growing disagreement makes min(Q1, Q2)
   penalise larger mu systematically.
3. resolution: the critic's own TD error (RMSE on the training batches) against the size of the
   differences it is asked to rank (|dQ|, |dG| for mu0 +- h and for 0.03 vs 0.09).
4. excitation: the action differences in the critic's INPUT coordinates (min-max scaled by the
   env action space), next to the spread of actions the critic was trained on.

Run:  python diag_critic_ranking.py r1/p2_critic_only
"""
from common import *
from boundary import StratifiedReplayBuffer
from probe_critic import load_critic, CHUNK
import argparse
import csv
import random


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--probe', default=None)
    args = p.parse_args()
    run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
    critic, cfg, step = load_critic(run, None)
    probe_path = Path(args.probe) if args.probe else run / f'probe_critic_{step}_online_gate.json'
    probe = json.loads(probe_path.read_text())
    mc = probe['monte_carlo']
    mu0, h = mc['mu0'], mc['local_h']
    from evaluate import apply_run_switches
    apply_run_switches(cfg)
    kwargs = dict(cfg['controller'])
    kwargs['mu_bounds'] = (0.03, max(0.09, kwargs['mu_bounds'][1]))
    controller = make_controller(**kwargs)
    buf = StratifiedReplayBuffer(200_000, torch.device('cpu'), torch.float32, controller.collate_fn_map)
    buf.load_state_dict(torch.load(run / 'ckpts' / 'last_buffer.ckpt', weights_only=False))
    # identical sampling to probe_critic.py (seed 0, online pool, first `mc` states)
    pool = [d for d in buf.buffer if float(d[7]['episode_id']) >= 100_000]
    random.seed(probe.get('seed', 0))
    sample = random.sample(pool, min(probe['n'], len(pool)))
    states = sample[:len(mc['rows'])]
    assert all(abs(float(d[0][0]) - r['s']) < 1e-6 for d, r in zip(states, mc['rows'])), 'sample mismatch'

    target = load_critic(run, None)[0]
    target.load_state_dict(torch.load(run / 'ckpts' / f'{step}_q_target.ckpt', weights_only=False))
    env = make_env()
    lo = torch.as_tensor(env.action_space.low); hi = torch.as_tensor(env.action_space.high)
    mus = {'low': 0.03, 'minus': mu0 - h, 'plus': mu0 + h, 'high': 0.09}
    o, a, r, o2, dfv, kind, ctx, meta = buf.collate(states)
    vals = {}
    for key, mu in mus.items():
        with no_shift(controller), torch.no_grad():
            c, u = controller(o, torch.full((len(o), 1), float(mu)), ctx=ctx)
            q1, q2 = [x.reshape(-1).numpy() for x in critic(o, u)]
            t1, t2 = [x.reshape(-1).numpy() for x in target(o, u)]
        vals[key] = dict(q1=q1, q2=q2, mean=(q1 + q2) / 2, min=np.minimum(q1, q2),
                         target_min=np.minimum(t1, t2), u=u.numpy(),
                         u_scaled=((u - lo) / (hi - lo) * 2 - 1).numpy())
    rows = mc['rows']
    out = dict(run=run.name, step=step, mu0=mu0, h=h, states=len(rows),
               action_space=dict(low=env.action_space.low.tolist(), high=env.action_space.high.tolist()))
    for tag, (a_, b_) in dict(local=('plus', 'minus'), global_=('high', 'low')).items():
        dg = np.array([x[f'dG_{tag}'] for x in rows])
        # probe convention: local = plus - minus, global = low - high; flip global to high - low
        if tag == 'global_':
            dg = -dg
        nonflat = np.array([not x[f'flat_{tag}'] for x in rows])
        res = {}
        for variant in ('q1', 'q2', 'mean', 'min', 'target_min'):
            dq = vals[a_][variant] - vals[b_][variant]
            res[variant] = dict(
                sign_agreement=float(np.mean(np.sign(dq[nonflat]) == np.sign(dg[nonflat]))) if nonflat.any() else None,
                corr=float(np.corrcoef(dq[nonflat], dg[nonflat])[0, 1]) if nonflat.sum() > 2 else None,
                prefers_higher_mu=float(np.mean(dq > 0)))
        res['truth_prefers_higher_mu_non_flat'] = float(np.mean(dg[nonflat] > 0)) if nonflat.any() else None
        res['median_abs_dG_non_flat'] = float(np.median(np.abs(dg[nonflat]))) if nonflat.any() else None
        res['median_abs_dQ_min'] = float(np.median(np.abs(vals[a_]['min'] - vals[b_]['min'])))
        res['median_abs_du_scaled'] = float(np.median(np.linalg.norm(vals[a_]['u_scaled'] - vals[b_]['u_scaled'], axis=1)))
        res['median_abs_du_physical'] = float(np.median(np.linalg.norm(vals[a_]['u'] - vals[b_]['u'], axis=1)))
        out[tag] = res
    # 2. disagreement as a function of mu
    out['disagreement_abs_q1_minus_q2'] = {k: float(np.mean(np.abs(v['q1'] - v['q2']))) for k, v in vals.items()}
    out['pessimism_mean_minus_min'] = {k: float(np.mean(v['mean'] - v['min'])) for k, v in vals.items()}
    # 3. resolution: TD error RMSE of the critic over its last 10% of updates
    g = list(csv.DictReader((run / 'gradient_log.csv').open()))
    loss = np.array([float(x['critic_loss_nonterminal']) for x in g if x['critic_loss_nonterminal'] not in ('', 'nan')])
    out['critic_td_rmse_last10pct'] = float(np.sqrt(np.mean(loss[-max(1, len(loss) // 10):])))
    # 4. excitation: the spread of executed actions in the replay, in the critic's coordinates
    acts = np.array([np.asarray(d[1], dtype=float) for d in pool])
    sc = (acts - env.action_space.low) / (env.action_space.high - env.action_space.low) * 2 - 1
    out['replay_action_scaled_std'] = sc.std(axis=0).tolist()
    out['replay_action_physical_std'] = acts.std(axis=0).tolist()
    out['replay_action_physical_range'] = [acts.min(axis=0).tolist(), acts.max(axis=0).tolist()]
    dest = run / 'diag_critic_ranking.json'
    save_json(dest, out)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
