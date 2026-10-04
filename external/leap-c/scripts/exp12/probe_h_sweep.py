"""Is mu's effect on the FIRST physical action too weak for the critic to rank?  (R1 phase 2, h-sweep)

The gate probe (probe_critic.py) found the critic ranks mu0 +- 0.002 against the Monte Carlo truth
(sign agreement 23%, corr -0.98).  Two explanations compete:

  (a) the channel mu -> u0 is so weak that the local return difference is below the critic's
      fitting error (then a larger step h should fix the ranking), or
  (b) the critic's action slope is wrong / under-trained (then it stays wrong at any h).

Protocol (Shuyan, 2026-09-28):

  1. freeze everything: p2_critic_only checkpoint, actor / critic / alpha only evaluated
     (``torch.no_grad``, eval mode, no optimizer is ever built);
  2. the SAME 100 online-replay states for every h (probe_critic's sampling, seed 0: the first
     30 are the gate probe's 30 states, which makes the run a reproducibility check of the gate);
  3. for h in H_LIST force mu0 - h and mu0 + h (mu0 = 0.06) on the FIRST step only, continue with
     the frozen checkpoint actor;
  4. per state record ||du|| = ||u+ - u-||, dG = G+ - G-, dQ = Q(s, u+) - Q(s, u-),
     agree = sign(dG) == sign(dQ);
  5. aggregate per h (``--aggregate``).

Two continuations (``--continuation``):
  checkpoint-stochastic  the critic's own target: soft return (trainer's z-coordinate entropy,
                         alpha from the checkpoint), R rollouts per candidate with common random
                         numbers (seed = seed*100000 + 1000*j + r, identical to probe_critic.py);
                         dG is "clear" when its 95% t-interval excludes 0.
  checkpoint-deterministic  the greedy frozen actor (mu = 0.06 everywhere), one noise-free
                         rollout: the pure physical effect of the first action.

The frozen actor's output layer is zeroed (anchor init, never updated), so its mean and log-std
do not depend on the state: with common random numbers both candidates of a pair see the SAME mu
sequence after step 0.  This is checked and recorded, not assumed.

Run (shardable, resumable: one JSON line per finished state):
  python probe_h_sweep.py r1/p2_critic_only --continuation checkpoint-stochastic --soft-return \
      --rollouts 5 --shard 0/2
  python probe_h_sweep.py r1/p2_critic_only --aggregate
"""
from common import *
from boundary import StratifiedReplayBuffer
from probe_critic import load_critic, restore, T_95
import argparse
import time
import copy
import hashlib
import random

H_LIST = (0.002, 0.005, 0.010, 0.020, 0.030)
MU0 = 0.06
GATE_N = 256          # probe_critic's default --n; we take the first N_STATES of the same draw
N_STATES = 100
CSV_COLS = ('du', 'du_scaled', 'dG', 'dG_ci', 'flat', 'dQ', 'agree', 'n_flip', 'dG_cont', 'dG_cont_ci',
            'dG_flip', 'dr0', 'dx1', 'end_differs')
FLAT_ABS = 1e-3       # deterministic continuation: |dG| below this is "flat" (probe_critic's rule)


def candidates(mu0=MU0):
    return sorted({round(mu0 + s * h, 6) for h in H_LIST for s in (-1, 1)})


def sha(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def sample_states(run: Path, seed: int, controller):
    """probe_critic.py's draw (online pool, random.sample(pool, 256) with ``seed``), first 100."""
    buf = StratifiedReplayBuffer(200_000, torch.device('cpu'), torch.float32, controller.collate_fn_map)
    buf.load_state_dict(torch.load(run / 'ckpts' / 'last_buffer.ckpt', weights_only=False))
    pool = [d for d in buf.buffer if float(d[7]['episode_id']) >= 100_000]
    random.seed(seed)
    sample = random.sample(pool, min(GATE_N, len(pool)))
    return sample[:N_STATES], len(pool)


def rollout(obs0, ctx0, meta, mu_first, first_ctrl, critic, cont, pi, fallback, gamma, soft_coef, seed):
    """probe_critic.one_return plus the first-step details (status, fallback, r0, x1) and the end type."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env, obs = restore(obs0, meta)
    fallback.reset()
    ob = torch.tensor(obs, dtype=torch.float32)[None]
    with torch.no_grad(), no_shift(first_ctrl):
        ctx, act = first_ctrl(ob, torch.tensor([[mu_first]], dtype=torch.float32), ctx=copy.deepcopy(ctx0))
        q1, q2 = [float(x.reshape(-1)[0]) for x in critic(ob, act)]
    status0 = int(np.asarray(ctx.status).reshape(-1)[0])
    u0 = act.numpy()[0].astype(np.float64)
    a_np, ctx, rec = fallback.resolve(obs, status0, u0, ctx, ctx_before=ctx0)
    obs, r, te, tr, info = env.step(a_np)
    r0, x1 = float(r), np.asarray(obs[:6], dtype=float).copy()
    G = G_soft = float(r)
    disc, k = 1.0, 1
    while not (te or tr):
        disc *= gamma
        ob = torch.tensor(obs, dtype=torch.float32)[None]
        prev = ctx
        with torch.no_grad():
            res = pi(ob, ctx, deterministic=(cont == 'checkpoint-deterministic'))
        ctx, act = res.ctx, res.action
        logp = float(res.log_prob.reshape(-1)[0]) if res.log_prob is not None else 0.0
        a_np, ctx, _ = fallback.resolve(obs, int(np.asarray(ctx.status).reshape(-1)[0]),
                                        act.numpy()[0].astype(np.float64), ctx, ctx_before=prev)
        obs, r, te, tr, info = env.step(a_np)
        G += disc * float(r)
        G_soft += disc * (float(r) - soft_coef(logp))
        k += 1
    end = 'lap' if te else ('off_track' if info['task']['violation'] else 'timeout')
    env.close()
    return dict(G=G, G_soft=G_soft, q1=q1, q2=q2, q=min(q1, q2), u0=u0.tolist(),
                executed_u0=np.asarray(a_np, dtype=float).tolist(), status0=status0,
                fallback0=int(rec['fallback_used']), r0=r0, x1=x1.tolist(), steps=k, end=end)


def frozen_report(run, step, pi, critic, obs) -> dict:
    """What 'frozen' means here, verified: weights identical across checkpoints, actor state-free."""
    ck = run / 'ckpts'
    steps = sorted(int(p.name.split('_')[0]) for p in ck.glob('*_pi.ckpt'))
    pi_sha = {s: sha(torch.load(ck / f'{s}_pi.ckpt', weights_only=False)) for s in steps}
    alpha = {s: float(torch.exp(torch.as_tensor(torch.load(ck / f'{s}_log_alpha.ckpt', weights_only=False))).reshape(-1)[0])
             for s in steps}
    with torch.no_grad():
        mean, log_std = pi.mlp(pi.extractor(obs))[:2]
        det = pi(obs, deterministic=True, only_param=True).param.reshape(-1).numpy()
    return dict(step=step, checkpoints=steps, actor_sha_per_ckpt=pi_sha,
                actor_identical_across_ckpts=len(set(pi_sha.values())) == 1,
                alpha_per_ckpt=alpha, alpha_identical_across_ckpts=len(set(alpha.values())) == 1,
                critic_sha=sha(critic.state_dict()),
                actor_mlp_mean_range=[float(mean.min()), float(mean.max())],
                actor_mlp_log_std_range=[float(log_std.min()), float(log_std.max())],
                actor_deterministic_mu_range=[float(det.min()), float(det.max())],
                actor_state_independent=bool(float(mean.max() - mean.min()) == 0.0
                                             and float(log_std.max() - log_std.min()) == 0.0))


def run_shard(args, run):
    critic, cfg, step = load_critic(run, args.step)
    from evaluate import apply_run_switches, load_actor
    sw = apply_run_switches(cfg)
    kwargs = dict(cfg['controller'])
    kwargs['mu_bounds'] = (0.03, max(0.09, kwargs['mu_bounds'][1]))
    first_ctrl = make_controller(**kwargs)
    states, pool_n = sample_states(run, args.seed, first_ctrl)
    pi = load_actor(run, step)[0]
    fallback = Fallback(kwargs, make_env().unwrapped.cfg)
    gamma = float(cfg['trainer']['gamma'])
    soft = lambda logp: 0.0
    alpha = float(torch.exp(torch.as_tensor(
        torch.load(run / 'ckpts' / f'{step}_log_alpha.ckpt', weights_only=False))).reshape(-1)[0])
    if args.soft_return:
        e = cfg['entropy']
        coef = alpha * float(cfg['trainer'].get('entropy_reward_bonus', True)) / float(e['entropy_norm'])
        soft = lambda logp: coef * (logp + float(e['log_scale']))
    R = 1 if args.continuation == 'checkpoint-deterministic' else int(args.rollouts)
    out_dir = Path(args.out_dir) if args.out_dir else run / 'h_sweep'
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{'stoch' if R > 1 else 'det'}"
    i, n = (int(x) for x in args.shard.split('/'))
    k, m = (int(x) for x in args.sub.split('/'))
    dest = out_dir / (f'{tag}_shard{i}of{n}.jsonl' if m == 1 else f'{tag}_shard{i}of{n}_sub{k}of{m}.jsonl')
    # finished states of this continuation in ANY shard file (a shard can be re-split with --sub)
    done = {json.loads(l)['j'] for p_ in out_dir.glob(f'{tag}_shard*.jsonl') for l in p_.open()}
    mine = [j for j in range(len(states)) if j % n == i]
    meta_path = out_dir / f'{tag}_meta.json'
    if not meta_path.is_file():
        o = torch.stack([torch.as_tensor(np.asarray(d[0], dtype=np.float32)) for d in states])
        save_json(meta_path, dict(run=str(run.relative_to(OUTPUT)), step=step, switches=sw,
                                  continuation=args.continuation, soft_return=bool(args.soft_return),
                                  rollouts_per_candidate=R, seed=args.seed, mu0=MU0, h_list=list(H_LIST),
                                  candidates=candidates(), n_states=len(states), online_pool=pool_n,
                                  gamma=gamma, alpha=alpha,
                                  frozen=frozen_report(run, step, pi, critic, o),
                                  states_s=[float(d[0][0]) for d in states]))
    cands = candidates()
    t0 = time.time()
    for j, d in enumerate(states):
        if j % n != i or mine.index(j) % m != k or j in done or (args.limit is not None and j >= args.limit):
            continue
        ts = time.time()
        res = {m: [rollout(d[0], d[6], d[7], m, first_ctrl, critic, args.continuation, pi, fallback,
                           gamma, soft, seed=args.seed * 100_000 + 1000 * j + r) for r in range(R)]
               for m in cands}
        row = dict(j=j, s=float(d[0][0]), v=float(d[0][3]), n=float(d[0][1]),
                   phase=classify_phases([{f'x{k}': float(x) for k, x in enumerate(d[0])}])[0],
                   seconds=time.time() - ts,
                   cand={f'{m:.3f}': dict(u0=res[m][0]['u0'], executed_u0=res[m][0]['executed_u0'],
                                          q1=res[m][0]['q1'], q2=res[m][0]['q2'], q=res[m][0]['q'],
                                          status0=res[m][0]['status0'], fallback0=res[m][0]['fallback0'],
                                          r0=res[m][0]['r0'], x1=res[m][0]['x1'],
                                          G=[x['G'] for x in res[m]], G_soft=[x['G_soft'] for x in res[m]],
                                          steps=[x['steps'] for x in res[m]], end=[x['end'] for x in res[m]])
                         for m in cands})
        with dest.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(f"  [{tag} {i}/{n}] state {j}: s={row['s']:.2f} {row['seconds']:.0f}s "
              f"(elapsed {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------ aggregation

def pair_stats(row, h, key, R, scale):
    lo, hi = row['cand'][f'{MU0 - h:.3f}'], row['cand'][f'{MU0 + h:.3f}']
    diffs = np.array(hi[key]) - np.array(lo[key])
    m = float(diffs.mean())
    half = (T_95.get(R - 1, 1.96) * float(diffs.std(ddof=1)) / np.sqrt(R)) if R > 1 else 0.0
    flat = (abs(m) < FLAT_ABS) if R == 1 else bool(m - half <= 0.0 <= m + half)
    dq = hi['q'] - lo['q']
    du = np.array(hi['u0']) - np.array(lo['u0'])
    # a rollout pair "flips" when the two continuations end at a different step or in a different
    # way: G then jumps by ~12 (one step of time cost vs the overshoot progress, see the log);
    # the remaining pairs carry the continuous part of dG.
    flip = np.array([a != b or c != e for a, b, c, e in zip(hi['steps'], lo['steps'], hi['end'], lo['end'])])
    cont = diffs[~flip]
    return dict(du=float(np.linalg.norm(du)), du_scaled=float(np.linalg.norm(du / scale)),
                n_flip=int(flip.sum()), dG_cont=(float(cont.mean()) if len(cont) else None),
                dG_cont_ci=(T_95.get(len(cont) - 1, 1.96) * float(cont.std(ddof=1)) / np.sqrt(len(cont))
                            if len(cont) > 1 else None),
                dG_flip=(float(diffs[flip].mean()) if flip.any() else None),
                du_rate=du.tolist(), dQ=dq, dQ1=hi['q1'] - lo['q1'], dQ2=hi['q2'] - lo['q2'],
                dG=m, dG_ci=half, flat=flat,
                agree=(None if flat else bool(np.sign(dq) == np.sign(m))),
                dr0=hi['r0'] - lo['r0'], dx1=float(np.linalg.norm(np.array(hi['x1']) - np.array(lo['x1']))),
                fallback=int(hi['fallback0'] or lo['fallback0'] or hi['status0'] or lo['status0']),
                end_differs=int(any(a != b for a, b in zip(hi['end'], lo['end']))),
                steps_differ=int(any(a != b for a, b in zip(hi['steps'], lo['steps']))))


def population(ps):
    """Across-state means of dG and dQ with 95% t-intervals: is there a systematic direction?"""
    out = {}
    for k in ('dG', 'dQ'):
        x = np.array([p[k] for p in ps])
        out[f'mean_{k}'] = float(x.mean())
        out[f'mean_{k}_ci'] = float(1.984 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
    return out


def cont_flip(ps, R):
    """dG split into its continuous part (same end step) and step flips, and the critic against each."""
    c = [p for p in ps if p['dG_cont'] is not None]
    dgc = np.array([p['dG_cont'] for p in c]); dqc = np.array([p['dQ'] for p in c])
    # continuous part "resolved": its CI over the non-flipping rollouts excludes 0 (R=1: |dG| >= FLAT_ABS)
    res = [p for p in c if (abs(p['dG_cont']) >= FLAT_ABS if p['dG_cont_ci'] is None
                            else abs(p['dG_cont']) > p['dG_cont_ci'])]
    fl = [p['dG_flip'] for p in ps if p['dG_flip'] is not None]
    return dict(
        flip_rate=float(np.mean([p['n_flip'] for p in ps]) / R),
        states_with_any_flip=int(sum(p['n_flip'] > 0 for p in ps)),
        mean_dG_flip=float(np.mean(fl)) if fl else None,
        flips_favour_higher_mu=float(np.mean(np.array(fl) > 0)) if fl else None,
        states_with_cont=len(c),
        median_abs_dG_cont=float(np.median(np.abs(dgc))) if len(c) else None,
        cont_prefers_higher_mu=float(np.mean(dgc > 0)) if len(c) else None,
        cont_resolved=len(res),
        cont_sign_agreement=(float(np.mean([np.sign(p['dQ']) == np.sign(p['dG_cont']) for p in res]))
                             if res else None),
        cont_pearson=(float(np.corrcoef(dqc, dgc)[0, 1]) if len(c) > 2 and dqc.std() > 0 and dgc.std() > 0
                      else None))


def summarise(rows, R, key, scale):
    table = []
    per_state = {}
    for h in H_LIST:
        ps = [pair_stats(r, h, key, R, scale) for r in rows]
        per_state[h] = ps
        nf = [p for p in ps if not p['flat']]
        dq = np.array([p['dQ'] for p in nf]); dg = np.array([p['dG'] for p in nf])
        from scipy.stats import spearmanr
        table.append(dict(
            h=h, states=len(ps), non_flat=len(nf),
            median_du=float(np.median([p['du'] for p in ps])),
            median_du_scaled=float(np.median([p['du_scaled'] for p in ps])),
            median_abs_dG=float(np.median([abs(p['dG']) for p in ps])),
            median_abs_dG_non_flat=float(np.median(np.abs(dg))) if nf else None,
            median_abs_dG_ci=float(np.median([p['dG_ci'] for p in ps])),
            median_abs_dQ=float(np.median([abs(p['dQ']) for p in ps])),
            sign_agreement=float(np.mean([p['agree'] for p in nf])) if nf else None,
            pearson=float(np.corrcoef(dq, dg)[0, 1]) if len(nf) > 2 and dq.std() > 0 and dg.std() > 0 else None,
            spearman=float(spearmanr(dq, dg).statistic) if len(nf) > 2 else None,
            critic_prefers_higher_mu=float(np.mean([p['dQ'] > 0 for p in ps])),
            truth_prefers_higher_mu_non_flat=float(np.mean(dg > 0)) if nf else None,
            end_type_changes=int(sum(p['end_differs'] for p in ps)),
            first_step_fallback_or_fail=int(sum(p['fallback'] for p in ps)),
            median_abs_dr0=float(np.median([abs(p['dr0']) for p in ps])),
            median_dx1=float(np.median([p['dx1'] for p in ps])),
            snr_median=float(np.median([abs(p['dG']) for p in ps]) / max(np.median([p['dG_ci'] for p in ps]), 1e-12))
            if R > 1 else None,
            **population(ps), **cont_flip(ps, R)))
    return table, per_state


def aggregate(args, run):
    d = Path(args.out_dir) if args.out_dir else run / 'h_sweep'
    env = make_env()
    scale = (env.action_space.high - env.action_space.low) / 2.0   # critic's [-1, 1] coordinates
    report = {}
    for tag in ('stoch', 'det'):
        rows = []
        for p in sorted(d.glob(f'{tag}_shard*.jsonl')):
            rows += [json.loads(l) for l in p.open()]
        if not rows:
            continue
        rows = list({r['j']: r for r in rows}.values())
        rows.sort(key=lambda r: r['j'])
        meta = json.loads((d / f'{tag}_meta.json').read_text())
        R = meta['rollouts_per_candidate']
        key = 'G_soft' if meta['soft_return'] else 'G'
        table, per_state = summarise(rows, R, key, scale)
        # sign structure across h: does a state's truth keep its sign as h grows?
        sgn = np.array([[np.sign(per_state[h][k]['dG']) if not per_state[h][k]['flat'] else 0
                         for h in H_LIST] for k in range(len(rows))])
        dqs = np.array([[np.sign(per_state[h][k]['dQ']) for h in H_LIST] for k in range(len(rows))])
        report[tag] = dict(meta={k: v for k, v in meta.items() if k != 'states_s'}, n_rows=len(rows),
                           table=table,
                           truth_sign_consistent_across_h=float(np.mean([len(set(x[x != 0])) <= 1 for x in sgn])),
                           critic_sign_consistent_across_h=float(np.mean([len(set(x)) == 1 for x in dqs])),
                           per_state=[dict(j=r['j'], s=r['s'], v=r['v'], phase=r['phase'],
                                           **{f'h{h}': per_state[h][k] for h in H_LIST})
                                      for k, r in enumerate(rows)])
        # reproducibility vs the gate probe (same seeds on its 30 states, h = 0.002 and 0.03)
        gate = run / f"probe_critic_{meta['step']}_online_gate.json"
        if tag == 'stoch' and gate.is_file():
            g = json.loads(gate.read_text())['monte_carlo']['rows']
            by_j = {r['j']: r for r in rows}
            diffs = []
            for jj, gr in enumerate(g):
                if jj in by_j:
                    r = by_j[jj]
                    loc = np.mean(r['cand']['0.062'][key]) - np.mean(r['cand']['0.058'][key])
                    glo = np.mean(r['cand']['0.030'][key]) - np.mean(r['cand']['0.090'][key])
                    diffs.append(max(abs(loc - gr['dG_local']), abs(glo - gr['dG_global_']),
                                     abs(r['s'] - gr['s'])))
            report[tag]['gate_reproduction'] = dict(states_compared=len(diffs),
                                                    max_abs_diff=float(max(diffs)) if diffs else None)
        with (d / f'{tag}_per_state.csv').open('w') as f:
            cols = ['j', 's', 'v', 'phase']
            f.write(','.join(cols + [f'{c}_h{h}' for h in H_LIST
                                     for c in CSV_COLS]) + '\n')
            for x in report[tag]['per_state']:
                f.write(','.join([str(x[c]) for c in cols] + [str(x[f'h{h}'][c]) for h in H_LIST
                                  for c in CSV_COLS]) + '\n')
    save_json(d / 'summary.json', report)
    for tag, rep in report.items():
        print(f"\n[{tag}] {rep['n_rows']} states, continuation={rep['meta']['continuation']}, "
              f"R={rep['meta']['rollouts_per_candidate']}, soft={rep['meta']['soft_return']}")
        print('| h | non-flat | med ||du|| (phys) | med ||du|| (critic coords) | med |dG| | med |dG| non-flat | '
              'med CI | med |dQ| | sign agree | pearson | spearman | critic>+ | truth>+ |')
        for t in rep['table']:
            f = lambda x, p=4: 'n/a' if x is None else f'{x:.{p}g}'
            print(f"| {t['h']:.3f} | {t['non_flat']}/{t['states']} | {f(t['median_du'])} | {f(t['median_du_scaled'])} | "
                  f"{f(t['median_abs_dG'])} | {f(t['median_abs_dG_non_flat'])} | {f(t['median_abs_dG_ci'])} | "
                  f"{f(t['median_abs_dQ'])} | {f(t['sign_agreement'], 3)} | {f(t['pearson'], 3)} | "
                  f"{f(t['spearman'], 3)} | {f(t['critic_prefers_higher_mu'], 3)} | "
                  f"{f(t['truth_prefers_higher_mu_non_flat'], 3)} |")
        print('| h | flip rate | states w/ flip | mean dG_flip | flips favour + | med |dG_cont| | cont prefers + | '
              'cont resolved | critic agree (cont) | pearson (cont) |')
        for t in rep['table']:
            f = lambda x, p=4: 'n/a' if x is None else f'{x:.{p}g}'
            print(f"| {t['h']:.3f} | {f(t['flip_rate'], 3)} | {t['states_with_any_flip']} | {f(t['mean_dG_flip'])} | "
                  f"{f(t['flips_favour_higher_mu'], 3)} | {f(t['median_abs_dG_cont'])} | {f(t['cont_prefers_higher_mu'], 3)} | "
                  f"{t['cont_resolved']}/{t['states_with_cont']} | {f(t['cont_sign_agreement'], 3)} | {f(t['cont_pearson'], 3)} |")
        print('| h | mean dG (95% CI over states) | mean dQ (95% CI) | SNR med|dG|/med CI |')
        for t in rep['table']:
            f = lambda x, p=4: 'n/a' if x is None else f'{x:.{p}g}'
            print(f"| {t['h']:.3f} | {t['mean_dG']:+.4g} +- {t['mean_dG_ci']:.3g} | {t['mean_dQ']:+.4g} +- {t['mean_dQ_ci']:.3g} | "
                  f"{f(t['snr_median'], 3)} |")
        print('| h | phase | n | non-flat | critic agree | truth>+ | critic>+ |')
        for h in (0.010, 0.030):
            for ph in sorted({x['phase'] for x in rep['per_state']}):
                sel = [x[f'h{h}'] for x in rep['per_state'] if x['phase'] == ph]
                nf = [x for x in sel if not x['flat']]
                print(f"| {h:.3f} | {ph} | {len(sel)} | {len(nf)} | "
                      f"{np.mean([x['agree'] for x in nf]) if nf else float('nan'):.2f} | "
                      f"{np.mean([x['dG'] > 0 for x in nf]) if nf else float('nan'):.2f} | "
                      f"{np.mean([x['dQ'] > 0 for x in sel]):.2f} |")
        if 'gate_reproduction' in rep:
            print('gate reproduction:', rep['gate_reproduction'])
    print('->', d / 'summary.json')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--step', type=int, default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--continuation', default='checkpoint-stochastic',
                   choices=['checkpoint-deterministic', 'checkpoint-stochastic'])
    p.add_argument('--soft-return', action='store_true')
    p.add_argument('--rollouts', type=int, default=5)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--sub', default='0/1', help='k/m: split shard i/n further (every m-th of its states)')
    p.add_argument('--aggregate', action='store_true')
    p.add_argument('--out-dir', default=None, help='default <run>/h_sweep (smoke tests: scratchpad)')
    p.add_argument('--limit', type=int, default=None, help='only states j < limit (smoke tests)')
    args = p.parse_args()
    run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
    if args.aggregate:
        aggregate(args, run)
    else:
        run_shard(args, run)


if __name__ == '__main__':
    main()
