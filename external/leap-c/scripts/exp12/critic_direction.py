"""Direction check of a critic across checkpoints (R1 phase 2, follow-up to docs/03).

probe_h_sweep.py's Monte Carlo truth does not depend on the critic. The continuation uses the
frozen actor and alpha, and those are the same in every checkpoint of a critic-only run: the
output layer is zero and alpha = 0.05. This is checked below, not assumed. So the same dG labels
serve every critic, and re-checking one only needs Q(s, u+-) at the u+- stored in
h_sweep/*.jsonl: no MPC solve, no rollout.

Critics checked:
  init          the exact step-0 critic: ``set_seed(seed)`` then ``SacCritic(...)``, the order
                SacFopTrainer.__init__ uses. Verified by continuing the same RNG stream through
                q_target and the actor and comparing the actor's never-trained hidden layers
                with the saved pi checkpoint bit for bit.
  rand<k>       fresh critics with seeds 1..K: is an untrained critic biased at all?
  <run>@<step>  every saved checkpoint of the given runs (a run made with --init-from is
                labelled with the source run's steps and updates added).

Per critic and h: mean dQ (+- 95% CI over the states), sign agreement with the deterministic
and the stochastic truth (non-flat states only), fraction preferring the higher mu, median
slope dQ / ||du|| in the critic's REAL input coordinates. The critic min-max scales actions to
[0, 1] (leap_c SacCritic.forward), so ||du|| here is half the [-1, 1] "critic coordinates" of
docs/03. Also, over the whole online replay of the truth run: the fraction of states with
dQ/d(derD) < 0.

Run:  python critic_direction.py --truth r1/p2_critic_only --runs r1/p2_critic_only \
          r1/p2_critic_only_ext20k --init --random-inits 20 --tag ckpts
"""
from common import *
from probe_critic import T_95
from probe_h_sweep import H_LIST, MU0, GATE_N, N_STATES
from leap_c.torch.rl.sac import SacCritic
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig
from leap_c.torch.nn.extractor import get_extractor_cls
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.utils.seed import set_seed
from gymnasium import spaces
import argparse
import random


def critic_args(cfg, env):
    m = cfg['trainer']['critic_mlp']
    return (get_extractor_cls(cfg['trainer']['critic_extractor_name']), env.action_space,
            env.observation_space,
            MlpConfig(hidden_dims=tuple(m['hidden_dims']), activation=m['activation'],
                      weight_init=m['weight_init'], batchnorm=m['batchnorm']),
            cfg['trainer']['num_critics'])


class _StubController:
    """HierachicalMPCActor.__init__ only reads ``param_space`` from its controller."""
    def __init__(self, lo, hi):
        self.param_space = spaces.Box(np.array([lo], np.float32), np.array([hi], np.float32))


def init_critic(run: Path, cfg, env, seed=None):
    """The step-0 critic, rebuilt in SacFopTrainer.__init__'s RNG order; verified via the actor."""
    seed = cfg['trainer']['seed'] if seed is None else seed
    # smoke.py builds the trainer after torch.set_num_threads(1); the orthogonal init's QR of the
    # 256x256 layers differs at ~1e-6 with more threads, so match it to reproduce bit for bit
    torch.set_num_threads(1)
    set_seed(seed)
    args = critic_args(cfg, env)
    q = SacCritic(*args)
    SacCritic(*args)                                   # q_target consumes the stream, then is overwritten
    verified = None
    if run is not None:
        a = cfg['trainer']['actor']
        acfg = HierachicalMPCActorConfig(
            noise=a['noise'], extractor_name=a['extractor_name'],
            mlp=MlpConfig(hidden_dims=tuple(a['mlp']['hidden_dims']), activation=a['mlp']['activation'],
                          weight_init=a['mlp']['weight_init'], batchnorm=a['mlp']['batchnorm']),
            distribution_name=a['distribution_name'], distribution_kwargs=a['distribution_kwargs'],
            residual=a['residual'], entropy_correction=a['entropy_correction'])
        lo, hi = cfg['entropy']['mu_box']
        pi = HierachicalMPCActor(acfg, env.observation_space, env.action_space, _StubController(lo, hi))
        ck = run / 'ckpts'
        s0 = min(int(p.name.split('_')[0]) for p in ck.glob('*_pi.ckpt'))
        saved = torch.load(ck / f'{s0}_pi.ckpt', weights_only=False)
        mine = pi.state_dict()
        hidden = [k for k in saved if k.startswith('mlp.mlp.') and not k.startswith('mlp.mlp.6')]
        verified = all(torch.equal(saved[k], mine[k]) for k in hidden)
    q.eval()
    return q, verified


def load_ckpt_critic(run: Path, step: int, cfg, env):
    q = SacCritic(*critic_args(cfg, env))
    q.load_state_dict(torch.load(run / 'ckpts' / f'{step}_q.ckpt', weights_only=False))
    q.eval()
    return q


def actor_function_check(run: Path, ref_out: torch.Tensor | None):
    """Same actor function in every checkpoint: output layer weight 0 and the same output bias."""
    ck = run / 'ckpts'
    res = {}
    for p in sorted(ck.glob('*_pi.ckpt'), key=lambda p: int(p.name.split('_')[0])):
        sd = torch.load(p, weights_only=False)
        alpha = float(torch.exp(torch.as_tensor(torch.load(ck / p.name.replace('_pi', '_log_alpha'),
                                                           weights_only=False))).reshape(-1)[0])
        res[int(p.name.split('_')[0])] = dict(
            out_weight_zero=bool((sd['mlp.mlp.6.weight'] == 0).all()),
            out_bias=sd['mlp.mlp.6.bias'].tolist(), alpha=alpha,
            same_as_reference=(None if ref_out is None else bool(torch.equal(sd['mlp.mlp.6.bias'], ref_out))))
    return res


def run_updates(cfg, step: int) -> int:
    """Critic updates a smoke.py run has made by its own step ``step`` (update_freq after train_start)."""
    return max(0, step - int(cfg['schedule']['train_start'])) // int(cfg['trainer']['update_freq'])


def chain_offset(run: Path) -> tuple[int, int]:
    """(env steps, critic updates) already behind a run's step 0, following --init-from recursively.

    Computed from the source run's config and the step it was loaded at, so an interrupted source
    (no timing.json) is handled the same as a finished one.
    """
    cfg = json.loads((run / 'run_config.json').read_text())
    src = cfg.get('init_from')
    if not src:
        return 0, 0
    src_run, src_step = Path(src['path']), int(src['step'])
    s0, u0 = chain_offset(src_run)
    return s0 + src_step, u0 + run_updates(json.loads((src_run / 'run_config.json').read_text()), src_step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--truth', default='r1/p2_critic_only')
    p.add_argument('--runs', nargs='*', default=[])
    p.add_argument('--init', action='store_true')
    p.add_argument('--random-inits', type=int, default=0)
    p.add_argument('--tag', default='ckpts')
    args = p.parse_args()
    truth_run = OUTPUT / args.truth
    tcfg = json.loads((truth_run / 'run_config.json').read_text())
    hs = truth_run / 'h_sweep'
    rep = json.loads((hs / 'summary.json').read_text())
    truth = {tag: {s['j']: s for s in rep[tag]['per_state']} for tag in ('det', 'stoch')}
    rows = {}
    for f in sorted(hs.glob('stoch_shard*.jsonl')):
        for line in f.open():
            r = json.loads(line); rows[r['j']] = r
    det_rows = {}
    for f in sorted(hs.glob('det_shard*.jsonl')):
        for line in f.open():
            r = json.loads(line); det_rows[r['j']] = r
    js = sorted(rows)
    assert len(js) == N_STATES and all(
        np.allclose(rows[j]['cand'][k]['u0'], det_rows[j]['cand'][k]['u0']) for j in js for k in rows[j]['cand'])

    # the 100 states: probe_critic's draw from the truth run's online replay
    es = torch.load(truth_run / 'ckpts' / 'last_buffer.ckpt', weights_only=False)['_extra_state']['buffer']
    pool = [d for d in es if float(d[7]['episode_id']) >= 100_000]
    random.seed(0)
    states = random.sample(pool, min(GATE_N, len(pool)))[:N_STATES]
    assert all(abs(float(d[0][0]) - rows[j]['s']) < 1e-6 for j, d in zip(js, states)), 'state mismatch'
    obs = torch.tensor(np.array([np.asarray(d[0], np.float32) for d in states]))
    mus = sorted(rows[js[0]]['cand'])
    U = {m: torch.tensor(np.array([rows[j]['cand'][m]['u0'] for j in js], np.float32)) for m in mus}
    stored_q = {m: np.array([rows[j]['cand'][m]['q'] for j in js]) for m in mus}
    g_mid = np.array([np.mean(rows[j]['cand'][f'{MU0 - 0.002:.3f}']['G_soft'] + rows[j]['cand'][f'{MU0 + 0.002:.3f}']['G_soft'])
                      for j in js])
    print(f'[truth] soft return at mu0+-0.002: mean {g_mid.mean():.2f}, sd across states {g_mid.std():.2f}', flush=True)
    env = make_env()
    span = torch.as_tensor(env.action_space.high - env.action_space.low, dtype=torch.float32)
    # whole-replay action slope data
    o_all = torch.tensor(np.array([np.asarray(d[0], np.float32) for d in pool]))
    a_all = torch.tensor(np.array([np.asarray(d[1], np.float32) for d in pool]))

    def evaluate(q) -> dict:
        with torch.no_grad():
            Q = {m: torch.min(torch.cat(q(obs, U[m]), 1), 1).values.numpy() for m in mus}
        out = {}
        for h in H_LIST:
            lo, hi = f'{MU0 - h:.3f}', f'{MU0 + h:.3f}'
            dq = Q[hi] - Q[lo]
            du = torch.linalg.norm((U[hi] - U[lo]) / span, dim=1).numpy()   # critic's [0, 1] coordinates
            res = dict(mean_dQ=float(dq.mean()), mean_dQ_ci=float(1.984 * dq.std(ddof=1) / np.sqrt(len(dq))),
                       prefers_higher=float(np.mean(dq > 0)),
                       median_slope=float(np.median(dq[du > 0] / du[du > 0])))
            for tag in ('det', 'stoch'):
                t = [truth[tag][j][f'h{h}'] for j in js]
                nf = np.array([not x['flat'] for x in t])
                dg = np.array([x['dG'] for x in t])
                res[f'agree_{tag}'] = float(np.mean(np.sign(dq[nf]) == np.sign(dg[nf])))
                res[f'non_flat_{tag}'] = int(nf.sum())
                res[f'pearson_{tag}'] = float(np.corrcoef(dq[nf], dg[nf])[0, 1])
            out[f'{h}'] = res
        # value LEVEL across states vs the Monte Carlo soft return (the critic's own target): a critic
        # can track V(s) well and still get the within-state action slope wrong
        qmid = (Q[f'{MU0 - 0.002:.3f}'] + Q[f'{MU0 + 0.002:.3f}']) / 2
        out['value_corr_vs_G'] = float(np.corrcoef(qmid, g_mid)[0, 1])
        out['value_bias_vs_G'] = float(np.mean(qmid - g_mid))
        out['value_rmse_vs_G'] = float(np.sqrt(np.mean((qmid - g_mid) ** 2)))
        out['q_sd_across_states'] = float(qmid.std())
        out['mean_dQ_010_over_q_sd'] = out['0.01']['mean_dQ'] / float(qmid.std())
        a = a_all.clone().requires_grad_(True)
        g = torch.autograd.grad(torch.min(torch.cat(q(o_all, a), 1), 1).values.sum(), a)[0].numpy()
        out['replay_dQ_dderD_negative'] = float(np.mean(g[:, 0] < 0))
        out['replay_dQ_dderD_median'] = float(np.median(g[:, 0]))
        # distance to the Q stored by probe_h_sweep (0 for the truth checkpoint = obs/u rebuilt right)
        out['max_abs_diff_to_stored_q'] = float(max(np.abs(Q[m] - stored_q[m]).max() for m in mus))
        return out

    results = []
    if args.init:
        q, ok = init_critic(truth_run, tcfg, env)
        results.append(dict(label='init (exact, seed %d)' % tcfg['trainer']['seed'], env_steps=0, updates=0,
                            init_reconstruction_verified=ok, **evaluate(q)))
        print(f"[init] actor hidden layers reproduced bit-for-bit: {ok}", flush=True)
    for k in range(1, args.random_inits + 1):
        q, _ = init_critic(None, tcfg, env, seed=1000 + k)
        results.append(dict(label=f'rand{k}', env_steps=0, updates=0, **evaluate(q)))
    ref_bias = torch.load(truth_run / 'ckpts' / f"{max(int(p.name.split('_')[0]) for p in (truth_run / 'ckpts').glob('*_pi.ckpt'))}_pi.ckpt",
                          weights_only=False)['mlp.mlp.6.bias']
    checks = {}
    for name in args.runs:
        run = OUTPUT / name
        cfg = json.loads((run / 'run_config.json').read_text())
        checks[name] = actor_function_check(run, ref_bias)
        base_steps, base_updates = chain_offset(run)
        ts, uf = int(cfg['schedule']['train_start']), int(cfg['trainer']['update_freq'])
        for step in sorted(int(p.name.split('_')[0]) for p in (run / 'ckpts').glob('*_q.ckpt')):
            q = load_ckpt_critic(run, step, cfg, env)
            upd = max(0, step - ts) // uf
            results.append(dict(label=f'{name}@{step}', run=name, step=step, env_steps=base_steps + step,
                                updates=base_updates + upd, **evaluate(q)))
            print(f"  {name}@{step}: env steps {base_steps + step}, updates {base_updates + upd}, "
                  f"h=.01 mean dQ {results[-1]['0.01']['mean_dQ']:+.4f}, det agree {results[-1]['0.01']['agree_det']:.2f}",
                  flush=True)
    dest = hs / f'direction_{args.tag}.json'
    save_json(dest, dict(truth=args.truth, states=len(js), h_list=list(H_LIST), actor_checks=checks, results=results))

    print('\n| critic | env steps | updates | h=.01 mean dQ (95% CI) | det agree | stoch agree | prefers higher mu | '
          'median slope | h=.03 mean dQ | h=.03 det agree | replay dQ/dderD<0 |')
    for r in results:
        a, b = r['0.01'], r['0.03']
        print(f"| {r['label']} | {r['env_steps']} | {r['updates']} | {a['mean_dQ']:+.4f} +- {a['mean_dQ_ci']:.4f} | "
              f"{a['agree_det']:.2f} | {a['agree_stoch']:.2f} | {a['prefers_higher']:.2f} | {a['median_slope']:+.2f} | "
              f"{b['mean_dQ']:+.4f} | {b['agree_det']:.2f} | {r['replay_dQ_dderD_negative']:.2f} |")
    print('\n| critic | updates | corr(Q, G) across states | mean Q - G | RMSE(Q, G) | sd Q across states | h=.01 mean dQ / sd Q |')
    for r in results:
        if r['label'].startswith('rand'):
            continue
        print(f"| {r['label']} | {r['updates']} | {r['value_corr_vs_G']:+.3f} | {r['value_bias_vs_G']:+.2f} | "
              f"{r['value_rmse_vs_G']:.2f} | {r['q_sd_across_states']:.2f} | {r['mean_dQ_010_over_q_sd']:+.5f} |")
    if args.random_inits:
        rr = [r for r in results if r['label'].startswith('rand')]
        x = np.array([r['0.01']['mean_dQ'] for r in rr])
        print(f"\nrandom inits (n={len(rr)}): h=.01 mean dQ {x.mean():+.4f} (sd {x.std(ddof=1):.4f}), "
              f"negative in {np.mean(x < 0):.2f}; det agree mean {np.mean([r['0.01']['agree_det'] for r in rr]):.2f}; "
              f"replay dQ/dderD<0 mean {np.mean([r['replay_dQ_dderD_negative'] for r in rr]):.2f}")
    last = [r for r in results if r.get('run') == args.truth]
    if last:
        print(f"[sanity] {last[-1]['label']}: max |Q - Q stored by probe_h_sweep| = {last[-1]['max_abs_diff_to_stored_q']:.2e}")
    for name, c in checks.items():
        bad = {k: v for k, v in c.items() if not (v['out_weight_zero'] and v['same_as_reference'] and abs(v['alpha'] - 0.05) < 1e-6)}
        print(f'[actor check] {name}: {len(c)} checkpoints, identical actor function + alpha=0.05: {not bad}'
              + (f' -- DIFFERS at {sorted(bad)}' if bad else ''))
    print('->', dest)


if __name__ == '__main__':
    main()
