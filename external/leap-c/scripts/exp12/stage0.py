"""Stage 0 of the exp11 plan: static checks on the state actor. No training, no long runs.

Every check here answers one question of the plan's stage-0 list, and each is written so that
it FAILS if the corresponding exp11 change silently did not happen -- the point of the stage is
to catch "the actor is still exp10's two scalars" before spending an hour of machine time
discovering it from a flat learning curve.

Run:  python stage0.py            (writes stage0/report.json and stage0/RESULT.md)
"""
from common import *
from boundary import StratifiedReplayBuffer, RiskModel, DEFAULT_QUOTA
from instrumented_trainer import META_FIELDS, simultaneous_active
import collections

OUT = OUTPUT / 'stage0'
RESULTS: list[dict] = []


def record(name, ok, detail, blocking=True):
    RESULTS.append(dict(name=name, ok=bool(ok), blocking=bool(blocking), detail=detail))
    print(f"[{'PASS' if ok else ('FAIL' if blocking else 'warn')}] {name}\n        {detail}",
          flush=True)


def build_actor(preview=None, hidden_dims=None):
    """A HierachicalMPCActor configured exactly as smoke.py configures it."""
    from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig
    env = make_env(curvature_preview=preview)
    kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
                  exact=True, mu_bounds=MU_BOX_TRAIN, mu_default=MU_START,
                  threads=BATCH_SOLVER_THREADS)
    controller = make_controller(**kwargs)
    cfg = HierachicalMPCActorConfig(
        noise='param', extractor_name='race_car_actor', residual=True,
        mlp=__import__('leap_c.torch.nn.mlp', fromlist=['MlpConfig']).MlpConfig(
            hidden_dims=ACTOR_HIDDEN_DIMS if hidden_dims is None else hidden_dims,
            activation=ACTOR_ACTIVATION, weight_init=ACTOR_WEIGHT_INIT))
    pi = HierachicalMPCActor(cfg, env.observation_space, env.action_space, controller)
    return env, pi, kwargs


# ------------------------------------------------------------------------------- 1, 2, 3

def check_observation_and_extractor():
    env = make_env()
    obs_dim = env.observation_space.shape[0]
    expect = 6 + len(CURVATURE_PREVIEW)
    finite = bool(np.isfinite(env.observation_space.low).all()
                  and np.isfinite(env.observation_space.high).all())
    record('plan 2 observation = 6 Frenet states + curvature preview',
           obs_dim == expect and finite,
           f'observation_space {obs_dim} (expected {expect}), preview={list(CURVATURE_PREVIEW)}, '
           f'all bounds finite={finite} (an infinite bound would make min-max scaling emit nan)')

    from leap_c.torch.nn.extractor import get_extractor_cls
    ex = get_extractor_cls('race_car_actor')(env.observation_space)
    kept = ex.output_size
    expect_kept = 3 + len(CURVATURE_PREVIEW)
    obs, _ = env.reset(seed=0)
    feat = ex(torch.tensor(obs, dtype=torch.float32)[None])
    record('plan 2 actor extractor drops s, D, delta and keeps the whole preview',
           kept == expect_kept and tuple(feat.shape) == (1, expect_kept),
           f'output_size {kept} (expected {expect_kept} = n, alpha, v + '
           f'{len(CURVATURE_PREVIEW)} preview), forward shape {tuple(feat.shape)}, '
           f'values in [{float(feat.min()):.3f}, {float(feat.max()):.3f}] (min-max scaled)')
    return env


def check_actor_capacity():
    env, pi, _ = build_actor()
    n_par = sum(p.numel() for p in pi.mlp.parameters())
    last = actor_last_linear(pi)
    record('plan 3 actor is a state network, not two scalars',
           pi.mlp.param is None and last is not None and n_par > 1000,
           f'{n_par} parameters in {ACTOR_HIDDEN_DIMS} MLP vs exp10\'s 2; mlp.param is '
           f'{pi.mlp.param} (must be None, else hidden_dims did not take); output layer '
           f'{last.in_features}->{last.out_features} = [mean, log_std]')
    return env, pi


# ---------------------------------------------------------------------------------- 4, 5

def check_anchor_and_capacity_to_differ(env, pi):
    """Initial mu must be MU_START in EVERY state; ONE update must break that."""
    # six phase states from a real lap at the anchor mu
    kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
                  exact=True, mu_bounds=MU_BOX_TRAIN, mu_default=MU_START, threads=1)
    ctrl = make_controller(**kwargs)
    _, rows = rollout(ctrl, mu=MU_START, diagnostics=False)
    obs_dim = env.observation_space.shape[0]
    names, probes = phase_observations(rows, obs_dim)
    save_json(OUT / 'probe_states.json',
              dict(names=names, obs=probes.tolist(),
                   phases=dict(collections.Counter(classify_phases(rows).tolist()))))

    init = align_actor_to_anchor(pi, MU_START)
    O = torch.tensor(probes, dtype=torch.float32)
    with torch.no_grad():
        mu0 = pi(O, deterministic=True, only_param=True).param.numpy().reshape(-1)
    err = float(np.abs(mu0 - MU_START).max())
    spread0 = float(np.ptp(mu0))
    record('plan 3 deterministic mu = MU_START in every probe state at init',
           err < 1e-6 and spread0 < 1e-9,
           f'max |mu - {MU_START}| = {err:.3e}, spread across {len(names)} states = '
           f'{spread0:.3e}; states = {names}; init = {init}')

    # one optimizer step; the zeroed output layer means grad flows to it and mu(s) separates
    opt = torch.optim.Adam(pi.mlp.parameters(), lr=1e-3)
    out = pi(O, deterministic=False, only_param=True)
    loss = out.param.sum()
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        mu1 = pi(O, deterministic=True, only_param=True).param.numpy().reshape(-1)
    spread1 = float(np.ptp(mu1))
    record('plan 3 ONE update gives the actor the ability to emit different mu per state',
           spread1 > 1e-6,
           f'spread {spread0:.3e} -> {spread1:.3e} after a single Adam step; '
           f'mu per state = {dict(zip(names, np.round(mu1, 6)))}')
    save_json(OUT / 'anchor.json', dict(init=init, states=names, mu_at_init=mu0.tolist(),
                                        mu_after_one_update=mu1.tolist(),
                                        spread_init=spread0, spread_after=spread1))
    return names, probes


# ------------------------------------------------------------------------------------- 6

def check_twin_critics():
    from leap_c.torch.rl.sac import SacCritic
    from leap_c.torch.nn.extractor import get_extractor_cls
    from leap_c.torch.nn.mlp import MlpConfig
    env = make_env()
    q = SacCritic(get_extractor_cls('scaling'), env.action_space, env.observation_space,
                  MlpConfig(hidden_dims=(256, 256, 256)), 2)
    n_nets = len(q.mlp)
    o = torch.zeros((4, env.observation_space.shape[0]), dtype=torch.float32)
    a = torch.zeros((4, env.action_space.shape[0]), dtype=torch.float32)
    outs = q(o, a)
    p0 = torch.cat([p.reshape(-1) for p in q.mlp[0].parameters()])
    p1 = torch.cat([p.reshape(-1) for p in q.mlp[1].parameters()])
    independent = not torch.equal(p0, p1)
    record('plan 4 two INDEPENDENT critics, both seeing the full observation',
           n_nets == 2 and len(outs) == 2 and independent,
           f'{n_nets} critic MLPs, {len(outs)} outputs, parameters differ={independent}, '
           f'critic extractor keeps {q.extractor[0].output_size} of '
           f'{env.observation_space.shape[0]} observation entries (the actor sees '
           f'{3 + len(CURVATURE_PREVIEW)})')


# ------------------------------------------------------------------------------------- 7

def check_rollout_unchanged():
    """exp11's env must not change the closed loop at a fixed mu -- only what is observed."""
    kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
                  exact=True, mu_bounds=MU_BOX_TRAIN, mu_default=MU_START, threads=1)
    ctrl = make_controller(**kwargs)
    # The WHOLE episode is run and only then truncated for the comparison. Passing
    # max_steps=40 would make the environment truncate at step 40, which the wrapper scores as
    # a timeout and charges TIMEOUT_PENALTY -- a 600-point difference that says nothing about
    # exp11 and everything about the length of the test.
    res_new, rows_all = rollout(ctrl, mu=MU_START, diagnostics=False,
                                fallback=Fallback(kwargs, make_env().unwrapped.cfg))
    rows_new = rows_all[:40]
    exp10 = ROOT / 'output/exp10_mpcc_mu_p0/baseline_dt010_n20_reward600/trajectory_mu0.0500.csv'
    import csv as _csv
    old = list(_csv.DictReader(exp10.open()))[:len(rows_new)]
    keys = [f'x{i}' for i in range(6)] + [f'next_x{i}' for i in range(6)] + ['u0', 'u1', 'reward']
    worst, worst_key = 0.0, None
    for a, b in zip(rows_new, old):
        for k in keys:
            d = abs(float(a[k]) - float(b[k]))
            if d > worst:
                worst, worst_key = d, k
    record('plan 0 a 40-step fixed-mu rollout is bit-identical to exp10\'s baseline',
           worst == 0.0,
           f'max |exp11 - exp10| over the first {len(rows_new)} of '
           f'{len(rows_all)} steps x {len(keys)} columns = {worst:.3e}'
           + (f' (worst column {worst_key})' if worst else '')
           + f'; the controller reads obs[:, :6] (mpcc_planner_v2.py:89), so the preview '
             f'columns cannot reach it, and the grip penalty is 0 here because max|a_lat| = '
             f'{res_new["max_abs_a_lat"]:.4f} < {ALAT_MAX}')


# ------------------------------------------------------------------------------------- 8

def check_replay_roundtrip():
    env = make_env()
    obs_dim = env.observation_space.shape[0]
    buf = StratifiedReplayBuffer(100, torch.device('cpu'), torch.float32,
                                 quota=dict(DEFAULT_QUOTA))
    rng = np.random.default_rng(0)
    metas = []
    for i in range(40):
        meta = {k: float(i + j) for j, k in enumerate(META_FIELDS)}
        meta['risk_label'] = float(i % 5 == 0)
        meta['near_boundary'] = float(i % 3 == 0)
        metas.append(meta)
        # A stand-in for ctx: the real AcadosDiffMpcCtx needs the controller's own
        # collate_fn_map, which is exercised end to end by the stage-a run. What this test is
        # about is the META dict and the view aliasing, so a collatable placeholder is enough.
        data = (rng.normal(size=obs_dim).astype(np.float32),
                rng.normal(size=2).astype(np.float32), float(i),
                rng.normal(size=obs_dim).astype(np.float32),
                0.0, 0.0, np.zeros(1, dtype=np.float32), meta)
        tags = (['failure'] if meta['risk_label'] else []) + \
               (['near_boundary'] if meta['near_boundary'] else [])
        buf.put(data, tags=tags)

    # a) the views hold references, not copies: mutating the stored meta is visible
    metas[0]['risk_label'] = 1.0
    shared = buf.views['failure'][0][7] is metas[0]
    # b) the quota is honoured and never fabricates duplicates
    batch = buf.sample(64)
    comp = buf.last_composition
    keys_ok = set(batch[7].keys()) == set(META_FIELDS)
    # c) save / restore
    state = buf.state_dict()
    buf2 = StratifiedReplayBuffer(100, torch.device('cpu'), torch.float32,
                                  quota=dict(DEFAULT_QUOTA))
    buf2.load_state_dict(state)
    same_len = (len(buf2) == len(buf)
                and all(len(buf2.views[k]) == len(buf.views[k]) for k in buf.views))
    round_trip = all(buf2.buffer[i][7] == buf.buffer[i][7] for i in range(len(buf)))
    # the views must still be the SAME objects as the main buffer after a reload, or a
    # retroactive risk label written later would only reach one of the two.
    ids = {id(t) for t in buf2.buffer}
    aliased = all(id(t) in ids for v in buf2.views.values() for t in v)
    record('plan 5 replay carries the meta fields and survives a checkpoint round trip',
           shared and keys_ok and same_len and round_trip and aliased,
           f'{len(META_FIELDS)} meta fields collate to a TensorDict with the same keys='
           f'{keys_ok}; view entries alias the main buffer before={shared} after reload='
           f'{aliased}; lengths preserved={same_len}; values preserved={round_trip}; '
           f'batch composition={comp}')
    record('plan 7 quota is filled from what exists, never by duplicating one transition',
           comp['batch_failure'] <= comp['view_failure_size']
           and comp['batch_near_boundary'] <= comp['view_near_boundary_size'],
           f"failure {comp['batch_failure']:.0f}/{comp['view_failure_size']:.0f} available, "
           f"near_boundary {comp['batch_near_boundary']:.0f}/"
           f"{comp['view_near_boundary_size']:.0f}, uniform {comp['batch_uniform']:.0f}")


def check_risk_gradient():
    """The risk head must give a mu gradient that does not pass through the solver."""
    env = make_env()
    kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
                  exact=True, mu_bounds=MU_BOX_TRAIN, mu_default=MU_START, threads=1)
    ctrl = make_controller(**kwargs)
    risk = RiskModel(env.observation_space, ctrl.param_space)
    o = torch.zeros((8, env.observation_space.shape[0]), dtype=torch.float32)
    mu = torch.full((8, 1), MU_START, dtype=torch.float32, requires_grad=True)
    p = risk(o, mu)
    g = torch.autograd.grad(p.sum(), mu)[0]
    n_par = sum(q.numel() for q in risk.parameters())
    record('plan 9 risk model is differentiable in mu WITHOUT the MPC sensitivity',
           torch.isfinite(g).all() and float(g.abs().max()) > 0,
           f'{n_par} parameters; d risk/d mu max |.| = {float(g.abs().max()):.4e}, all finite; '
           f'input = {risk.extractor.output_size} scaled observation entries + mu. This path '
           f'never calls the solver, which is why it survives where du/dmu collapses.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check_observation_and_extractor()
    env, pi = check_actor_capacity()
    check_anchor_and_capacity_to_differ(env, pi)
    check_twin_critics()
    check_rollout_unchanged()
    check_replay_roundtrip()
    check_risk_gradient()

    blocking_failed = [r['name'] for r in RESULTS if not r['ok'] and r['blocking']]
    save_json(OUT / 'report.json', dict(results=RESULTS, blocking_failures=blocking_failed,
                                        passed=len(blocking_failed) == 0))
    lines = ['# exp11 stage 0 -- static checks on the state actor', '',
             f'{sum(r["ok"] for r in RESULTS)}/{len(RESULTS)} passed; '
             f'{len(blocking_failed)} blocking failures.', '',
             '| check | verdict | detail |', '|---|---|---|']
    for r in RESULTS:
        v = 'PASS' if r['ok'] else ('**FAIL**' if r['blocking'] else 'warn')
        lines.append(f"| {r['name']} | {v} | {r['detail']} |")
    (OUT / 'RESULT.md').write_text('\n'.join(lines) + '\n')
    log('exp11 stage 0 静态检查',
        f'{sum(r["ok"] for r in RESULTS)}/{len(RESULTS)} 通过，'
        f'{len(blocking_failed)} 个 blocking 失败。详见 `stage0/RESULT.md`。')
    print(f'\n{sum(r["ok"] for r in RESULTS)}/{len(RESULTS)} passed; blocking failures: '
          f'{blocking_failed or "none"}')
    raise SystemExit(1 if blocking_failed else 0)


if __name__ == '__main__':
    main()
