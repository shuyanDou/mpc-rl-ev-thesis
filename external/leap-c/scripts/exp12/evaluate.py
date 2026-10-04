"""Stage 3 evaluation: every group on ONE fixed, held-out perturbation test set (plan 8/9).

Plan stage 3 fixes, for all learnable groups, the same dt / N / substeps / gamma / network /
update and validation frequency / budget -- "and the same perturbation test set". This is that
test set, plus the evaluations the plan lists under "is the state actor really mu(s)":

``laps``         deterministic laps of the policy (or a fixed mu) under TEST_PERTURBATIONS x
                 TEST_SEEDS. Held out on purpose: the P2 critic was pretrained on the prefill's
                 plant scales {1.00, 0.98/1.02, 0.95/1.05} and seeds {0, 1, 2}; the test set
                 uses +-3% / +-4% and seeds 101/102, so no group is evaluated on plants its
                 critic has seen. Seed 0 on the nominal plant IS the validation lap, which is
                 checked (``reproduces_validation``).
``consistency``  does the mu(s) pattern repeat across perturbations? Mean pairwise correlation
                 of the mu-vs-arc-length profiles and the mean across-lap std at fixed s.
``sensitivity``  does mu respond to n, alpha, v -- or only to the curvature preview? For each
                 actor input, mean |d mu / d x_i| * std(x_i) along the nominal lap: how far mu
                 moves for a typical variation of that input. Actor-only central differences,
                 no solver. A policy that only replays a curvature pattern shows ~0 for n/alpha/v.
``risk``         P2/P3 only: mean predicted risk on the nominal lap's states as a function of mu,
                 including the boundary mus 0.085-0.10 (plan 9 "risk 对边界 mu 的响应").

Run:  python evaluate.py <run> [--step chosen|last|<int>]
      python evaluate.py --fixed-mu 0.08          (fixed-mu reference on the same test set)
"""
from common import *
from prefill_boundary import make_perturbed_env, INIT_JITTER
from boundary import RiskModel
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig
from leap_c.torch.nn.mlp import MlpConfig
import argparse

TEST_PERTURBATIONS = ((1.00, 1.00, 1.00), (1.03, 0.97, 0.97), (0.97, 1.03, 1.03),
                      (1.04, 1.00, 1.00), (1.00, 1.04, 1.04))
TEST_SEEDS = (0, 101, 102)          # 0 = nominal start; the others jittered by INIT_JITTER
RISK_PROBE_MUS = (0.05, 0.06, 0.07, 0.075, 0.08, 0.085, 0.09, 0.10)
ACTOR_INPUTS = {1: 'n', 2: 'alpha', 3: 'v', 6: 'kappa_0.0', 7: 'kappa_0.2', 8: 'kappa_0.4',
                9: 'kappa_0.8', 10: 'kappa_1.6'}
PROFILE_GRID = 200


def run_controller_kwargs(cfg: dict) -> dict:
    kw = dict(cfg['controller'])
    kw['mu_bounds'] = tuple(kw['mu_bounds'])
    return kw


def apply_run_switches(cfg: dict) -> dict:
    """R1: evaluate a run under the switches it was TRAINED with (pre-R1 runs: the old ones)."""
    sw = cfg.get('switches') or {}
    return configure_run(alat_mode=sw.get('alat_mode', 'hard'),
                         plant_mode=sw.get('plant_mode', 'mismatch'),
                         warm_start_mode=sw.get('warm_start_mode', 'shifted'),
                         solver_profile=sw.get('solver_profile', 'current'))


def load_actor(run: Path, step: int):
    cfg = json.loads((run / 'run_config.json').read_text())
    a = cfg['trainer']['actor']
    kwargs = run_controller_kwargs(cfg)
    env = make_env()
    mlp = a['mlp']
    acfg = HierachicalMPCActorConfig(
        noise=a['noise'], extractor_name=a['extractor_name'],
        mlp=MlpConfig(hidden_dims=tuple(mlp['hidden_dims']) if mlp['hidden_dims'] else None,
                      activation=mlp['activation'], weight_init=mlp['weight_init'],
                      batchnorm=mlp['batchnorm']),
        distribution_name=a['distribution_name'], distribution_kwargs=a['distribution_kwargs'],
        residual=a['residual'], entropy_correction=a['entropy_correction'])
    pi = HierachicalMPCActor(acfg, env.observation_space, env.action_space,
                             make_controller(**kwargs))
    pi.load_state_dict(torch.load(run / 'ckpts' / f'{step}_pi.ckpt', weights_only=False))
    pi.eval()
    risk = None
    if (run / 'ckpts' / f'{step}_risk.ckpt').is_file():
        risk = RiskModel(env.observation_space, pi.controller.param_space)
        risk.load_state_dict(torch.load(run / 'ckpts' / f'{step}_risk.ckpt', weights_only=False))
        risk.eval()
    env.close()
    return pi, risk, kwargs, cfg


def pick_step(run: Path, which: str) -> int:
    vals = sorted((json.loads(p.read_text()) for p in run.glob('validation_*.json')),
                  key=lambda v: v['timestamp'])
    have = {int(p.name.split('_')[0]) for p in (run / 'ckpts').glob('*_pi.ckpt')}
    vals = [annotate_acceptance(v) for v in vals if v['timestamp'] in have]
    if not vals:
        raise SystemExit(f'{run}: no validation with a saved actor checkpoint')
    if which == 'last':
        return vals[-1]['timestamp']
    if which == 'chosen':
        return min(vals, key=hard_max_acceptance_key)['timestamp']
    return int(which)


def run_test_set(kwargs, policy=None, mu=None):
    controller = policy.controller if policy is not None else make_controller(**kwargs)
    fallback = Fallback(kwargs, make_env().unwrapped.cfg)
    laps, trajs = [], []
    for scales in TEST_PERTURBATIONS:
        for seed in TEST_SEEDS:
            env = make_perturbed_env(scales, None if seed == 0 else INIT_JITTER, seed=seed)
            result, traj = rollout(controller, mu=mu if mu is not None else MU_DEFAULT,
                                   policy=policy, fallback=fallback, env=env, seed=seed)
            result.update(scales=list(scales), seed=seed)
            annotate_acceptance(result)
            laps.append(result)
            trajs.append(traj)
            print(f"  {scales} seed={seed}: steps={result['steps']} "
                  f"lap={result['lap_time_interp_s']} a_lat_viol={result['a_lat_violations']} "
                  f"acceptable_hard_max={result['is_acceptable_hard_max']} mu={result['mu']:.4f}", flush=True)
    return laps, trajs


def consistency(trajs) -> dict:
    """mu(s) profiles on a common arc-length grid; correlation and spread across laps."""
    profiles = []
    for traj in trajs:
        s = np.array([float(r['x0']) for r in traj])
        mu = np.array([float(r['mu']) for r in traj])
        on = s > 0
        if on.sum() < 10:
            continue
        s_on, mu_on = s[on], mu[on]
        order = np.argsort(s_on)
        profiles.append((s_on[order], mu_on[order]))
    if len(profiles) < 2:
        return dict(laps=len(profiles))
    lo = max(p[0][0] for p in profiles)
    hi = min(p[0][-1] for p in profiles)
    grid = np.linspace(lo, hi, PROFILE_GRID)
    M = np.array([np.interp(grid, s, m) for s, m in profiles])
    std_at_s = float(M.std(axis=0).mean())
    corr = []
    for i in range(len(M)):
        for j in range(i + 1, len(M)):
            if M[i].std() > 1e-12 and M[j].std() > 1e-12:
                corr.append(float(np.corrcoef(M[i], M[j])[0, 1]))
    return dict(laps=len(profiles), s_range=[float(lo), float(hi)],
                mean_pairwise_profile_corr=float(np.mean(corr)) if corr else float('nan'),
                mean_across_lap_std_at_s=std_at_s,
                mean_within_lap_std=float(M.std(axis=1).mean()))


def input_sensitivity(pi, traj) -> dict:
    """mean |d mu / d x_i| * std(x_i) along one lap, for each actor input (no solver)."""
    obs_dim = len([k for k in traj[0] if k.startswith('x') and k[1:].isdigit()])
    X = np.array([[float(r[f'x{i}']) for i in range(obs_dim)] for r in traj
                  if float(r['x0']) > 0], dtype=np.float32)
    out = {}
    with torch.no_grad():
        for i, name in ACTOR_INPUTS.items():
            if i >= X.shape[1]:
                continue
            sd = float(X[:, i].std())
            h = 0.01 * sd if sd > 1e-9 else 1e-3
            Xp, Xm = X.copy(), X.copy()
            Xp[:, i] += h
            Xm[:, i] -= h
            mp = pi(torch.from_numpy(Xp), deterministic=True, only_param=True).param[:, 0].numpy()
            mm = pi(torch.from_numpy(Xm), deterministic=True, only_param=True).param[:, 0].numpy()
            d = (mp - mm) / (2 * h)
            out[name] = dict(input_std=sd, mean_abs_dmu_dx=float(np.abs(d).mean()),
                             scaled=float(np.abs(d).mean() * sd))
    return out


def risk_response(risk, traj) -> dict:
    obs_dim = len([k for k in traj[0] if k.startswith('x') and k[1:].isdigit()])
    X = torch.tensor([[float(r[f'x{i}']) for i in range(obs_dim)] for r in traj
                      if float(r['x0']) > 0], dtype=torch.float32)
    out = {}
    with torch.no_grad():
        for mu in RISK_PROBE_MUS:
            p = risk(X, torch.full((len(X), 1), float(mu)))
            out[f'{mu:.3f}'] = dict(mean=float(p.mean()), p90=float(torch.quantile(p, 0.9)))
    means = [out[f'{m:.3f}']['mean'] for m in RISK_PROBE_MUS]
    out['monotone_in_mu'] = bool(all(b >= a - 1e-6 for a, b in zip(means, means[1:])))
    return out


def summarise(laps) -> dict:
    done = [l for l in laps if l['completion']]
    ok = [l for l in laps if l['is_acceptable_hard_max']]
    lt = lambda ls: [l['lap_time_interp_s'] for l in ls if l['lap_time_interp_s']]
    return dict(
        laps=len(laps), completion_rate=len(done) / len(laps), acceptable_rate=len(ok) / len(laps),
        off_track=sum(bool(l['violation']) for l in laps),
        timeouts=sum(bool(l['timeout']) for l in laps),
        laps_with_a_lat_violation=sum(l['a_lat_violations'] > 0 for l in laps),
        a_lat_violation_steps=int(sum(l['a_lat_violations'] for l in laps)),
        max_abs_a_lat=float(max(l['max_abs_a_lat'] for l in laps)),
        nominal_violation_laps=sum(l['nominal_boundary_steps'] > 0 for l in laps),
        nominal_boundary_steps=int(sum(l['nominal_boundary_steps'] for l in laps)),
        nominal_boundary_fraction_mean=float(np.mean(
            [l['nominal_boundary_fraction'] for l in laps])),
        max_abs_n=float(max(l['max_abs_n'] for l in laps)),
        max_hard_boundary_excess=float(max(l['hard_boundary_excess'] for l in laps)),
        hard_boundary_violation_laps=sum(l['hard_boundary_excess'] > 0 for l in laps),
        solver_failures=int(sum(l['solver_failures'] for l in laps)),
        fallbacks=int(sum(l['fallback_count'] for l in laps)),
        max_kkt_stat=float(max(l['max_kkt_stat'] for l in laps)),
        lap_time_mean_completed=float(np.mean(lt(done))) if lt(done) else None,
        lap_time_mean_acceptable=float(np.mean(lt(ok))) if lt(ok) else None,
        lap_time_nominal=next((l['lap_time_interp_s'] for l in laps
                               if l['scales'] == [1.0, 1.0, 1.0] and l['seed'] == 0), None),
        mu_mean=float(np.mean([l['mu'] for l in laps])),
        mu_phase_spread_mean=float(np.nanmean([l.get('mu_phase_spread', np.nan) for l in laps])),
        mu_rate_mean=float(np.nanmean([l.get('mu_rate_mean', np.nan) for l in laps])),
        mu_phase_means={p: float(np.nanmean([l.get(f'mu_{p}', np.nan) for l in laps]))
                        for p in PHASE_NAMES})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', nargs='?', default=None)
    p.add_argument('--step', default='chosen')
    p.add_argument('--fixed-mu', type=float, default=None)
    p.add_argument('--out', default=None,
                   help="fixed-mu output dir under OUTPUT (default eval_fixed/mu<mu>); R1: 'r1/eval_fixed/...'")
    add_run_arguments(p)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.fixed_mu is not None:
        rel = args.out or f'eval_fixed/mu{args.fixed_mu:.10g}'
        out = OUTPUT / rel
        switches = configure_run(alat_mode=args.alat_mode, plant_mode=args.plant_mode,
                                 warm_start_mode=args.warm_start_mode,
                                 solver_profile=args.solver_profile, log_file=log_file_for(rel))
        # mu_default only sets the (unused) default parameter; the solve uses mu itself
        kwargs = controller_kwargs(mu_bounds=MU_BOX_SCAN, mu_default=MU_START,
                                   warm_start_mode=switches['warm_start_mode'],
                                   solver_profile=switches['solver_profile'])
        laps, trajs = run_test_set(kwargs, mu=args.fixed_mu)
        extra, label = dict(switches=switches, controller=kwargs), f'fixed mu={args.fixed_mu}'
    else:
        run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
        cfg0 = json.loads((run / 'run_config.json').read_text())
        switches = apply_run_switches(cfg0)
        configure_run(log_file=log_file_for(str(run.relative_to(OUTPUT))))
        step = pick_step(run, args.step)
        out = run / f'eval_{step}'
        pi, risk, kwargs, cfg = load_actor(run, step)
        laps, trajs = run_test_set(kwargs, policy=pi)
        nominal = trajs[0]
        val = json.loads((run / f'validation_{step}.json').read_text())
        extra = dict(step=step, config=cfg.get('group'), actor=(cfg.get('actor') or {}).get('kind'),
                     switches=switches, actor_terms=cfg.get('actor_terms', 'all'),
                     reproduces_validation=bool(abs((laps[0]['score'] or 0) - val['score']) < 1e-6),
                     # the exact lap-mean mu of the nominal-start lap, for the same-mean control
                     nominal_lap_mu_mean=float(laps[0]['mu']),
                     validation_score=val['score'], nominal_score=laps[0]['score'],
                     sensitivity=input_sensitivity(pi, nominal),
                     risk=risk_response(risk, nominal) if risk is not None else None)
        label = f'{run.name} @ {step}'
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(label=label, test_perturbations=[list(x) for x in TEST_PERTURBATIONS],
                   test_seeds=list(TEST_SEEDS), init_jitter=list(INIT_JITTER),
                   **summarise(laps), consistency=consistency(trajs), **extra)
    save_json(out / 'summary.json', summary)
    save_csv(out / 'laps.csv', [{k: v for k, v in l.items() if not isinstance(v, (dict, list))}
                                | dict(scales=str(l['scales'])) for l in laps])
    print(json.dumps(summary, indent=2), flush=True)
    log(f'stage 3 扰动测试集评估（{label}）',
        f"{len(laps)} 圈（{len(TEST_PERTURBATIONS)} 组 plant × {len(TEST_SEEDS)} 个起点）："
        f"可接受 {100*summary['acceptable_rate']:.0f}%，完赛 {100*summary['completion_rate']:.0f}%，"
        f"越界 {summary['off_track']}，a_lat 超限 {summary['a_lat_violation_steps']} 步，"
        f"可接受圈均圈时 {summary['lap_time_mean_acceptable']}。\n\n产物：`{out.relative_to(OUTPUT)}/`")


if __name__ == '__main__':
    main()
