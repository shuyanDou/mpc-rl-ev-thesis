"""Plan 12: the sensitivity audit redone on the states a TRAINED policy actually visits.

``audit.py`` (exp10's section-20 audit) probes six hand-picked states of fixed-mu baseline laps.
Plan 12 asks the question again once the state actor exists: along the lap the policy really
drives, at the mu it really chose in each state, does the analytic du/dmu the actor is trained
through agree with finite differences -- and does the actor mask catch the states where it
does not?

Method, for one validation lap (``validation_<step>.csv`` of a run):

1. Re-drive the lap OPEN-LOOP IN MU: fresh env and controller, the recorded mu_t at every step,
   the same fallback. The MPC is a deterministic function of (state, mu, warm start), so this
   reproduces the validation trajectory without loading the actor; the largest state deviation
   from the recorded lap is reported so that claim is checked, not assumed.
2. At every step: the analytic du/dmu from the backward solver against central differences at
   ``EPSILONS``, each side solved from an independent deepcopy of the SAME warm start on its own
   solver (exactly audit.py's protocol). exp10 found eps <= 3e-5 measures solver noise
   (tol_stat = 1e-4), so only the two reliable epsilons are used.
3. Per step: cosine, relative error, which soft constraints are active, KKT residual, and the
   ``both_active`` flag the trainer's optional mask uses.

Each step is graded into exactly one class before any direction is counted:

    flat        both analytic and FD norms below FLAT_NORM -- du/dmu ~ 0, a cosine means nothing
    nonsmooth   the two finite differences disagree with EACH OTHER (FD_CONSISTENT_*). u(mu) has a
                kink or a jump inside +-1e-3 -- an active-set or solver-path switch -- so no
                derivative exists to compare against, and the FD is dominated by the jump
    smooth      the FD is self-consistent, i.e. a trustworthy ground truth; only these steps are
                graded usable / wrong-direction

Without that split (first version of this script) the lap at mu=0.05 looked 12.8% "wrong
direction", but 10 of those 12 steps had FDs that changed by up to 100x between the two epsilons.

The verdict answers plan 12's two questions with numbers:
    * how often is the gradient usable / pointing the wrong way on the policy's own states,
      split by mu and by track phase (exp10 at fixed mu: 10.7% of rows wrong-direction);
    * does the mask (status + finiteness + KKT [+ both_active]) remove the wrong-direction
      steps, i.e. its recall and precision against the finite-difference ground truth.

Run:  python audit_policy.py <run> [--step last|best|<int>]
"""
from common import *
from audit import active_constraint_summary
from instrumented_trainer import simultaneous_active
from copy import deepcopy
import argparse
import csv

EPSILONS = (1e-3, 3e-4)
# exp10's section-20 usability bar, kept identical so the two audits are comparable.
USABLE_COSINE, USABLE_REL_ERR = 0.9, 0.2
# Below this norm on BOTH sides du/dmu is legitimately ~0 and its cosine is noise, not a sign.
FLAT_NORM = 1e-2
# The two finite differences agree with each other (so the map is smooth at this scale) iff
# their directions agree and their difference is small relative to the larger of them.
FD_CONSISTENT_COSINE, FD_CONSISTENT_REL = 0.9, 0.5


def pick_validation(run: Path, which: str) -> int:
    steps = sorted(int(p.stem.split('_')[1]) for p in run.glob('validation_*.json'))
    if not steps:
        raise SystemExit(f'no validation_*.json in {run}')
    if which == 'last':
        return steps[-1]
    if which == 'best':
        vals = [annotate_acceptance(json.loads(
            (run / f'validation_{s}.json').read_text())) for s in steps]
        return min(vals, key=hard_max_acceptance_key)['timestamp']
    return int(which)


def run_lap(run: Path, step: int) -> tuple[dict, list[dict]]:
    """Controller kwargs and the recorded validation lap of a training run."""
    kwargs = dict(json.loads((run / 'run_config.json').read_text())['controller'])
    with (run / f'validation_{step}.csv').open() as f:
        return kwargs, list(csv.DictReader(f))


def baseline_lap(mu: float) -> tuple[dict, list[dict]]:
    """Controller kwargs and the recorded lap of one fixed-mu baseline scan point."""
    base = OUTPUT / 'baseline_dt010_n20_reward600'
    cfg = json.loads((base / 'config.json').read_text())
    kwargs = {k: cfg[k] for k in ('solver', 'n', 'horizon', 'tol', 'rate_scale', 'exact',
                                  'mu_bounds')}
    with (base / f'trajectory_mu{mu:.4f}.csv').open() as f:
        return kwargs, list(csv.DictReader(f))


def audit_lap(kwargs: dict, recorded: list[dict]) -> tuple[list[dict], dict]:
    kwargs = dict(kwargs)
    kwargs['mu_bounds'] = tuple(kwargs['mu_bounds'])
    kwargs['threads'] = 1
    n_h = int(kwargs['n'])
    obs_dim = len([k for k in recorded[0] if k.startswith('x') and k[1:].isdigit()])
    phases = classify_phases(recorded)

    env = make_env()
    drive = make_controller(**kwargs)
    analytic = make_controller(**kwargs)
    fd = {sign: make_controller(**kwargs) for sign in (-1, 1)}
    fallback = Fallback(kwargs, env.unwrapped.cfg)
    obs, _ = env.reset(seed=0)
    ctx = None
    rows, max_state_dev, max_u_dev = [], 0.0, 0.0
    for t, rec in enumerate(recorded):
        max_state_dev = max(max_state_dev, max(abs(float(obs[i]) - float(rec[f'x{i}']))
                                               for i in range(obs_dim)))
        mu = float(rec['mu'])
        prior = deepcopy(ctx)
        ob = torch.tensor(obs, dtype=torch.float32)[None]

        ctx_a, u_a = analytic(ob, torch.tensor([[mu]], dtype=torch.float32, requires_grad=True),
                              ctx=deepcopy(prior))
        jac = analytic.jacobian_action_param(ctx_a)[0, :, 0]
        ja = np.asarray(jac[:2], dtype=np.float64)
        status_a = int(np.asarray(ctx_a.status).reshape(-1)[0])
        res = solver_residuals(analytic)
        active = active_constraint_summary(ctx_a, n_h)
        both = bool(simultaneous_active(ctx_a, n_h)[0])
        row = dict(step=t + 1, phase=str(phases[t]), mu=mu, s=float(obs[0]), n=float(obs[1]),
                   v=float(obs[3]), status=status_a, kkt_stat=float(res[0]),
                   both_active=int(both), analytic_du0=float(ja[0]), analytic_du1=float(ja[1]),
                   analytic_norm=float(np.linalg.norm(ja)),
                   max_abs_a_lat=float(rec.get('max_abs_a_lat', 'nan')), **active)
        for eps in EPSILONS:
            acts, sts = [], []
            for sign in (-1, 1):
                with torch.no_grad():
                    c, a = fd[sign](ob, torch.tensor([[mu + sign * eps]], dtype=torch.float32),
                                    ctx=deepcopy(prior))
                acts.append(a.numpy()[0].astype(np.float64))
                sts.append(int(np.asarray(c.status).reshape(-1)[0]))
            g = (acts[1] - acts[0]) / (2 * eps)
            tag = f'{eps:.0e}'.replace('-0', '-')
            row[f'fd_du0_{tag}'], row[f'fd_du1_{tag}'] = float(g[0]), float(g[1])
            row[f'fd_norm_{tag}'] = float(np.linalg.norm(g))
            row[f'cosine_{tag}'] = float(np.dot(ja, g) / (np.linalg.norm(ja) * np.linalg.norm(g) + 1e-20))
            row[f'rel_err_{tag}'] = float(np.linalg.norm(ja - g) / (np.linalg.norm(g) + 1e-12))
            row[f'fd_status_ok_{tag}'] = int(sts[0] == 0 and sts[1] == 0)

        # the actual online step, on its own controller, exactly as validation drove it
        with torch.no_grad():
            ctx, u = drive(ob, torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
        status = int(np.asarray(ctx.status).reshape(-1)[0])
        u_np = u.numpy()[0].astype(np.float64)
        max_u_dev = max(max_u_dev, float(np.abs(u_np - u_a.detach().numpy()[0]).max()))
        u_np, ctx, fb = fallback.resolve(obs.copy(), status, u_np, ctx, ctx_before=prior)
        row['fallback_used'] = int(fb['fallback_used'])
        rows.append(row)
        obs, _, te, tr, _ = env.step(u_np)
        if te or tr:
            break
    env.close()
    replay = dict(recorded_steps=len(recorded), replayed_steps=len(rows),
                  max_state_deviation=max_state_dev,
                  max_action_deviation_audit_vs_drive=max_u_dev)
    return rows, replay


def classify(r: dict) -> str:
    """``flat`` / ``nonsmooth`` / ``smooth`` (see the module docstring)."""
    t0, t1 = (f'{e:.0e}'.replace('-0', '-') for e in EPSILONS)
    if r['analytic_norm'] < FLAT_NORM and r[f'fd_norm_{t0}'] < FLAT_NORM:
        return 'flat'
    if not (r[f'fd_status_ok_{t0}'] and r[f'fd_status_ok_{t1}']):
        return 'nonsmooth'
    g0 = np.array([r[f'fd_du0_{t0}'], r[f'fd_du1_{t0}']])
    g1 = np.array([r[f'fd_du0_{t1}'], r[f'fd_du1_{t1}']])
    big = max(np.linalg.norm(g0), np.linalg.norm(g1))
    cos = float(np.dot(g0, g1) / (np.linalg.norm(g0) * np.linalg.norm(g1) + 1e-20))
    rel = float(np.linalg.norm(g0 - g1) / (big + 1e-12))
    return 'smooth' if cos > FD_CONSISTENT_COSINE and rel < FD_CONSISTENT_REL else 'nonsmooth'


def verdict(rows: list[dict], replay: dict, tol: float) -> dict:
    tag = f'{EPSILONS[0]:.0e}'.replace('-0', '-')
    on = [r for r in rows if r['phase'] != 'launch']
    for r in rows:
        r['grade'] = classify(r)
    smooth = [r for r in on if r['grade'] == 'smooth']
    nonsmooth = [r for r in on if r['grade'] == 'nonsmooth']

    def usable(r):
        return any(r[f'cosine_{t}'] > USABLE_COSINE and r[f'rel_err_{t}'] < USABLE_REL_ERR
                   for t in (f'{e:.0e}'.replace('-0', '-') for e in EPSILONS))

    wrong = lambda r: r[f'cosine_{tag}'] < 0.0
    # The trainer's actor mask, reproduced: status, finiteness, KKT; both_active optional.
    base_keep = lambda r: (r['status'] == 0 and np.isfinite(r['analytic_norm'])
                           and (not np.isfinite(r['kkt_stat']) or r['kkt_stat'] <= tol))

    def mask_eval(keep):
        """Against two notions of 'bad': wrong direction on a smooth step, and any nonsmooth step."""
        bad = [r for r in smooth if wrong(r)]
        kept = [r for r in on if r['grade'] != 'flat' and keep(r)]
        return dict(
            smooth_wrong_direction=len(bad),
            smooth_wrong_direction_dropped=sum(1 for r in bad if not keep(r)),
            nonsmooth=len(nonsmooth),
            nonsmooth_dropped=sum(1 for r in nonsmooth if not keep(r)),
            dropped=sum(1 for r in on if r['grade'] != 'flat' and not keep(r)),
            kept=len(kept),
            kept_bad_fraction=(sum(1 for r in kept if r['grade'] == 'nonsmooth'
                                   or (r['grade'] == 'smooth' and wrong(r))) / max(1, len(kept))))

    def block(sel):
        sm = [r for r in sel if r['grade'] == 'smooth']
        return dict(n=len(sel),
                    nonsmooth_fraction=float(np.mean([r['grade'] == 'nonsmooth' for r in sel])) if sel else float('nan'),
                    smooth=len(sm),
                    usable_fraction_of_smooth=float(np.mean([usable(r) for r in sm])) if sm else float('nan'),
                    wrong_direction_fraction_of_smooth=float(np.mean([wrong(r) for r in sm])) if sm else float('nan'),
                    usable_fraction_of_all=float(np.mean([r['grade'] == 'smooth' and usable(r) for r in sel])) if sel else float('nan'),
                    both_active_fraction=float(np.mean([r['both_active'] for r in sel])) if sel else float('nan'))

    mu_bins = {'mu<0.070': lambda m: m < 0.070, '0.070<=mu<0.080': lambda m: 0.070 <= m < 0.080,
               'mu>=0.080': lambda m: m >= 0.080}
    graded = [r for r in on if r['grade'] != 'flat']
    return dict(
        replay=replay, epsilons=list(EPSILONS), reference_epsilon=EPSILONS[0],
        steps=len(rows), on_track=len(on),
        grades={g: sum(1 for r in on if r['grade'] == g) for g in ('flat', 'nonsmooth', 'smooth')},
        overall=block(graded),
        by_mu={k: block([r for r in graded if f(r['mu'])]) for k, f in mu_bins.items()},
        by_phase={p: block([r for r in graded if r['phase'] == p]) for p in PHASE_NAMES},
        mask_status_kkt=mask_eval(base_keep),
        mask_status_kkt_active_set=mask_eval(lambda r: base_keep(r) and not r['both_active']),
        exp10_reference='exp10 fixed-mu audit: 10.7% of 252 rows wrong-direction; usable 5/6, '
                        '4/6, 2/6 probe states at mu 0.05 / 0.080 / 0.085 (no smooth/nonsmooth split)',
        mu_range=[min(r['mu'] for r in rows), max(r['mu'] for r in rows)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', nargs='?', default=None)
    p.add_argument('--step', default='last', help="'last', 'best' or a validation step")
    p.add_argument('--baseline-mu', type=float, default=None,
                   help='audit a fixed-mu baseline scan lap instead of a run (whole-lap '
                        'counterpart of exp10\'s six-probe audit)')
    p.add_argument('--verdict-only', action='store_true',
                   help='recompute verdict.json from an existing rows.csv; no solver')
    args = p.parse_args()
    if args.baseline_mu is not None:
        run, step = OUTPUT / 'audit_policy_baseline', f'mu{args.baseline_mu:.4f}'
        out = run / step
        out.mkdir(parents=True, exist_ok=True)
        lap = lambda: baseline_lap(args.baseline_mu)
        tol = 1.01e-4
    else:
        run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
        step = pick_validation(run, args.step)
        out = run / f'audit_policy_{step}'
        out.mkdir(exist_ok=True)
        lap = lambda: run_lap(run, step)
        tol = float(json.loads((run / 'run_config.json').read_text()).get('kkt_mask_tol', 1.01e-4))
    if args.verdict_only:
        with (out / 'rows.csv').open() as f:
            rows = [{k: (v if k in ('phase', 'active_names', 'beyond_names') else float(v))
                     for k, v in r.items()} for r in csv.DictReader(f)]
        replay = json.loads((out / 'verdict.json').read_text())['replay']
    else:
        rows, replay = audit_lap(*lap())
    v = verdict(rows, replay, tol)
    save_csv(out / 'rows.csv', rows)
    save_json(out / 'verdict.json', v)
    print(json.dumps(v, indent=2), flush=True)
    o, m1, m2 = v['overall'], v['mask_status_kkt'], v['mask_status_kkt_active_set']
    log(f'plan 12 策略状态灵敏度审计（{run.name} @ {step}）',
        f"验证圈开环重放（μ 序列取自 validation_{step}.csv），最大状态偏差 "
        f"{replay['max_state_deviation']:.2e}。μ ∈ [{v['mu_range'][0]:.4f}, {v['mu_range'][1]:.4f}]。\n\n"
        f"- 分级 {v['grades']}：非光滑（两个 ε 的差分彼此不一致，u(μ) 在 ±1e-3 内有跳变）"
        f"{100*o['nonsmooth_fraction']:.1f}%\n"
        f"- 光滑步中：可用 {100*o['usable_fraction_of_smooth']:.1f}%，方向相反 "
        f"{100*o['wrong_direction_fraction_of_smooth']:.1f}%；both_active {100*o['both_active_fraction']:.1f}%\n"
        f"- mask（status+KKT）去掉光滑反向步 {m1['smooth_wrong_direction_dropped']}/{m1['smooth_wrong_direction']}、"
        f"非光滑步 {m1['nonsmooth_dropped']}/{m1['nonsmooth']}；加 active-set 后 "
        f"{m2['smooth_wrong_direction_dropped']}/{m2['smooth_wrong_direction']}、"
        f"{m2['nonsmooth_dropped']}/{m2['nonsmooth']}\n\n产物：`{out.relative_to(OUTPUT)}/`")


if __name__ == '__main__':
    main()
