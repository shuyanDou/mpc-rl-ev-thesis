"""Stage 1 gate: may the actor be released yet? (plan 7, last paragraph)

The plan lists four conditions before actor updates are allowed. This script turns each into a
number read off the run's own logs, so "the critic can now see the cliff" is a verdict rather
than an impression:

    1. the failure buffer holds tens of INDEPENDENT failure terminals
    2. every critic batch sees boundary samples
    3. Q on violation states has left the wrong scale (~-10) and moved toward its target (~-580)
    4. Q on normal states has not collapsed toward the cliff while doing so

plus the plan's separate requirement that the risk head works on a HELD-OUT boundary set.

Run:  python stage1_report.py <run-name> [<run-name> ...]
"""
from common import *
import argparse
import csv

# plan 7: "几十个独立失败终点" -- tens. 20 is the smallest number that reads as "tens".
MIN_INDEPENDENT_FAILURES = 20
# exp10's measured failure: Q_violation = -12.78 against a target of -581.75. "Left the wrong
# scale" is defined as closing at least half of that gap, which is a low bar on purpose: the
# question at this stage is whether the signal arrives at all, not whether it has converged.
GAP_CLOSED_FRACTION = 0.5
EXP10_Q_VIOLATION = -12.78
EXP10_TARGET_VIOLATION = -581.75
# check 4: Q_nonterminal within 10% of its own Bellman target, and at least half of the
# normal-vs-violation gap in the targets represented in Q.
TRACK_TOLERANCE = 0.10
MIN_SEPARATION = 0.5
# R1 section 6: the critic may only release the actor if it RANKS nearby mu like the truth.
MIN_SIGN_AGREEMENT = 0.70           # on non-flat local states (probe_critic.py --mc)
MAX_LOWER_BOUND_ARGMAX = 0.25       # fraction of states whose critic argmax is the box floor
MAX_LOW_PREFERENCE_EXCESS = 0.30    # critic's P(prefer 0.03 over 0.09) minus the truth's
EDGE_MARGIN = 0.10                  # Q-only run: final greedy mu must stay 10% of the box inside


def read_csv(path):
    if not path.is_file():
        return []
    with path.open() as f:
        return [{k: (float(v) if v not in ('', 'nan', 'None') else float('nan'))
                 for k, v in r.items()} for r in csv.DictReader(f)]


def finite(rows, key):
    return [r[key] for r in rows if key in r and r[key] == r[key]]


def offline_holdout(run: Path, cfg: dict) -> list[tuple[int, dict]]:
    """Held-out risk metrics per saved risk checkpoint, recomputed from disk.

    Runs launched before smoke.py's validate() fix emitted the held-out AUROC in a second val
    report, whose keys the CSV logger dropped (header frozen on the first call). The split is
    deterministic (``split_holdout_by_episode`` on the prefill buffer), so it is rebuilt exactly.
    """
    from boundary import StratifiedReplayBuffer, RiskModel, split_holdout_by_episode, risk_metrics
    pf = Path((cfg.get('prefill') or {}).get('path', ''))
    if not (pf / 'prefill_buffer.ckpt').is_file():
        return []
    buf = StratifiedReplayBuffer(200_000, torch.device('cpu'), torch.float32)
    buf.load_state_dict(torch.load(pf / 'prefill_buffer.ckpt', weights_only=False))
    held = split_holdout_by_episode(buf, HOLDOUT_EVERY)
    if not held:
        return []
    obs = torch.tensor(np.stack([d[0] for d in held]), dtype=torch.float32)
    mu = torch.tensor([[float(d[7]['mu_sampled'])] for d in held], dtype=torch.float32)
    y = torch.tensor([[float(d[7]['risk_label'])] for d in held], dtype=torch.float32)
    env = make_env()
    box = gym.spaces.Box(low=np.array([cfg['mu_box_used'][0]], dtype=np.float32),
                         high=np.array([cfg['mu_box_used'][1]], dtype=np.float32))
    out = []
    for ck in sorted((run / 'ckpts').glob('*_risk.ckpt'), key=lambda q: int(q.name.split('_')[0])):
        risk = RiskModel(env.observation_space, box)
        risk.load_state_dict(torch.load(ck, weights_only=False))   # carries its own mu scaling
        with torch.no_grad():
            out.append((int(ck.name.split('_')[0]), risk_metrics(risk.logits(obs, mu), y)))
    env.close()
    return out


def r1_checks(out, check, probe_path, qonly_run):
    """Gate 6-8 (R1 section 6): critic ranking vs rollouts, no floor bias, Q-only stays inside."""
    pr = json.loads(Path(probe_path).read_text()) if probe_path and Path(probe_path).is_file() else None
    mc = (pr or {}).get('monte_carlo')
    if mc:
        loc = mc['local']
        check('6 critic ranks nearby mu like the rollouts (non-flat local states)',
              loc['sign_agreement'] is not None and loc['sign_agreement'] >= MIN_SIGN_AGREEMENT
              and (loc['corr'] or -1) > 0,
              f"sign agreement {loc['sign_agreement']} on {loc['non_flat']}/{loc['states']} non-flat "
              f"states (need >= {MIN_SIGN_AGREEMENT}), corr {loc['corr']} (need > 0); "
              f"continuation={mc['continuation']}, soft={mc['soft_return']}, "
              f"{mc['rollouts_per_state']} rollouts/state, h={mc['local_h']}.")
    else:
        check('6 critic ranks nearby mu like the rollouts (non-flat local states)', False,
              f'no probe with --mc given ({probe_path})')
    if pr:
        allg = pr['groups']['all']
        glob_ = (mc or {}).get('global_') or {}
        excess = ((glob_.get('critic_prefers_first') or 0) - (glob_.get('truth_prefers_first_non_flat') or 0)
                  if glob_ else None)
        check('7 no systematic bias toward the lower mu bound',
              allg['fraction_argmax_at_lower_bound'] <= MAX_LOWER_BOUND_ARGMAX
              and (excess is None or excess <= MAX_LOW_PREFERENCE_EXCESS),
              f"critic argmax at the box floor on {allg['fraction_argmax_at_lower_bound']:.2f} of "
              f"{allg['n']} states (need <= {MAX_LOWER_BOUND_ARGMAX}); prefers 0.03 over 0.09 on "
              f"{glob_.get('critic_prefers_first')} vs truth {glob_.get('truth_prefers_first_non_flat')} "
              f"(excess {excess}, need <= {MAX_LOW_PREFERENCE_EXCESS}).")
    else:
        check('7 no systematic bias toward the lower mu bound', False, 'no probe given')
    q = Path(qonly_run) if qonly_run else None
    if q is not None and not q.is_dir():
        q = OUTPUT / qonly_run
    if q is not None and q.is_dir():
        qcfg = json.loads((q / 'run_config.json').read_text())
        vals = sorted((json.loads(f.read_text()) for f in q.glob('validation_*.json')),
                      key=lambda v: v['timestamp'])
        lo, hi = qcfg['mu_box_used']
        m = vals[-1]['mu']
        inside = lo + EDGE_MARGIN * (hi - lo) <= m <= hi - EDGE_MARGIN * (hi - lo)
        timeouts = sum(bool(v['timeout']) for v in vals)
        check('8 Q-only short run neither times out nor hugs a box edge',
              inside and timeouts == 0 and qcfg.get('actor_terms') == 'q_only',
              f"{q.name}: actor_terms={qcfg.get('actor_terms')}, {vals[-1]['timestamp']} steps, "
              f"final greedy mu {m:.4f} in [{lo}, {hi}] (must stay {EDGE_MARGIN:.0%} inside), "
              f"timeouts {timeouts}/{len(vals)} validations.")
    else:
        check('8 Q-only short run neither times out nor hugs a box edge', False,
              f'no Q-only run given ({qonly_run})')


def report(run: Path, probe: str | None = None, qonly: str | None = None, r1: bool = False) -> dict:
    grad = read_csv(run / 'gradient_log.csv')
    val = read_csv(run / 'val_log.csv')
    cfg = json.loads((run / 'run_config.json').read_text())
    pf = cfg.get('prefill') or {}
    out = {'run': run.name, 'updates': len(grad), 'checks': []}

    def check(name, ok, detail):
        out['checks'].append(dict(name=name, ok=bool(ok), detail=detail))

    if r1:
        qn, tn = finite(grad, 'Q_nonterminal'), finite(grad, 'target_nonterminal')
        if qn and tn:
            n = max(1, len(qn) // 10)
            qn1, tn1 = float(np.mean(qn[-n:])), float(np.mean(tn[-n:]))
            track = abs(qn1 - tn1) / max(1e-9, abs(tn1))
            check('4 Q on normal states tracks its Bellman target', track < TRACK_TOLERANCE,
                  f'Q_nonterminal {qn1:.2f} vs target {tn1:.2f} ({100*track:.1f}% off, need < '
                  f'{100*TRACK_TOLERANCE:.0f}%) over the last 10% of {len(qn)} updates.')
        else:
            check('4 Q on normal states tracks its Bellman target', False, 'not logged')
        r1_checks(out, check, probe, qonly)
        out['passed'] = all(c['ok'] for c in out['checks'])
        return out

    # 1 -- independent failures available at all
    indep = pf.get('independent_violation_terminals')
    check('1 failure buffer holds tens of INDEPENDENT failure terminals',
          indep is not None and indep >= MIN_INDEPENDENT_FAILURES,
          f'{indep} independent off-track terminals in the prefill '
          f'(need >= {MIN_INDEPENDENT_FAILURES}); exp10 had 1 in its whole 2k run. '
          f'Risk events incl. grip: {pf.get("risk_events")} steps from '
          f'{pf.get("independent_event_episodes")} independent episodes/branches. '
          f'Held out for evaluation: {pf.get("holdout_transitions")} transitions '
          f'(1 episode in {pf.get("holdout_every")}).')

    # 2 -- every batch actually contains boundary samples
    f_frac = finite(grad, 'batch_failure')
    nb_frac = finite(grad, 'batch_near_boundary')
    bs = finite(grad, 'batch_size')
    if f_frac and bs:
        mean_f = float(np.mean(f_frac)); mean_nb = float(np.mean(nb_frac or [0]))
        empty = float(np.mean([x == 0 for x in f_frac]))
        check('2 every critic batch sees boundary samples',
              empty == 0.0,
              f'failure samples per batch: mean {mean_f:.2f} of {np.mean(bs):.0f} '
              f'({100*mean_f/np.mean(bs):.2f}%, exp10: 0.02%); near-boundary mean {mean_nb:.2f}; '
              f'batches with ZERO failure samples: {100*empty:.1f}%')
    else:
        check('2 every critic batch sees boundary samples', False, 'no batch composition logged')

    # 3 -- Q on violation states moves toward its target
    qv = finite(grad, 'Q_violation'); tv = finite(grad, 'target_violation')
    if qv and tv:
        n = max(1, len(qv) // 10)
        q0, q1 = float(np.mean(qv[:n])), float(np.mean(qv[-n:]))
        t1 = float(np.mean(tv[-n:]))
        gap0, gap1 = abs(q0 - t1), abs(q1 - t1)
        closed = 1.0 - gap1 / gap0 if gap0 > 0 else 0.0
        check('3 Q on violation states moves toward its Bellman target',
              closed >= GAP_CLOSED_FRACTION,
              f'Q_violation {q0:.2f} -> {q1:.2f} against target {t1:.2f}; '
              f'gap {gap0:.2f} -> {gap1:.2f} ({100*closed:.1f}% closed, need '
              f'>= {100*GAP_CLOSED_FRACTION:.0f}%). exp10 ended at {EXP10_Q_VIOLATION} vs '
              f'{EXP10_TARGET_VIOLATION} (0% closed, and it never had the samples to close it).')
    else:
        check('3 Q on violation states moves toward its Bellman target', False,
              f'Q_violation finite in {len(qv)} of {len(grad)} updates -- '
              'the batches contained no violation samples')

    # 4 -- and normal states are not destroyed in the process.
    # The first version flagged |Q_nonterminal| growing more than 10x over the run. That measures
    # learning, not collapse: the critic starts at ~0, and the true discounted return-to-go of a
    # mu~0.05 lap (~-6.9 per step, gamma 0.995, 50-90 steps left) is -340..-600, so a correct
    # critic MUST grow by ~10x. "Collapse" in plan 7's sense is normal states dragged to the cliff
    # value, which shows as (a) Q_nonterminal no longer tracking its own Bellman target, or (b)
    # the normal-vs-violation gap closing in Q while it stays open in the targets.
    qn, tn = finite(grad, 'Q_nonterminal'), finite(grad, 'target_nonterminal')
    if qn and tn and qv and tv:
        n = max(1, len(qn) // 10)
        qn1, tn1 = float(np.mean(qn[-n:])), float(np.mean(tn[-n:]))
        m = max(1, len(qv) // 10)
        qv1, tv1 = float(np.mean(qv[-m:])), float(np.mean(tv[-m:]))
        track = abs(qn1 - tn1) / max(1e-9, abs(tn1))
        sep_q, sep_t = qn1 - qv1, tn1 - tv1
        sep = sep_q / sep_t if sep_t > 0 else float('nan')
        check('4 Q on normal states has not collapsed toward the cliff',
              track < TRACK_TOLERANCE and sep >= MIN_SEPARATION,
              f'Q_nonterminal {qn1:.2f} vs its target {tn1:.2f} ({100*track:.1f}% off, need '
              f'< {100*TRACK_TOLERANCE:.0f}%); normal-minus-violation gap in Q {sep_q:.2f} vs in the '
              f'targets {sep_t:.2f} ({sep:.2f} of it represented, need >= {MIN_SEPARATION}). '
              f'Growth from the untrained start ({qn[0]:.2f}) is expected, not a failure.')
    else:
        check('4 Q on normal states has not collapsed toward the cliff', False,
              'Q_nonterminal / Q_violation or their targets not logged')

    # 5 -- the risk head on data it never trained on
    auroc_h = finite(val, 'holdout_risk_auroc')
    rec_h = finite(val, 'holdout_risk_recall')
    source = 'val_log.csv'
    if not auroc_h:
        off = offline_holdout(run, cfg)
        auroc_h = [m['risk_auroc'] for _, m in off if m['risk_auroc'] == m['risk_auroc']]
        rec_h = [m['risk_recall'] for _, m in off if m['risk_recall'] == m['risk_recall']]
        out['holdout_by_checkpoint'] = [dict(step=st, **m) for st, m in off]
        source = 'recomputed from the risk checkpoints'
    auroc_t = finite(grad, 'risk_auroc')
    if auroc_h:
        check('5 risk head separates the boundary on HELD-OUT episodes',
              auroc_h[-1] > 0.7,
              f'held-out AUROC {auroc_h[0]:.3f} -> {auroc_h[-1]:.3f} (need > 0.700), '
              f'recall {rec_h[-1] if rec_h else float("nan"):.3f}; '
              f'training-batch AUROC {np.mean(auroc_t[-10:]) if auroc_t else float("nan"):.3f}. '
              f'A large train/held-out gap means it memorised laps, not the boundary. '
              f'(source: {source})')
    else:
        check('5 risk head separates the boundary on HELD-OUT episodes', False,
              'no held-out AUROC logged (was --prefill given, and is the risk head enabled?)')

    if probe or qonly:
        r1_checks(out, check, probe, qonly)
    out['passed'] = all(c['ok'] for c in out['checks'])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--probe', default=None, help='probe_critic.py JSON (with --mc) for gates 6/7')
    p.add_argument('--qonly', default=None, help='a --actor-terms q_only short run for gate 8')
    p.add_argument('--r1', action='store_true',
                   help='R1 critic-only gate: no risk head / prefill, so gates 4 (tracking), 6, 7, 8')
    p.add_argument('--doc', default=None, help='markdown destination (default docs/05_stage1_gate.md)')
    args = p.parse_args()
    reports = []
    for name in args.runs:
        run = Path(name) if Path(name).is_dir() else OUTPUT / name
        r = report(run, args.probe, args.qonly, args.r1)
        reports.append(r)
        print(f"\n=== {r['run']}  ({r['updates']} updates)  "
              f"{'READY to release the actor' if r['passed'] else 'NOT ready'} ===")
        for c in r['checks']:
            print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}\n        {c['detail']}")
    gate_json = (Path(args.doc).with_suffix('.json') if args.doc else OUTPUT / 'stage1_gate.json')
    save_json(gate_json, reports)
    lines = ['# Stage 1 门禁：critic/risk 预训练后是否可以放开 actor', '',
             '计划（plan 7 末段）列了四个条件，外加风险头在 held-out 边界集上的表现。', '']
    for r in reports:
        lines += [f"## {r['run']}（{r['updates']} 次更新）— "
                  f"**{'可以放开 actor' if r['passed'] else '尚不可放开'}**", '',
                  '| 条件 | 结论 | 数字 |', '|---|---|---|']
        for c in r['checks']:
            lines.append(f"| {c['name']} | {'PASS' if c['ok'] else '**FAIL**'} | {c['detail']} |")
        lines.append('')
    doc = Path(args.doc) if args.doc else OUTPUT / 'docs' / '05_stage1_gate.md'
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text('\n'.join(lines) + '\n')
    print(f"\n-> {doc}")


if __name__ == '__main__':
    main()
