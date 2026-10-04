"""Follow-up to probe_h_sweep.py: slopes along the mu direction, truth vs critic.

Reads <run>/h_sweep/summary.json (written by ``probe_h_sweep.py --aggregate``) and reports per h:

  * which action component mu moves (|du_derD|, |du_derDelta|, physical units);
  * the directional slope along u(mu) in the critic's input coordinates
        truth  dG / ||du||      critic  dQ / ||du||      (signed, median over states)
    -- if the critic only lacked RESOLUTION its slope would scatter around 0; a slope of fixed
    sign and roughly constant size across h is a BIAS;
  * linearity of the critic: dQ(h) / dQ(0.010) against h / 0.010, per state (median);
  * for states resolved in BOTH continuations, whether their sign agrees.

Run:  python probe_h_sweep_slopes.py r1/p2_critic_only
"""
from common import OUTPUT, save_json
from pathlib import Path
import argparse
import json
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--out-dir', default=None)
    args = p.parse_args()
    run = Path(args.run) if Path(args.run).is_dir() else OUTPUT / args.run
    d = Path(args.out_dir) if args.out_dir else run / 'h_sweep'
    rep = json.loads((d / 'summary.json').read_text())
    hs = rep[next(iter(rep))]['meta']['h_list']
    out = {}
    for tag, r in rep.items():
        ps = r['per_state']
        rows = []
        for h in hs:
            x = [s[f'h{h}'] for s in ps]
            du = np.array([np.abs(np.array(v['du_rate'])) for v in x])
            n = np.array([v['du_scaled'] for v in x])
            ok = n > 0
            g = np.array([v['dG'] for v in x])[ok] / n[ok]
            q = np.array([v['dQ'] for v in x])[ok] / n[ok]
            nf = np.array([not v['flat'] for v in x])[ok]
            q10 = np.array([s['h0.01']['dQ'] for s in ps])
            lin = np.array([v['dQ'] for v in x]) / np.where(np.abs(q10) > 1e-9, q10, np.nan)
            rows.append(dict(
                h=h, median_abs_du_derD=float(np.median(du[:, 0])), median_abs_du_derDelta=float(np.median(du[:, 1])),
                truth_slope_median=float(np.median(g)), truth_slope_median_non_flat=float(np.median(g[nf])) if nf.any() else None,
                critic_slope_median=float(np.median(q)),
                critic_slope_iqr=[float(np.quantile(q, .25)), float(np.quantile(q, .75))],
                critic_slope_negative=float(np.mean(q < 0)),
                critic_dQ_over_dQ010_median=float(np.nanmedian(lin)), h_over_010=h / 0.010))
        out[tag] = rows
        print(f'\n[{tag}]')
        print('| h | med |du_derD| | med |du_derDelta| | truth slope (all) | truth slope (non-flat) | critic slope | '
              'critic slope IQR | critic slope < 0 | dQ(h)/dQ(.01) vs h/.01 |')
        for t in rows:
            f = lambda v: 'n/a' if v is None else f'{v:+.3g}'
            print(f"| {t['h']:.3f} | {t['median_abs_du_derD']:.3g} | {t['median_abs_du_derDelta']:.2g} | "
                  f"{f(t['truth_slope_median'])} | {f(t['truth_slope_median_non_flat'])} | {f(t['critic_slope_median'])} | "
                  f"[{t['critic_slope_iqr'][0]:+.3g}, {t['critic_slope_iqr'][1]:+.3g}] | {t['critic_slope_negative']:.2f} | "
                  f"{t['critic_dQ_over_dQ010_median']:.2f} vs {t['h_over_010']:.1f} |")
    if {'det', 'stoch'} <= set(rep):
        by = {tag: {s['j']: s for s in rep[tag]['per_state']} for tag in ('det', 'stoch')}
        both = sorted(set(by['det']) & set(by['stoch']))
        cons = []
        for h in hs:
            pairs = [(by['det'][j][f'h{h}'], by['stoch'][j][f'h{h}']) for j in both]
            pairs = [(a, b) for a, b in pairs if not a['flat'] and not b['flat']]
            cons.append(dict(h=h, resolved_in_both=len(pairs),
                             sign_agreement=float(np.mean([np.sign(a['dG']) == np.sign(b['dG']) for a, b in pairs]))
                             if pairs else None))
        out['det_vs_stoch'] = cons
        print('\n| h | resolved in both continuations | truth sign det == stoch |')
        for c in cons:
            print(f"| {c['h']:.3f} | {c['resolved_in_both']} | {c['sign_agreement'] if c['sign_agreement'] is None else round(c['sign_agreement'], 3)} |")
    save_json(d / 'slopes.json', out)
    print('->', d / 'slopes.json')


if __name__ == '__main__':
    main()
