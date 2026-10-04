"""Test whether state-dependent mu can beat the best fixed-mu MPCC, without a critic."""
from __future__ import annotations

from common import *
from types import SimpleNamespace
import argparse


class PhaseMuPolicy:
    def __init__(self, controller, values: dict[str, float], launch_mu: float):
        self.controller, self.values, self.launch_mu = controller, values, float(launch_mu)

    def phase(self, obs: torch.Tensor) -> str:
        if float(obs[0, 0]) <= 0.0:
            return 'launch'
        here = abs(float(obs[0, 6]))
        far = abs(float(obs[0, 6 + len(CURVATURE_PREVIEW) - 1]))
        if here < STRAIGHT_KAPPA and far < STRAIGHT_KAPPA:
            return 'straight'
        if here < STRAIGHT_KAPPA and far >= STRAIGHT_KAPPA:
            return 'corner_entry'
        if here >= STRAIGHT_KAPPA and far >= STRAIGHT_KAPPA:
            return 'apex'
        return 'corner_exit'

    def __call__(self, obs, ctx=None, deterministic=True):
        phase = self.phase(obs)
        mu = self.launch_mu if phase == 'launch' else float(self.values[phase])
        param = torch.tensor([[mu]], dtype=obs.dtype, device=obs.device)
        new_ctx, action = self.controller(obs, param, ctx=ctx)
        return SimpleNamespace(ctx=new_ctx, action=action, param=param)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='r1/phase_mu_oracle')
    p.add_argument('--base-mu', type=float, default=.09)
    p.add_argument('--fixed-values', nargs='+', type=float,
                   default=[.09, .10, .11, .12, .13, .15, .18, .20])
    p.add_argument('--phase-values', nargs='+', type=float,
                   default=[.07, .08, .09, .10, .11, .12])
    p.add_argument('--seed', type=int, default=0)
    add_run_arguments(p)
    args = p.parse_args()

    switches = configure_run(alat_mode=args.alat_mode, plant_mode=args.plant_mode,
                             warm_start_mode=args.warm_start_mode,
                             solver_profile=args.solver_profile,
                             log_file=log_file_for(args.name))
    kwargs = controller_kwargs(threads=1, mu_bounds=MU_BOX_SCAN,
                               warm_start_mode=switches['warm_start_mode'],
                               solver_profile=switches['solver_profile'])
    controller = make_controller(**kwargs)
    fallback = Fallback(kwargs, make_env().unwrapped.cfg)
    out = OUTPUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / 'results.json'
    results: list[dict] = json.loads(results_path.read_text()) if results_path.is_file() else []
    completed = {r['label'] for r in results}

    def result_key(result: dict) -> tuple:
        return hard_max_acceptance_key(result, a_lat=False)


    def annotate(result: dict) -> dict:
        result['acceptable_nominal'] = is_acceptable(result, a_lat=False)
        result.update(boundary_usage(result))
        result['acceptable_hard_max'] = hard_max_is_acceptable(result, a_lat=False)
        result['acceptable'] = result['acceptable_hard_max']
        result['acceptance_key'] = list(result_key(result))
        return result

    for old_result in results:
        annotate(old_result)
    save_json(results_path, results)
    def run(label: str, policy=None, mu: float | None = None) -> None:
        if label in completed:
            print(label, '[resume: already complete]', flush=True)
            return
        result, rows = rollout(controller, mu=args.base_mu if mu is None else mu,
                               policy=policy, seed=args.seed, fallback=fallback,
                               diagnostics=False)
        result['label'] = label
        annotate(result)
        completed.add(label)
        results.append(result)
        save_csv(out / f'{label}.csv', rows)
        print(label, {k: result[k] for k in ('lap_time_interp_s', 'score', 'completion',
              'violation', 'solver_failures', 'fallback_count', 'mu', 'mu_std',
              'mu_phase_spread', 'nominal_boundary_fraction', 'max_abs_n',
              'acceptable_hard_max')}, flush=True)
        save_json(results_path, results)

    for mu in args.fixed_values:
        run(f'fixed_{mu:.3f}', mu=float(mu))

    base = {phase: float(args.base_mu) for phase in PHASE_NAMES}
    for phase in PHASE_NAMES:
        for value in args.phase_values:
            if abs(float(value) - args.base_mu) < 1e-12:
                continue
            values = dict(base)
            values[phase] = float(value)
            run(f'{phase}_{value:.3f}', policy=PhaseMuPolicy(controller, values, args.base_mu))

    fixed = sorted((r for r in results if r['label'].startswith('fixed_')), key=result_key)
    varying = sorted((r for r in results if not r['label'].startswith('fixed_')), key=result_key)
    summary = dict(config=dict(base_mu=args.base_mu, fixed_values=args.fixed_values,
                               phase_values=args.phase_values, switches=switches,
                               controller=kwargs),
                   best_fixed=fixed[0] if fixed else None,
                   best_one_phase=varying[0] if varying else None,
                   one_phase_beats_fixed=bool(fixed and varying and
                                              result_key(varying[0]) < result_key(fixed[0])),
                   ranked=[dict(label=r['label'], acceptable=r['acceptable'],
                                acceptable_nominal=r['acceptable_nominal'],
                                lap_time_interp_s=r['lap_time_interp_s'], score=r['score'],
                                nominal_boundary_fraction=r['nominal_boundary_fraction'],
                                max_abs_n=r['max_abs_n'], hard_boundary_excess=r['hard_boundary_excess'],
                                mu=r['mu'], mu_std=r['mu_std'],
                                mu_phase_spread=r['mu_phase_spread'])
                           for r in sorted(results, key=result_key)])
    save_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    print('->', out)


if __name__ == '__main__':
    main()
