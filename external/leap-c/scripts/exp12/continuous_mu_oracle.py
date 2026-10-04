"""Continuous curvature-preview mu oracle and paired robustness check (handoff step C)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace
import argparse

from common import *
from prefill_boundary import INIT_JITTER, make_perturbed_env


@dataclass(frozen=True)
class ContinuousMuConfig:
    base_mu: float = 0.10
    peak_mu: float = 0.13
    kappa_lo: float = 0.25
    kappa_hi: float = 3.75
    entry_gain: float = 0.0
    max_delta_mu: float = 0.01


def smoothstep(value: float, lo: float, hi: float) -> float:
    z = float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
    return z * z * (3.0 - 2.0 * z)


class ContinuousCurvatureMuPolicy:
    """State-preview mapping with smooth curvature gates and an explicit per-step rate limit."""

    def __init__(self, controller, cfg: ContinuousMuConfig):
        self.controller = controller
        self.cfg = cfg
        self.previous_mu = float(cfg.base_mu)

    def target(self, obs: torch.Tensor) -> tuple[float, float]:
        if float(obs[0, 0]) <= 0.0:
            return float(self.cfg.base_mu), 0.0
        here = abs(float(obs[0, 6]))
        far = abs(float(obs[0, 6 + len(CURVATURE_PREVIEW) - 1]))
        here_gate = smoothstep(here, self.cfg.kappa_lo, self.cfg.kappa_hi)
        far_gate = smoothstep(far, self.cfg.kappa_lo, self.cfg.kappa_hi)
        # The far preview starts a bounded ramp before the local curvature reaches
        # the apex. At entry_gain=0 this exactly recovers the original product
        # gate; positive values remain smooth and state dependent.
        apexness = far_gate * (self.cfg.entry_gain
                              + (1.0 - self.cfg.entry_gain) * here_gate)
        target = self.cfg.base_mu + (self.cfg.peak_mu - self.cfg.base_mu) * apexness
        return float(target), float(apexness)

    def __call__(self, obs, ctx=None, deterministic=True):
        target, _ = self.target(obs)
        delta = float(np.clip(target - self.previous_mu,
                              -self.cfg.max_delta_mu, self.cfg.max_delta_mu))
        mu = self.previous_mu + delta
        self.previous_mu = float(mu)
        param = torch.tensor([[mu]], dtype=obs.dtype, device=obs.device)
        new_ctx, action = self.controller(obs, param, ctx=ctx)
        return SimpleNamespace(ctx=new_ctx, action=action, param=param)


SCAN_RATE_LIMITS = (0.003, 0.006, 0.010, 0.012, 0.015, 0.018, 0.020, 0.024, 0.030)
PREVIEW_SCAN = tuple(
    (entry_gain, rate)
    for entry_gain in (0.25, 0.50, 0.75)
    for rate in (0.006, 0.010, 0.015)
)
PAIRED_SCENARIOS = (
    dict(name='nominal_seed0', scales=(1.0, 1.0, 1.0), jitter=None, seed=0),
    dict(name='init_jitter_seed101', scales=(1.0, 1.0, 1.0), jitter=INIT_JITTER, seed=101),
    dict(name='init_jitter_seed102', scales=(1.0, 1.0, 1.0), jitter=INIT_JITTER, seed=102),
    dict(name='plant_minus2_seed0', scales=(0.98, 1.02, 1.02), jitter=None, seed=0),
    dict(name='plant_plus2_seed0', scales=(1.02, 0.98, 0.98), jitter=None, seed=0),
)


def run_rollout(label: str, kwargs: dict, output: Path, *, mu: float | None = None,
                policy_cfg: ContinuousMuConfig | None = None, scenario: dict | None = None) -> dict:
    scenario = scenario or PAIRED_SCENARIOS[0]
    controller = make_controller(**kwargs)
    env = make_perturbed_env(scenario['scales'], scenario['jitter'], seed=scenario['seed'],
                             plant_mode='nominal')
    fallback = Fallback(kwargs, env.unwrapped.cfg)
    policy = ContinuousCurvatureMuPolicy(controller, policy_cfg) if policy_cfg is not None else None
    result, rows = rollout(controller, mu=FIXED_BASELINE_MU if mu is None else float(mu),
                           policy=policy, fallback=fallback, env=env, seed=scenario['seed'],
                           diagnostics=True)
    result.update(label=label, strategy='continuous' if policy_cfg is not None else 'fixed',
                  scenario=scenario['name'], scales=list(scenario['scales']),
                  jitter=None if scenario['jitter'] is None else list(scenario['jitter']),
                  seed=scenario['seed'], policy_config=None if policy_cfg is None else asdict(policy_cfg))
    annotate_acceptance(result)
    save_csv(output / f'{label}.csv', rows)
    print(label, {key: result[key] for key in (
        'lap_time_interp_s', 'max_abs_n', 'nominal_boundary_fraction',
        'solver_failures', 'fallback_count', 'mu', 'mu_std', 'mu_rate_max',
        'is_acceptable_hard_max')}, flush=True)
    del policy, fallback, controller
    return result


FIXED_BASELINE_MU = 0.1169


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='r1/continuous_mu_oracle')
    parser.add_argument('--stage', choices=('scan', 'paired', 'all'), default='all')
    parser.add_argument('--base-mu', type=float, default=0.10)
    parser.add_argument('--peak-mu', type=float, default=0.13)
    parser.add_argument('--fixed-mu', type=float, default=FIXED_BASELINE_MU)
    parser.add_argument('--seed', type=int, default=0)
    add_run_arguments(parser)
    args = parser.parse_args()

    switches = configure_run(alat_mode=args.alat_mode or 'report',
                             plant_mode=args.plant_mode or 'nominal',
                             warm_start_mode=args.warm_start_mode or 'shifted',
                             solver_profile=args.solver_profile or 'smooth',
                             log_file=log_file_for(args.name))
    expected = dict(alat_mode='report', plant_mode='nominal',
                    warm_start_mode='shifted', solver_profile='smooth')
    if {key: switches[key] for key in expected} != expected:
        raise SystemExit(f'step C requires {expected}, got {switches}')
    kwargs = controller_kwargs(threads=1, mu_bounds=MU_BOX_SCAN,
                               warm_start_mode='shifted', solver_profile='smooth')
    output = OUTPUT / args.name
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.is_file() else []
    completed = {row['label'] for row in results}

    def run(label: str, **run_kwargs) -> dict:
        old = next((row for row in results if row['label'] == label), None)
        if old is not None:
            print(label, '[resume: already complete]', flush=True)
            return old
        row = run_rollout(label, kwargs, output, **run_kwargs)
        results.append(row)
        completed.add(label)
        save_json(results_path, results)
        return row

    if args.stage in ('scan', 'all'):
        nominal = PAIRED_SCENARIOS[0]
        for rate in SCAN_RATE_LIMITS:
            cfg = ContinuousMuConfig(base_mu=args.base_mu, peak_mu=args.peak_mu,
                                     max_delta_mu=rate)
            run(f'scan_rate_{rate:.3f}', policy_cfg=cfg, scenario=nominal)
        for entry_gain, rate in PREVIEW_SCAN:
            cfg = ContinuousMuConfig(base_mu=args.base_mu, peak_mu=args.peak_mu,
                                     entry_gain=entry_gain, max_delta_mu=rate)
            run(f'scan_entry_{entry_gain:.2f}_rate_{rate:.3f}',
                policy_cfg=cfg, scenario=nominal)

    scan_rows = [annotate_acceptance(row) for row in results if row['label'].startswith('scan_')]
    # A candidate is only a genuinely rate-limited continuous oracle if it
    # cannot traverse the complete [base_mu, peak_mu] interval in one step.
    eligible = [
        row for row in scan_rows
        if row['is_acceptable_hard_max']
        and row['policy_config']['max_delta_mu']
        < row['policy_config']['peak_mu'] - row['policy_config']['base_mu'] - 1e-12
    ]
    if not eligible:
        raise SystemExit('No hard-max acceptable continuous scan candidate')
    best = min(eligible, key=lambda row: row['lap_time_interp_s'])
    best_cfg = ContinuousMuConfig(**best['policy_config'])

    if args.stage in ('paired', 'all'):
        for scenario in PAIRED_SCENARIOS:
            run(f"paired_{scenario['name']}_fixed", mu=args.fixed_mu, scenario=scenario)
            run(f"paired_{scenario['name']}_continuous", policy_cfg=best_cfg, scenario=scenario)

    paired = []
    for scenario in PAIRED_SCENARIOS:
        fixed = next((row for row in results
                      if row['label'] == f"paired_{scenario['name']}_fixed"), None)
        continuous = next((row for row in results
                           if row['label'] == f"paired_{scenario['name']}_continuous"), None)
        if fixed is None or continuous is None:
            continue
        paired.append(dict(
            scenario=scenario['name'], fixed=compact_result(fixed),
            continuous=compact_result(continuous),
            fixed_minus_continuous_lap_s=(fixed['lap_time_interp_s']
                                          - continuous['lap_time_interp_s'])
                if fixed['lap_time_interp_s'] and continuous['lap_time_interp_s'] else None,
            both_hard_acceptable=bool(fixed['is_acceptable_hard_max']
                                      and continuous['is_acceptable_hard_max']),
        ))

    summary = dict(config=dict(switches=switches, controller=kwargs,
                               fixed_baseline_mu=args.fixed_mu,
                               scan_rate_limits=list(SCAN_RATE_LIMITS),
                               preview_scan=[dict(entry_gain=gain, max_delta_mu=rate)
                                             for gain, rate in PREVIEW_SCAN],
                               paired_scenarios=list(PAIRED_SCENARIOS)),
                   best_continuous_scan=compact_result(best),
                   best_policy_config=asdict(best_cfg), paired=paired,
                   paired_positive=sum((row['fixed_minus_continuous_lap_s'] or 0) > 0
                                       for row in paired),
                   paired_both_hard_acceptable=sum(row['both_hard_acceptable'] for row in paired))
    save_json(output / 'summary.json', summary)
    print((output / 'summary.json').read_text(), flush=True)


def compact_result(row: dict) -> dict:
    return {key: row.get(key) for key in (
        'label', 'strategy', 'scenario', 'lap_time_interp_s', 'steps', 'score',
        'mu', 'mu_std', 'mu_rate_mean', 'mu_rate_max', 'mu_phase_spread',
        'max_abs_n', 'nominal_boundary_steps', 'nominal_boundary_fraction',
        'hard_boundary_excess', 'a_lat_violations', 'max_abs_a_lat',
        'solver_failures', 'fallback_count', 'is_acceptable_hard_max',
        'acceptable_nominal')}


if __name__ == '__main__':
    main()
