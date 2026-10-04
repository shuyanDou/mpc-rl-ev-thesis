"""Staged SAC-FOP runs (checklist 11, 12, 13, 14, 22, 23). Run baseline.py first.

Stages (22):
    a  implementation validation -- tens of environment steps, NO parameter update at all
    b  critic-only              -- critic trains, actor and alpha stay frozen
    c  short smoke              -- 500..2000 steps, everything on
    d  fair physical budget     -- 20,000 steps (needs explicit confirmation before running)

The schedule of section 11/13 is written for 20,000 steps; for a shorter run it is scaled
by steps/20000 (with floors) so a mini run actually reaches the actor-release point instead
of stopping inside the critic warm-up. The scaling is recorded in run_config.json.
"""
from common import *
from instrumented_trainer import P0Trainer
from run_sac_fop import create_cfg
from dataclasses import asdict
import argparse
import time

# 11: reference schedule at the fair 20k budget.
REFERENCE_STEPS = 20_000
REFERENCE = dict(train_start=1_000, val_freq=2_000, critic_min_updates=500,
                 log_interval=200, log_window=400)
FLOORS = dict(train_start=200, val_freq=250, critic_min_updates=25,
              log_interval=25, log_window=50)


def scaled_schedule(steps: int) -> dict:
    scale = steps / REFERENCE_STEPS
    return {k: max(FLOORS[k], int(round(v * scale))) for k, v in REFERENCE.items()}


class SmokeTrainer(P0Trainer):
    def validate(self):
        # 23.3: a fresh solver and ctx=None at every checkpoint isolates evaluation from
        # the training solver's history as well as from the training batches.
        train_controller = self.pi.controller
        self.pi.controller = make_controller(**self.controller_kwargs)
        try:
            result, trajectory = rollout(self.pi.controller, policy=self.pi,
                                         fallback=Fallback(self.controller_kwargs,
                                                           make_env().unwrapped.cfg))
        finally:
            self.pi.controller = train_controller
        result['timestamp'] = self.state.step
        result['acceptance_key'] = list(acceptance_key(result))
        result['is_acceptable'] = is_acceptable(result)
        save_json(self.output_path / f'validation_{self.state.step}.json', result)
        save_csv(self.output_path / f'validation_{self.state.step}.csv', trajectory)
        # 23.3: report the full safety / completion / numerical-reliability set, not only return.
        self.report_stats('val', dict(
            score=result['score'], length=result['steps'],
            completion=float(result['completion']), violation=float(result['violation']),
            timeout=float(result['timeout']),
            nominal_boundary_violations=float(result['nominal_boundary_violations']),
            max_abs_n=result['max_abs_n'], mu=result['mu'], mu_std=result['mu_std'],
            elapsed_s=result['elapsed_s'],
            lap_time_interp_s=result['lap_time_interp_s'] or float('nan'),
            solver_failures=float(result['solver_failures']),
            fallback_count=float(result['fallback_count']),
            max_kkt_stat=result['max_kkt_stat'],
            is_acceptable=float(result['is_acceptable'])), with_smoothing=False)
        print('[validation]', {k: v for k, v in result.items() if not isinstance(v, dict)}, flush=True)
        return result['score']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['a', 'b', 'c', 'd'])
    p.add_argument('--steps', type=int, default=None)
    p.add_argument('--lr-pi', type=float, default=3e-4)          # 12
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--name', default=None)
    p.add_argument('--threads', type=int, default=BATCH_SOLVER_THREADS)
    p.add_argument('--i-confirm-long-run', action='store_true')
    args = p.parse_args()

    steps = args.steps if args.steps is not None else {'a': 40, 'b': 2_000, 'c': 2_000,
                                                       'd': REFERENCE_STEPS}[args.stage]
    if steps > 5_000 and not args.i_confirm_long_run:
        raise SystemExit(f'{steps} steps is a long run; pass --i-confirm-long-run to proceed.')
    name = args.name or f'stage{args.stage}_{steps}_lrpi{args.lr_pi:g}_seed{args.seed}'

    # ---------------------------------------------------- 21: baseline gate, read-only
    baseline = OUTPUT / 'baseline_dt010_n20_reward600'
    bsummary = json.loads((baseline / 'summary.json').read_text())
    bresults = json.loads((baseline / 'results.json').read_text())
    start_point = next((r for r in bresults if abs(r['mu'] - MU_START) < 1e-9), None)
    assert start_point is not None, f'mu={MU_START} is not in the baseline scan'
    assert start_point['acceptable'], f'the training start mu={MU_START} is not acceptable'
    in_box = [r for r in bresults if MU_BOX_TRAIN[0] - 1e-9 <= r['mu'] <= MU_BOX_TRAIN[1] + 1e-9]
    gate = dict(
        start_mu=MU_START, start_lap_time_s=start_point['lap_time_interp_s'],
        start_acceptable=bool(start_point['acceptable']),
        start_solver_failures=start_point['solver_failures'],
        start_fallback_count=start_point['fallback_count'],
        scanned_in_box=[r['mu'] for r in in_box],
        acceptable_in_box=[r['mu'] for r in in_box if r['acceptable']],
        unsafe_in_box=[r['mu'] for r in in_box if not r['acceptable']],
        oracle_a_lat_compliant=ORACLE_MU_A_LAT_COMPLIANT,
        oracle_acceptance_rule=ORACLE_MU_ACCEPTANCE_RULE,
        # 21 asks for "default mu = 0.10 completes". It does not at dt=0.1/N=20 (docs/04),
        # so the gate is restated on the actual training start. Recorded, not hidden.
        checklist_21_default_mu_gate='not satisfiable: mu=0.10 leaves the track (docs/04)',
        connected_component_with_default=bsummary['connected_component_with_default'])

    out = OUTPUT / name
    out.mkdir(exist_ok=False)
    sched = scaled_schedule(steps)
    kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4, rate_scale=1e4,
                  exact=True, mu_bounds=MU_BOX_TRAIN, mu_default=MU_START, threads=args.threads)

    cfg = create_cfg('race_car_mpcc_v2_mu', args.seed, variant='fop', ckpt_modus='all').trainer
    cfg.train_steps = steps
    cfg.val_num_rollouts = 1
    cfg.val_num_render_rollouts = 0
    cfg.val_report_score = 'final'
    cfg.batch_size = 64
    cfg.buffer_size = 40_000                      # 11
    cfg.update_freq = 8                           # 11.1 (the checklist's 24 says 16; D3 chose 8)
    cfg.gamma = GAMMA                             # 10 / docs/07: 0.995 keeps 20 s of physical time
    cfg.tau = .02
    cfg.lr_q = 3e-4                               # 12
    cfg.lr_pi = args.lr_pi                        # 12
    cfg.lr_alpha = 3e-4                           # 12
    cfg.init_alpha = .05
    cfg.target_entropy = -2.0                     # 9.3: explicit, no implicit None resolution
    cfg.actor.mlp.hidden_dims = None              # observation-independent scalar actor
    cfg.actor.residual = True
    cfg.actor.distribution_kwargs = {}
    cfg.critic_extractor_name = 'scaling'
    cfg.train_start = sched['train_start']
    cfg.val_freq = sched['val_freq']
    cfg.log.interval = sched['log_interval']
    cfg.log.window = sched['log_window']
    cfg.log.verbose = False

    # 22: what each stage switches off.
    if args.stage == 'a':
        cfg.train_start = steps + 1               # collect only; no optimizer ever steps
        cfg.val_freq = max(1, steps)
    actor_start_step = steps + 1 if args.stage in ('a', 'b') else cfg.train_start
    critic_min_updates = 0 if args.stage in ('a', 'b') else sched['critic_min_updates']  # 13
    # 13: alpha is frozen with the actor by the `train_actor` gate in the train loop, so
    # stage b must NOT set lr_alpha=None -- upstream ties target_entropy to lr_alpha and
    # would resolve it to None, which is a different experiment (no temperature target).

    torch.set_num_threads(1)
    trainer = SmokeTrainer(cfg=cfg, val_env=make_env(), train_env=make_env(),
                           controller=make_controller(**kwargs), output_path=out,
                           device='cpu', dtype=torch.float32)
    trainer.controller_kwargs = kwargs
    trainer.fallback = Fallback(kwargs, make_env().unwrapped.cfg)     # 18
    trainer.actor_start_step = actor_start_step                      # 13
    trainer.critic_min_updates = critic_min_updates                  # 13
    trainer.policy_delay = 2                                         # 14

    # Align the deterministic policy with MU_START exactly, so the step-0 validation must
    # reproduce the baseline scan point at that mu (the padded transform otherwise offsets it).
    with torch.no_grad():
        d = trainer.pi.param_distribution
        anchor = torch.tensor([MU_START])
        desired = torch.atanh((anchor - d.loc) / (d.scale * (1 - 2 * d.padding)))
        trainer.pi.mlp.param[0] = desired[0] - d.inverse(anchor)[0]

    # 9.4: everything needed to reinterpret the entropy numbers later.
    log_scale = float(torch.log(trainer.pi.param_distribution.scale).sum())
    entropy_cfg = dict(entropy_coordinate='z', mu_center=float(trainer.pi.param_distribution.loc[0]),
                       mu_half_width=float(trainer.pi.param_distribution.scale[0]),
                       target_entropy=trainer.target_entropy, entropy_norm=trainer.entropy_norm,
                       log_scale=log_scale, mu_box=list(MU_BOX_TRAIN), mu_start=MU_START,
                       upstream_mu_default_not_used=0.1)
    save_json(out / 'run_config.json', dict(
        stage=args.stage, steps=steps, trainer=asdict(cfg), controller=kwargs,
        reward=asdict(REWARD), timeout_penalty=TIMEOUT_PENALTY,
        plant_substeps=PLANT_SUBSTEPS, saturation=SATURATION, dt=DT, max_steps=MAX_STEPS,
        nominal_n_max=NOMINAL_N_MAX, hard_n_max=HARD_N_MAX,
        schedule=sched, actor_start_step=actor_start_step,
        critic_min_updates=critic_min_updates, policy_delay=2,
        entropy=entropy_cfg, baseline_gate=gate,
        deviations_from_checklist=[
            'update_freq=8 per section 11.1; section 24 says 16 (D3).',
            'gamma=0.995 not 0.99, so dt/(1-gamma) stays 20 s as section 10 HEADING asks (docs/07).',
            f'actor box {list(MU_BOX_TRAIN)} is not fully safe: 0.085 leaves the track and '
            '0.030-0.035 times out. Deliberate, so the optimum is interior and both failure '
            'terms are reachable (docs/05, docs/08).',
            'mu parameter factory copied to mu_params.py so the box need not contain 0.1.',
            'section 8.1 target fallback for a failed NEXT-state solve is not implemented; '
            'those non-terminal samples are dropped from the critic batch and the dropped '
            'fraction is logged as critic_dropped_nonterminal_fraction.',
            'section 19 records the solver-failure label but trains no risk model C_psi.',
            f'schedule scaled by steps/{REFERENCE_STEPS} with floors for mini runs.',
        ]))

    log(f'stage {args.stage}: {steps} 步（{name}）',
        f'μ box={MU_BOX_TRAIN}，起始 μ={MU_START}（baseline 一圈 {start_point["lap_time_interp_s"]:.4f} s），'
        f'γ={GAMMA}，lr_pi={args.lr_pi}，target_entropy=-2（z 坐标），update_freq=8，policy_delay=2，'
        f'threads={args.threads}。actor 释放于 step≥{actor_start_step} 且 critic 更新≥{critic_min_updates}。'
        f'\n\n配置：`{name}/run_config.json`')
    start = time.monotonic()
    score = trainer.run()
    elapsed = time.monotonic() - start
    save_json(out / 'timing.json', dict(wall_time_s=elapsed, train_steps=trainer.state.step,
                                        final_score=score, seconds_per_step=elapsed / max(1, trainer.state.step),
                                        critic_updates=getattr(trainer, 'critic_updates', 0),
                                        actor_updates=getattr(trainer, 'actor_updates', 0),
                                        alpha_updates=getattr(trainer, 'alpha_updates', 0)))
    print(f'[done] stage={args.stage} steps={trainer.state.step} score={score} '
          f'wall={elapsed:.1f}s critic_updates={getattr(trainer, "critic_updates", 0)} '
          f'actor_updates={getattr(trainer, "actor_updates", 0)}', flush=True)
    log(f'stage {args.stage} 完成', f'步数 {trainer.state.step}；score={score}；耗时 {elapsed:.1f} s；'
        f'critic 更新 {getattr(trainer, "critic_updates", 0)}，actor 更新 {getattr(trainer, "actor_updates", 0)}。')


if __name__ == '__main__':
    main()
