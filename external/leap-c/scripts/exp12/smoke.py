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
from instrumented_trainer import StateActorTrainer
from boundary import (StratifiedReplayBuffer, RiskModel, DEFAULT_QUOTA,
                      split_holdout_by_episode, risk_metrics)
from pair_supervision import PairDataset, evaluate_pair_dataset, sha256_file
from run_sac_fop import create_cfg
from dataclasses import asdict
import argparse
import time

# 11: reference schedule at the fair 20k budget.
REFERENCE_STEPS = 20_000
# plan 9: "checkpoint every 500-1000 steps, validated on a fresh env and controller". exp10's
# 2000 at the 20k budget was coarser than that, so the reference is 1000 with a floor of 500:
# 20k -> 1000, 5k -> 500, a 2.4k stage-1 run -> 500.
REFERENCE = dict(train_start=1_000, val_freq=1_000, critic_min_updates=500,
                 log_interval=200, log_window=400)
FLOORS = dict(train_start=200, val_freq=500, critic_min_updates=25,
              log_interval=25, log_window=50)


def resolve_run(name) -> Path:
    """A run/prefill directory given as a path or as a name under OUTPUT."""
    path = Path(name)
    return path if path.is_dir() else OUTPUT / str(name)


def resolve_pair_file(name) -> Path:
    """A JSONL path given directly or relative to the experiment output root."""
    path = Path(name)
    if path.is_file():
        return path
    path = OUTPUT / str(name)
    if path.is_file():
        return path
    raise FileNotFoundError(name)


def load_pretrained(trainer, src: Path) -> dict:
    """Continue from a stage-1 run: critic, target critic, risk head, their Adam moments, buffer.

    The actor and alpha are deliberately NOT loaded. Stage 1 kept the actor frozen at the
    anchor, so its weights carry no learning -- only the hidden layers' random init, which for
    a different seed should differ. alpha never moved either (it is gated with the actor).
    Loading is strict: a critic or risk architecture that differs from stage 1 fails loudly.
    """
    ck = src / 'ckpts'
    step = max(int(p.name.split('_')[0]) for p in ck.glob('*_q.ckpt'))
    load = lambda name: torch.load(ck / f'{step}_{name}.ckpt', weights_only=False)
    trainer.q.load_state_dict(load('q'))
    trainer.q_target.load_state_dict(load('q_target'))
    opt = load('optimizers')
    # StateActorTrainer.optimizers = [q, pi, alpha(, risk)]; q and risk carry over, pi/alpha don't
    trainer.q_optim.load_state_dict(opt['optimizer_0'])
    has_risk = (ck / f'{step}_risk.ckpt').is_file()
    if trainer.risk is not None and has_risk and getattr(trainer, 'risk_online', True):
        trainer.risk.load_state_dict(load('risk'))
        trainer.risk_optim.load_state_dict(opt[f'optimizer_{len(opt) - 1}'])
    elif trainer.risk is not None and getattr(trainer, 'risk_online', True):
        raise SystemExit(f'{src} has no risk head to initialise this run\'s risk head from')
    before = len(trainer.buffer)
    trainer.buffer.load_state_dict(torch.load(ck / 'last_buffer.ckpt', weights_only=False))
    timing = json.loads((src / 'timing.json').read_text()) if (src / 'timing.json').is_file() else {}
    return dict(path=str(src), step=step, buffer_before=before, buffer_loaded=len(trainer.buffer),
                failure_view=len(getattr(trainer.buffer, 'views', {}).get('failure', ())),
                near_boundary_view=len(getattr(trainer.buffer, 'views', {}).get('near_boundary', ())),
                pretrain_online_env_steps=timing.get('train_steps'),
                pretrain_critic_updates=timing.get('critic_updates'),
                pretrain_wall_time_s=timing.get('wall_time_s'))


def scaled_schedule(steps: int) -> dict:
    scale = steps / REFERENCE_STEPS
    return {k: max(FLOORS[k], int(round(v * scale))) for k, v in REFERENCE.items()}


class SmokeTrainer(StateActorTrainer):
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
        # Exp12 step A: 0.17 m all-substep hard gate; 0.12 m and a_lat report-only.
        annotate_acceptance(result)
        # Explicit legacy nominal-band diagnostics; never used for checkpoint selection.
        result['acceptance_key_nominal_diagnostic'] = list(acceptance_key(result, a_lat=False))
        result['is_acceptable_nominal_diagnostic'] = result['acceptable_nominal']
        # plan 9: the risk head is judged on episodes it never trained on. Computed BEFORE the
        # JSON and the val report: the val CSV freezes its header on the first report_stats
        # call, so a second call with new keys (the first version did that) never reached the
        # file -- stage 1's held-out AUROC existed only in tensorboard.
        hold = getattr(self, 'risk_holdout', None)
        holdout_stats = {}
        if self.risk is not None and hold is not None:
            with torch.no_grad():
                logits = self.risk.logits(hold[0], hold[7]['mu_sampled'].reshape(-1, 1))
            rm = risk_metrics(logits, hold[7]['risk_label'].reshape(-1, 1))
            result['risk_holdout'] = rm
            holdout_stats = {f'holdout_{k}': v for k, v in rm.items()}
        pair_hold = getattr(self, 'pair_holdout', None)
        if pair_hold is not None:
            pm = evaluate_pair_dataset(self.q, pair_hold, self.pair_loss_mode,
                                       self.pair_target_scale)
            result['pair_holdout'] = pm
            holdout_stats |= {f'pair_holdout_{k}': v for k, v in pm.items()}
        cliff_hold = getattr(self, 'cliff_pair_holdout', None)
        if cliff_hold is not None:
            cm = evaluate_pair_dataset(self.q, cliff_hold, 'rank',
                                       self.cliff_pair_target_scale)
            result['cliff_pair_holdout'] = cm
            holdout_stats |= {f'cliff_pair_holdout_{k}': v for k, v in cm.items()}

        save_json(self.output_path / f'validation_{self.state.step}.json', result)
        save_csv(self.output_path / f'validation_{self.state.step}.csv', trajectory)
        # 23.3: report the full safety / completion / numerical-reliability set, not only return.
        self.report_stats('val', dict(
            score=result['score'], length=result['steps'],
            completion=float(result['completion']), violation=float(result['violation']),
            timeout=float(result['timeout']),
            nominal_boundary_violations=float(result['nominal_boundary_violations']),
            nominal_boundary_steps=float(result['nominal_boundary_steps']),
            nominal_boundary_fraction=result['nominal_boundary_fraction'],
            max_abs_n=result['max_abs_n'],
            max_nominal_boundary_excess=result['max_nominal_boundary_excess'],
            hard_boundary_excess=result['hard_boundary_excess'], mu=result['mu'], mu_std=result['mu_std'],
            elapsed_s=result['elapsed_s'],
            lap_time_interp_s=result['lap_time_interp_s'] or float('nan'),
            solver_failures=float(result['solver_failures']),
            fallback_count=float(result['fallback_count']),
            max_kkt_stat=result['max_kkt_stat'],
            # plan 9: grip is reported at every checkpoint, not only in the final table.
            a_lat_violations=float(result['a_lat_violations']),
            max_abs_a_lat=result['max_abs_a_lat'],
            max_abs_a_lat_mpc=result['max_abs_a_lat_mpc'],
            max_a_lat_excess=result['max_a_lat_excess'],
            near_boundary_steps=float(result['near_boundary_steps']),
            # plan 9: did the state actor learn mu(s)? mu_phase_spread is 0 by construction
            # for exp10's global actor, so a nonzero value here is the whole point of exp11.
            **{k: v for k, v in result.items()
               if k.startswith('mu_') and k not in ('mu_std',)},
            is_acceptable_hard_max=float(result['is_acceptable_hard_max']),
            acceptable_nominal=float(result['acceptable_nominal']),
            # Compatibility field has the same hard-max meaning in exp12.
            is_acceptable=float(result['is_acceptable']),
            **holdout_stats),
            with_smoothing=False)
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
    # plan 8: the three screening groups differ ONLY in these flags.
    #   P1  --group p1   state actor, uniform replay, no risk head
    #   P2  --group p2   state actor, stratified replay + risk head
    #   P3  --group p2 --mu-hi 0.10    the box ablation, once P2 is safe
    p.add_argument('--group', default='p2', choices=['p1', 'p2'])
    p.add_argument('--lr-risk', type=float, default=3e-4)
    p.add_argument('--lambda-risk', type=float, default=None,
                   help='actor-loss weight of the risk term; default 0 for p1, 30 for p2')
    p.add_argument('--mu-lo', type=float, default=None, help='lower end of the actor mu box')
    p.add_argument('--mu-hi', type=float, default=None, help='upper end of the actor mu box')
    p.add_argument('--w-alat', type=float, default=None,
                   help='dense grip-excess reward weight per second; default common.W_ALAT')
    p.add_argument('--w-alat-event', type=float, default=None,
                   help='per-step grip-violation penalty per second; default common.W_ALAT_EVENT. '
                        'Pass 0 together with --w-alat 0 to reproduce exp10\'s reward exactly.')
    p.add_argument('--mask-active-set', action='store_true',
                   help='plan 12: drop task-gradient samples where grip and e_c are both active')
    p.add_argument('--freeze-actor', action='store_true',
                   help='plan 7 stage 1: train critic and risk only, actor stays at the anchor')
    p.add_argument('--update-freq', type=int, default=None,
                   help='gradient update every N environment steps; default 8 (section 11.1). '
                        'Plan stage 1 asks for 2k-5k critic/risk UPDATES, which at 8 would need '
                        '16k-40k env steps -- set 1 to get one update per step instead.')
    p.add_argument('--prefill', default=None,
                   help='prefill_boundary.py output directory (name under OUTPUT, or a path) '
                        'whose buffer is loaded before training -- plan 6/7')
    p.add_argument('--init-from', default=None,
                   help='stage-1 run (name under OUTPUT, or a path): load its critic, target '
                        'critic, risk head, their Adam moments and its replay buffer. Actor and '
                        'alpha start fresh at the anchor -- plan 7: pretrain critic/risk with the '
                        'actor frozen, THEN release it')
    p.add_argument('--actor-terms', default='all', choices=['all', 'entropy_only', 'q_only'],
                   help='diagnostic: which actor-loss terms enter the update (docs/07)')
    p.add_argument('--val-freq', type=int, default=None,
                   help='override the scaled validation/checkpoint period (tests)')
    p.add_argument('--pair-data', default=None,
                   help='JSONL same-state MPC action pairs used for critic directional supervision')
    p.add_argument('--pair-holdout-data', default=None,
                   help='disjoint JSONL pairs evaluated at every checkpoint, never optimized')
    p.add_argument('--pair-weight', type=float, default=None,
                   help='weight of normalized pair loss; default 1 with --pair-data, otherwise 0')
    p.add_argument('--pair-batch-size', type=int, default=32)
    p.add_argument('--pair-loss-mode', choices=['delta', 'slope', 'rank'], default='slope',
                   help='regress value differences, regress their slope, or supervise only their '
                        'ordering (robust to return-magnitude jumps)')
    p.add_argument('--cliff-pair-data', default=None,
                   help='JSONL safety-cliff pairs optimized with rank loss in addition to the '
                        'smooth pair loss')
    p.add_argument('--cliff-pair-holdout-data', default=None,
                   help='disjoint safety-cliff JSONL evaluated at every checkpoint')
    p.add_argument('--cliff-pair-weight', type=float, default=0.0)
    p.add_argument('--cliff-pair-batch-size', type=int, default=32)
    p.add_argument('--cliff-pair-target-scale', type=float, default=None,
                   help='temperature of cliff rank loss; default robust target scale')
    p.add_argument('--pair-target-scale', type=float, default=None,
                   help='robust scale for pair Huber loss; default median absolute training target')
    p.add_argument('--pair-train-h', type=float, default=None,
                   help='optional h filter for training JSONL; default uses every record')
    p.add_argument('--pair-holdout-h', type=float, default=.01,
                   help='optional h filter for held-out JSONL; default .01 matches the release gate')
    p.add_argument('--actor-chain-verdict', default=None,
                   help='verdict.json from audit_actor_chain.py --gate; when supplied, actor '
                        'release is refused unless it passed and matches --init-from')

    p.add_argument('--actor', default='state', choices=['state', 'global'],
                   help="'global' = exp10's two-scalar actor (hidden_dims=None) in exp11's env "
                        "and reward, the like-for-like 'global mu' group of plan stage 3")
    # ---- Exp11-R1 (docs/R1_*): explicit per-run switches, all recorded in run_config.json
    add_run_arguments(p)
    # task1_r2 (exp13.md remedies 2 and 4, plus a frozen sustained-mu risk critic)
    p.add_argument('--refresh-every', type=int, default=0,
                   help='env steps between on-policy pair refreshes (0 = off)')
    p.add_argument('--refresh-states', type=int, default=48)
    p.add_argument('--refresh-h', type=float, default=0.01)
    p.add_argument('--refresh-no-cliff', action='store_true',
                   help='refresh only the smooth pair set')
    p.add_argument('--train-init-jitter', action='store_true',
                   help='training episodes start from INIT_JITTER-perturbed states')
    p.add_argument('--aligned-reward', action='store_true',
                   help='sub-step |n|>0.17 and fallback end the episode with w_violation, '
                        'i.e. the acceptance gate becomes the training failure definition')
    p.add_argument('--actor-start', type=int, default=None,
                   help='env step at which the actor is released (default train_start)')
    p.add_argument('--risk-pretrained', default=None,
                   help='state_dict of a RiskModel trained offline (t1r2_risk_fit.py); frozen')
    p.add_argument('--mu-start', type=float, default=None,
                   help=f'residual anchor / initial deterministic mu (default {MU_START}); R1 uses '
                        'the box centre 0.06 so the entropy term has no pull on the mean')
    p.add_argument('--baseline', default='baseline_dt010_n20_reward600',
                   help='fixed-mu scan (name under OUTPUT) whose start point gates the run')
    args = p.parse_args()

    stratified = args.group == 'p2'
    lambda_risk = (0.0 if args.group == 'p1' else 30.0) if args.lambda_risk is None \
        else float(args.lambda_risk)
    mu_box = (MU_BOX_TRAIN[0] if args.mu_lo is None else float(args.mu_lo),
              MU_BOX_TRAIN[1] if args.mu_hi is None else float(args.mu_hi))
    # make_env resolves these from the `common` module namespace at call time, so the
    # override has to land there; smoke's own copy is only read back into run_config.json.
    import common
    steps = args.steps if args.steps is not None else {'a': 40, 'b': 2_000, 'c': 2_000,
                                                       'd': REFERENCE_STEPS}[args.stage]
    if steps > 5_000 and not args.i_confirm_long_run:
        raise SystemExit(f'{steps} steps is a long run; pass --i-confirm-long-run to proceed.')
    name = args.name or f'stage{args.stage}_{steps}_lrpi{args.lr_pi:g}_seed{args.seed}'
    configure_run(alat_mode=args.alat_mode, plant_mode=args.plant_mode,
                  warm_start_mode=args.warm_start_mode, solver_profile=args.solver_profile,
                  log_file=log_file_for(name))
    # `from common import *` copied these at import time; configure_run changed common's
    globals()['W_ALAT'], globals()['W_ALAT_EVENT'] = common.W_ALAT, common.W_ALAT_EVENT
    for flag, gname in ((args.w_alat, 'W_ALAT'), (args.w_alat_event, 'W_ALAT_EVENT')):
        if flag is not None:
            globals()[gname] = float(flag)
            setattr(common, gname, float(flag))
    switches = run_switches()
    if args.aligned_reward:
        common.HARD_SUBSTEP_FAILURE = True          # read by every ExpTaskWrapper built below
    mu_start = MU_START if args.mu_start is None else float(args.mu_start)
    if not (mu_box[0] < mu_start < mu_box[1]):
        raise SystemExit(f'--mu-start {mu_start} must be strictly inside actor box {mu_box}')

    # ---------------------------------------------------- 21: baseline gate, read-only
    baseline = OUTPUT / args.baseline
    bsummary = json.loads((baseline / 'summary.json').read_text())
    bresults = [annotate_acceptance(r) for r in
                json.loads((baseline / 'results.json').read_text())]
    start_point = next((r for r in bresults if abs(r['mu'] - mu_start) < 1e-9), None)
    assert start_point is not None, f'mu={mu_start} is not in the baseline scan {args.baseline}'
    assert start_point['is_acceptable_hard_max'], \
        f'the training start mu={mu_start} fails the 0.17 m hard-max gate'
    bswitch = json.loads((baseline / 'config.json').read_text()).get('switches') or {}
    for k in ('alat_mode', 'plant_mode', 'warm_start_mode', 'solver_profile'):
        if bswitch.get(k, {'alat_mode': 'hard', 'plant_mode': 'mismatch', 'warm_start_mode': 'shifted',
                            'solver_profile': 'current'}[k]) != switches[k]:
            raise SystemExit(f'baseline {args.baseline} has {k}={bswitch.get(k)}, run has {switches[k]}')
    in_box = [r for r in bresults if mu_box[0] - 1e-9 <= r['mu'] <= mu_box[1] + 1e-9]
    gate = dict(
        start_mu=mu_start, start_lap_time_s=start_point['lap_time_interp_s'],
        start_acceptable_hard_max=bool(start_point['is_acceptable_hard_max']),
        start_acceptable_nominal=bool(start_point['acceptable_nominal']),
        start_nominal_boundary_fraction=start_point['nominal_boundary_fraction'],
        start_max_abs_n=start_point['max_abs_n'],
        start_hard_boundary_excess=start_point['hard_boundary_excess'],
        start_solver_failures=start_point['solver_failures'],
        start_fallback_count=start_point['fallback_count'],
        scanned_in_box=[r['mu'] for r in in_box],
        acceptable_hard_max_in_box=[r['mu'] for r in in_box
                                    if r['is_acceptable_hard_max']],
        unacceptable_hard_max_in_box=[r['mu'] for r in in_box
                                      if not r['is_acceptable_hard_max']],
        oracle_a_lat_compliant=ORACLE_MU_A_LAT_COMPLIANT,
        oracle_acceptance_rule=ORACLE_MU_ACCEPTANCE_RULE,
        # 21 asks for "default mu = 0.10 completes". It does not at dt=0.1/N=20 (docs/04),
        # so the gate is restated on the actual training start. Recorded, not hidden.
        checklist_21_default_mu_gate='not satisfiable: mu=0.10 leaves the track (docs/04)',
        connected_component_with_default=bsummary['connected_component_with_default'])

    out = OUTPUT / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    sched = scaled_schedule(steps)
    kwargs = controller_kwargs(mu_bounds=mu_box, mu_default=mu_start, threads=args.threads,
                               warm_start_mode=switches['warm_start_mode'],
                               solver_profile=switches['solver_profile'])

    cfg = create_cfg('race_car_mpcc_v2_mu', args.seed, variant='fop', ckpt_modus='all').trainer
    cfg.train_steps = steps
    cfg.val_num_rollouts = 1
    cfg.val_num_render_rollouts = 0
    cfg.val_report_score = 'final'
    cfg.batch_size = 64
    cfg.buffer_size = 40_000                      # 11
    cfg.update_freq = 8 if args.update_freq is None else int(args.update_freq)  # 11.1
    cfg.gamma = GAMMA                             # 10 / docs/07: 0.995 keeps 20 s of physical time
    cfg.tau = .02
    cfg.lr_q = 3e-4                               # 12
    cfg.lr_pi = args.lr_pi                        # 12
    cfg.lr_alpha = 3e-4                           # 12
    cfg.init_alpha = .05
    cfg.target_entropy = -2.0                     # 9.3: explicit, no implicit None resolution
    # ---- plan 2/3: the actor is now a STATE policy. exp10 had hidden_dims=None, i.e. two
    # global scalars, which cannot express "more mu on the straight, less before the corner"
    # no matter how long it trains. Three changes, and nothing else about the actor:
    cfg.actor.extractor_name = 'race_car_actor'   # keeps n, alpha, v + the whole preview
    # --actor global puts exp10's two scalars back (the extractor is then unused), so the
    # "global mu" row of the final table is trained on exp11's reward, not quoted from exp10.
    cfg.actor.mlp.hidden_dims = ACTOR_HIDDEN_DIMS if args.actor == 'state' else None
    cfg.actor.mlp.activation = ACTOR_ACTIVATION
    cfg.actor.mlp.weight_init = ACTOR_WEIGHT_INIT
    cfg.actor.residual = True
    cfg.actor.distribution_kwargs = {}
    # The critic keeps the FULL observation on purpose: it is an estimator, not a controller,
    # and the value of a state genuinely depends on s (how much lap is left) and on D (how
    # hard it can accelerate next). Twin critics, as in exp10 -- written out so run_config
    # records them rather than inheriting a default that could change upstream.
    cfg.critic_extractor_name = 'scaling'
    cfg.num_critics = 2
    cfg.critic_mlp.hidden_dims = (256, 256, 256)
    cfg.train_start = sched['train_start']
    cfg.val_freq = sched['val_freq'] if args.val_freq is None else int(args.val_freq)
    # leap-c validates and checkpoints only when step // val_freq advances, so every update after
    # the last multiple of val_freq is never saved -- and --init-from would silently miss it.
    if steps % cfg.val_freq:
        print(f'[schedule] WARNING: steps={steps} is not a multiple of val_freq={cfg.val_freq}; '
              f'the last {steps % cfg.val_freq} steps will not be checkpointed', flush=True)
    cfg.log.interval = sched['log_interval']
    cfg.log.window = sched['log_window']
    cfg.log.verbose = False

    # 22: what each stage switches off.
    if args.stage == 'a':
        cfg.train_start = steps + 1               # collect only; no optimizer ever steps
        cfg.val_freq = max(1, steps)
    actor_start_step = steps + 1 if args.stage in ('a', 'b') else cfg.train_start
    if args.actor_start is not None and args.stage not in ('a', 'b'):
        actor_start_step = int(args.actor_start)
    critic_min_updates = 0 if args.stage in ('a', 'b') else sched['critic_min_updates']  # 13
    # 13: alpha is frozen with the actor by the `train_actor` gate in the train loop, so
    # stage b must NOT set lr_alpha=None -- upstream ties target_entropy to lr_alpha and
    # would resolve it to None, which is a different experiment (no temperature target).

    torch.set_num_threads(1)
    if args.train_init_jitter:
        from prefill_boundary import make_perturbed_env, INIT_JITTER
        train_env = make_perturbed_env((1.0, 1.0, 1.0), INIT_JITTER, seed=args.seed)
    else:
        train_env = make_env()
    trainer = SmokeTrainer(cfg=cfg, val_env=make_env(), train_env=train_env,
                           controller=make_controller(**kwargs), output_path=out,
                           device='cpu', dtype=torch.float32)
    trainer.controller_kwargs = kwargs
    trainer.fallback = Fallback(kwargs, make_env().unwrapped.cfg)     # 18
    trainer.actor_start_step = actor_start_step                      # 13
    trainer.critic_min_updates = critic_min_updates                  # 13
    trainer.policy_delay = 2                                         # 14
    trainer.mask_simultaneous_active = bool(args.mask_active_set)     # plan 12
    trainer.kkt_mask_tol = 1.01 * float(kwargs['tol'])                # plan 12, 1% float margin
    trainer.actor_terms = args.actor_terms                            # docs/07 diagnostic
    # Prefill episodes are numbered 1..50 and 10001+; stage-1 online episodes start at 100000,
    # a run initialised from a stage-1 buffer at 200000, so every id in a buffer is unique.
    trainer.episode_id_base = 200_000 if args.init_from else 100_000
    # Same-state pairs supervise the quantity FOP actually consumes.  They are a separate static
    # replay, never inserted into the transition buffer and never counted as online env steps.
    pair_weight = (1.0 if args.pair_data else 0.0) if args.pair_weight is None \
        else float(args.pair_weight)
    if pair_weight < 0 or args.pair_batch_size <= 0:
        raise SystemExit('pair weight must be >= 0 and pair batch size must be positive')
    pair_train = pair_holdout = None
    if args.pair_data:
        pair_train = PairDataset(resolve_pair_file(args.pair_data), trainer.device,
                                 trainer.buffer.tensor_dtype, seed=args.seed + 71,
                                 h=args.pair_train_h)
    if args.pair_holdout_data:
        pair_holdout = PairDataset(resolve_pair_file(args.pair_holdout_data), trainer.device,
                                   trainer.buffer.tensor_dtype, seed=args.seed + 73,
                                   h=args.pair_holdout_h)
    if pair_weight > 0 and pair_train is None:
        raise SystemExit('--pair-weight > 0 requires --pair-data')
    scale_source = pair_train if pair_train is not None else pair_holdout
    if args.pair_target_scale is not None:
        pair_target_scale = float(args.pair_target_scale)
    elif scale_source is not None:
        pair_target_scale = scale_source.robust_target_scale(args.pair_loss_mode)
    else:
        pair_target_scale = 1.0
    if args.cliff_pair_weight < 0 or args.cliff_pair_batch_size <= 0:
        raise SystemExit('cliff pair weight must be >= 0 and batch size must be positive')
    cliff_train = (PairDataset(resolve_pair_file(args.cliff_pair_data), trainer.device,
                               trainer.buffer.tensor_dtype, seed=args.seed + 79)
                   if args.cliff_pair_data else None)
    cliff_holdout = (PairDataset(resolve_pair_file(args.cliff_pair_holdout_data), trainer.device,
                                 trainer.buffer.tensor_dtype, seed=args.seed + 83)
                       if args.cliff_pair_holdout_data else None)
    if args.cliff_pair_weight > 0 and cliff_train is None:
        raise SystemExit('--cliff-pair-weight > 0 requires --cliff-pair-data')
    cliff_scale_source = cliff_train if cliff_train is not None else cliff_holdout
    cliff_scale = (float(args.cliff_pair_target_scale)
                   if args.cliff_pair_target_scale is not None else
                   cliff_scale_source.robust_target_scale('rank') if cliff_scale_source else 1.0)
    trainer.cliff_pair_buffer = cliff_train
    trainer.cliff_pair_holdout = cliff_holdout
    trainer.cliff_pair_weight = float(args.cliff_pair_weight)
    trainer.cliff_pair_batch_size = int(args.cliff_pair_batch_size)
    trainer.cliff_pair_target_scale = cliff_scale
    cliff_pair_cfg = dict(
        enabled=bool(cliff_train is not None and args.cliff_pair_weight > 0),
        weight=float(args.cliff_pair_weight), batch_size=int(args.cliff_pair_batch_size),
        mode='rank', target_scale=cliff_scale,
        train=(cliff_train.config('rank') if cliff_train else None),
        holdout=(cliff_holdout.config('rank') if cliff_holdout else None))
    if not np.isfinite(pair_target_scale) or pair_target_scale <= 0:
        raise SystemExit(f'pair target scale must be finite and positive, got {pair_target_scale}')
    trainer.pair_buffer = pair_train
    trainer.pair_holdout = pair_holdout
    trainer.pair_weight = pair_weight
    trainer.pair_batch_size = int(args.pair_batch_size)
    trainer.pair_loss_mode = args.pair_loss_mode
    trainer.pair_target_scale = pair_target_scale
    pair_cfg = dict(enabled=bool(pair_train is not None and pair_weight > 0), weight=pair_weight,
                    batch_size=int(args.pair_batch_size), mode=args.pair_loss_mode,
                    target_scale=pair_target_scale,
                    train=(pair_train.config(args.pair_loss_mode) if pair_train else None),
                    holdout=(pair_holdout.config(args.pair_loss_mode) if pair_holdout else None))
    trainer.refresh_every = int(args.refresh_every)
    trainer.refresh_states = int(args.refresh_states)
    trainer.refresh_h = float(args.refresh_h)
    trainer.refresh_mu_box = (float(mu_box[0]), float(mu_box[1]))
    trainer.refresh_cliff = not args.refresh_no_cliff
    trainer._refresh_rng = np.random.default_rng(args.seed + 1301)
    if trainer.refresh_every and trainer.pair_buffer is None:
        raise SystemExit('--refresh-every needs --pair-data (the smooth set it extends)')
    refresh_cfg = dict(every=trainer.refresh_every, states=trainer.refresh_states,
                       h=trainer.refresh_h, mu_box=list(trainer.refresh_mu_box),
                       cliff=trainer.refresh_cliff, rng_seed=args.seed + 1301,
                       continuation='current deterministic actor', counted_as_online_steps=False)
    if args.freeze_actor:
        trainer.actor_start_step = steps + 1                          # plan 7 stage 1
        # the current-state solve only feeds the (frozen) actor: skip it, halving each update
        trainer.skip_frozen_actor_solve = True

    # ---- plan 7: stratified replay. Swapping the whole buffer object (rather than patching
    # leap_c) keeps it a registered submodule, so it still rides along in the checkpoint.
    if stratified:
        trainer.buffer = StratifiedReplayBuffer(
            cfg.buffer_size, trainer.buffer.device, trainer.buffer.tensor_dtype,
            trainer.pi.controller.collate_fn_map, quota=dict(DEFAULT_QUOTA))

    # ---- plan 6/7: load the offline boundary dataset. Its cost is reported separately in
    # timing.json, because "20k online steps" would otherwise hide the extra interaction.
    prefill_stats = None
    init_from = resolve_run(args.init_from) if args.init_from else None
    if init_from is not None and not args.prefill:
        # The stage-1 buffer already contains the prefill (minus its held-out episodes); the
        # prefill path is still needed to rebuild exactly that held-out set. (R1 critic-only runs
        # have no prefill.)
        src_pf = json.loads((init_from / 'run_config.json').read_text()).get('prefill')
        args.prefill = src_pf['path'] if src_pf else None
    if args.prefill:
        if not stratified:
            raise SystemExit('--prefill needs the stratified buffer (--group p2)')
        pf = resolve_run(args.prefill)
        state = torch.load(pf / 'prefill_buffer.ckpt', weights_only=False)
        before = len(trainer.buffer)
        trainer.buffer.load_state_dict(state)
        # plan 9: hold out whole episodes for the risk model's evaluation. Without this the
        # reported AUROC would be measured on data the head trained on.
        held = split_holdout_by_episode(trainer.buffer, HOLDOUT_EVERY)
        trainer.risk_holdout = trainer.buffer.collate(held) if held else None
        pf_summary = json.loads((pf / 'summary.json').read_text())
        prefill_stats = dict(path=str(pf), loaded=len(trainer.buffer), before=before,
                             holdout_transitions=len(held), holdout_every=HOLDOUT_EVERY,
                             holdout_risk_positive=(
                                 float(trainer.risk_holdout[7]['risk_label'].mean())
                                 if held else None),
                             # held-out episodes leave the buffer on purpose; only what is
                             # missing beyond them was cut by buffer_size
                             truncated=max(0, pf_summary['stats']['transitions']
                                           - len(trainer.buffer) - len(held)),
                             offline_env_steps=pf_summary['stats']['transitions'],
                             **{k: pf_summary['stats'].get(k) for k in
                                ('failure_view', 'near_boundary_view', 'violation_terminals',
                                 'independent_violation_terminals', 'risk_positive',
                                 'risk_events', 'independent_event_episodes')})
        if prefill_stats['truncated']:
            print(f"[prefill] WARNING: buffer_size={cfg.buffer_size} dropped "
                  f"{prefill_stats['truncated']} of the prefill transitions", flush=True)
        print(f'[prefill] {prefill_stats}', flush=True)

    # ---- plan 9: the risk head. Its gradient w.r.t. mu is plain backprop, which is the whole
    # reason it exists: exp10's analytic du/dmu was unusable in 4 of 6 probe states at the top
    # of the box, so the actor needs a safety signal that does not route through the solver.
    if lambda_risk or stratified:
        trainer.risk = RiskModel(trainer.train_env.observation_space,
                                 trainer.pi.controller.param_space).to(torch.float32)
        trainer.risk_optim = torch.optim.Adam(trainer.risk.parameters(), lr=args.lr_risk)
        trainer.lambda_risk = float(lambda_risk)
        trainer.risk_start_step = actor_start_step
    risk_pretrained = None
    if args.risk_pretrained:
        # task1_r2: a frozen safety critic C(s, mu) fitted offline on sustained-mu outcomes.
        # Its replay-label online update is switched off; it only shapes the actor loss.
        if trainer.risk is None:
            raise SystemExit('--risk-pretrained needs --lambda-risk > 0')
        rp = Path(args.risk_pretrained) if Path(args.risk_pretrained).is_file() \
            else OUTPUT / args.risk_pretrained
        trainer.risk.load_state_dict(torch.load(rp, weights_only=False))
        trainer.risk_online = False
        risk_pretrained = dict(path=str(rp), sha256=sha256_file(rp), online_update=False)

    init_stats = load_pretrained(trainer, init_from) if init_from is not None else None
    if init_stats is not None:
        print(f'[init-from] {init_stats}', flush=True)
    relabel = None
    if args.aligned_reward:
        trainer.fallback_is_failure = True
        trainer.fallback_penalty = float(REWARD.w_violation)
        # The loaded replay was written under the old reward: re-express every transition that
        # the acceptance gate calls a failure as a terminal violation with the same penalty.
        n_sub = n_fb = 0
        entries = list(trainer.buffer.buffer)
        for i, row in enumerate(entries):
            o_, a_, r_, op_, dfv_, kind_, ctx_, meta_ = row
            if kind_ == 2.0:
                continue
            sub = float(meta_['max_abs_n']) > HARD_N_MAX
            fb_ = float(meta_['fallback_used']) > 0.5
            if sub or fb_:
                n_sub += int(sub)
                n_fb += int(fb_ and not sub)
                meta_ = dict(meta_)
                entries[i] = (o_, a_, float(r_) - float(REWARD.w_violation) * (1.0 if kind_ != 2.0 else 0.0),
                              op_, 1.0, 2.0, ctx_, meta_)
        trainer.buffer.buffer.clear()
        trainer.buffer.buffer.extend(entries)
        relabel = dict(substep_excess=n_sub, fallback=n_fb, buffer=len(entries),
                       penalty=float(REWARD.w_violation))
        print(f'[aligned-reward] relabelled {relabel}', flush=True)
    chain_gate = None
    if args.actor_chain_verdict:
        gate_path = Path(args.actor_chain_verdict)
        if not gate_path.is_file():
            gate_path = OUTPUT / args.actor_chain_verdict
        if not gate_path.is_file():
            raise FileNotFoundError(args.actor_chain_verdict)
        gate_verdict = json.loads(gate_path.read_text())
        if not gate_verdict.get('release_gate_passed'):
            raise SystemExit(f'actor chain gate did not pass: {gate_path}')
        if init_from is None or init_stats is None:
            raise SystemExit('--actor-chain-verdict requires --init-from')
        if (gate_verdict.get('run') != init_from.name
                or int(gate_verdict.get('step', -1)) != int(init_stats['step'])):
            raise SystemExit('actor chain verdict does not match --init-from checkpoint: '
                             f"verdict={gate_verdict.get('run')}@{gate_verdict.get('step')}, "
                             f'init={init_from.name}@{init_stats["step"]}')
        chain_gate = dict(path=str(gate_path.resolve()), sha256=sha256_file(gate_path),
                          verdict=gate_verdict)

    # plan 3: align the deterministic policy with MU_START for EVERY state, so the step-0
    # validation still reproduces the baseline scan point at that mu. With an MLP the old
    # `mlp.param[0] = ...` would raise (param is None once hidden_dims is set) and an
    # orthogonal init would emit a different random mu per state; see align_actor_to_anchor.
    actor_init = align_actor_to_anchor(trainer.pi, mu_start)

    # 9.4: everything needed to reinterpret the entropy numbers later.
    log_scale = float(torch.log(trainer.pi.param_distribution.scale).sum())
    entropy_cfg = dict(entropy_coordinate='z', mu_center=float(trainer.pi.param_distribution.loc[0]),
                       mu_half_width=float(trainer.pi.param_distribution.scale[0]),
                       target_entropy=trainer.target_entropy, entropy_norm=trainer.entropy_norm,
                       log_scale=log_scale, mu_box=list(mu_box), mu_start=mu_start,
                       upstream_mu_default_not_used=0.1)
    n_actor = sum(q.numel() for q in trainer.pi.mlp.parameters())
    save_json(out / 'run_config.json', dict(
        stage=args.stage, steps=steps, trainer=asdict(cfg), controller=kwargs,
        reward=asdict(REWARD), timeout_penalty=TIMEOUT_PENALTY,
        plant_substeps=PLANT_SUBSTEPS, saturation=SATURATION, dt=DT, max_steps=MAX_STEPS,
        nominal_n_max=NOMINAL_N_MAX, hard_n_max=HARD_N_MAX,
        schedule=sched, actor_start_step=actor_start_step,
        critic_min_updates=critic_min_updates, policy_delay=2,
        entropy=entropy_cfg, baseline_gate=gate,
        # ---- plan 2/3/9: everything exp11 changed about the learning problem
        actor=dict(kind=args.actor, extractor='race_car_actor',
                   hidden_dims=list(ACTOR_HIDDEN_DIMS) if args.actor == 'state' else None,
                   activation=ACTOR_ACTIVATION, weight_init=ACTOR_WEIGHT_INIT,
                   n_parameters=int(n_actor), init=actor_init,
                   observation_dim=int(trainer.train_env.observation_space.shape[0]),
                   actor_input_dim=int(trainer.pi.extractor.output_size)),
        curvature_preview=list(CURVATURE_PREVIEW),
        group=args.group,
        replay=dict(stratified=bool(stratified),
                    quota=dict(DEFAULT_QUOTA) if stratified else None,
                    risk_horizon=RISK_HORIZON,
                    fields=list(__import__('instrumented_trainer').META_FIELDS)),
        risk=dict(enabled=trainer.risk is not None, lr=args.lr_risk,
                  lambda_risk=float(lambda_risk), hidden_dims=[256, 256],
                  extractor='scaling', start_step=int(getattr(trainer, 'risk_start_step', 0)),
                  n_parameters=(sum(q.numel() for q in trainer.risk.parameters())
                                if trainer.risk is not None else 0)),
        pair_supervision=pair_cfg,
        cliff_pair_supervision=cliff_pair_cfg,
        task1_r2=dict(refresh=refresh_cfg, train_init_jitter=bool(args.train_init_jitter),
                      risk_pretrained=risk_pretrained, aligned_reward=bool(args.aligned_reward),
                      aligned_relabel=relabel, actor_start_override=args.actor_start),
        mask_simultaneous_active=bool(args.mask_active_set),
        kkt_mask_tol=trainer.kkt_mask_tol,
        skip_frozen_actor_solve=bool(trainer.skip_frozen_actor_solve),
        actor_terms=args.actor_terms,
        switches=run_switches(), mu_start=mu_start, baseline=args.baseline,
        episode_id_base=trainer.episode_id_base,
        freeze_actor=bool(args.freeze_actor),
        prefill=prefill_stats,
        # plan 8: "report online steps, offline/boundary collection steps and gradient
        # updates separately". A stage-1 initialisation carries all three from another run.
        init_from=init_stats,
        actor_chain_gate=chain_gate,
        mu_box_used=list(mu_box),
        a_lat=dict(limit=ALAT_MAX, w_alat=W_ALAT, w_alat_event=W_ALAT_EVENT,
                   near_boundary_alat_fraction=NEAR_BOUNDARY_ALAT_FRACTION,
                   near_boundary_n_fraction=NEAR_BOUNDARY_N_FRACTION,
                   in_acceptance_order=False,
                   in_reward=bool(W_ALAT or W_ALAT_EVENT),
                   per_step_penalty=W_ALAT_EVENT * DT,
                   derivation='docs/02: 19.51/step is the minimum that makes mu=0.080 the '
                              'reward argmax over exp10 28-point scan; 60.0 = w_violation*dt'),
        deviations_from_checklist=[
            f'update_freq={cfg.update_freq} (section 11.1 says 8, section 24 says 16; D3 chose 8). '
            'Stage 1 uses 1 so that a 2k-step run reaches the 2k critic/risk updates the plan '
            'asks for, instead of 250.',
            'gamma=0.995 not 0.99, so dt/(1-gamma) stays 20 s as section 10 HEADING asks (docs/07).',
            f'actor box {list(mu_box)} is not fully safe: 0.085 leaves the track and '
            '0.030-0.035 times out. Deliberate, so the optimum is interior and both failure '
            'terms are reachable (exp10 docs/05, docs/08).',
            'mu parameter factory copied to mu_params.py so the box need not contain 0.1.',
            'section 8.1 target fallback for a failed NEXT-state solve is not implemented; '
            'those non-terminal samples are dropped from the critic batch and the dropped '
            'fraction is logged as critic_dropped_nonterminal_fraction.',
            f'schedule scaled by steps/{REFERENCE_STEPS} with floors for mini runs.',
            # ---- exp11 (these CLOSE exp10 deviations rather than adding new ones)
            'plan 2/3: the actor is a state policy (race_car_actor extractor + '
            f'{list(ACTOR_HIDDEN_DIMS)} MLP) on an observation extended by the curvature '
            f'preview {list(CURVATURE_PREVIEW)}. exp10 had hidden_dims=None.',
            'plan 3: the output layer is zero-initialised so step 0 is numerically identical '
            'to exp10 (same mu, same exploration width) -- the hidden layers therefore see no '
            'gradient on the FIRST update and start moving on the second.',
            'exp12 step A: a_lat is measured on the PLANT and reported, but does not enter '
            'checkpoint acceptance; primary safety uses all-substep max|n| <= 0.17 m, while '
            '0.12 m nominal-band usage is reported separately.',
            f'plan 9: a_lat enters the REWARD only if w_alat > 0; here w_alat={W_ALAT}. '
            'At 0 the reward is exp10\'s exactly and the grip-optimal mu is NOT the '
            'reward-optimal one -- see docs/02 for the consequence.',
            'plan 7: section 19 of the P0 checklist is now implemented -- stratified replay '
            f'(quota {dict(DEFAULT_QUOTA)}) and a risk model C_psi(obs, mu) trained on '
            f'"risk event (off-track OR a_lat > 4 on the plant) within {RISK_HORIZON} steps"; the '
            'failure view holds the events themselves, their run-up is near-boundary. '
            + ('ACTIVE in this run.' if stratified else 'INACTIVE in this run (group p1).'),
            'plan 7: risk labels are written retroactively by mutating the stored meta dict. '
            'No transition is duplicated, and no reward or done flag is altered.',
            'plan 12: the known-bad active set (grip and e_c active together) is always '
            'measured as both_active_fraction and is excluded from the task gradient only '
            f'with --mask-active-set (here {bool(args.mask_active_set)}).',
        ]))

    log(f'stage {args.stage} / 组 {args.group}: {steps} 步（{name}）',
        f'开关 {switches["alat_mode"]}/{switches["plant_mode"]}/{switches["warm_start_mode"]}/'
        f'{switches["solver_profile"]}，baseline {args.baseline}。'
        f'μ box={list(mu_box)}，起始 μ={mu_start}（baseline 一圈 {start_point["lap_time_interp_s"]:.4f} s），'
        f'γ={GAMMA}，lr_pi={args.lr_pi}，target_entropy=-2（z 坐标），'
        f'update_freq={cfg.update_freq}，policy_delay=2，'
        f'threads={args.threads}。actor 释放于 step≥{trainer.actor_start_step} 且 critic 更新≥{critic_min_updates}。'
        f'\n\n**exp11 改动**：actor = '
        + (f'race_car_actor + {list(ACTOR_HIDDEN_DIMS)} MLP，' if args.actor == 'state'
           else '全局两标量（exp10 结构，exp11 reward），')
        + f'{n_actor} 参数（exp10 是 2 个全局标量）；观测 {trainer.train_env.observation_space.shape[0]} 维'
        f'（曲率预览 {list(CURVATURE_PREVIEW)}），actor 只看 {trainer.pi.extractor.output_size} 维。'
        f'分层 replay {"开" if stratified else "关"}，风险头 λ={lambda_risk}，'
        f'w_alat={W_ALAT}/w_alat_event={W_ALAT_EVENT}（{W_ALAT_EVENT*DT:g}/步），'
        f'active-set mask {bool(args.mask_active_set)}；'
        f'pair supervision={pair_cfg["enabled"]}（weight={pair_weight:g}，mode={args.pair_loss_mode}）。'
        f'\n\n配置：`{name}/run_config.json`')
    start = time.monotonic()
    score = trainer.run()
    elapsed = time.monotonic() - start
    save_json(out / 'timing.json', dict(wall_time_s=elapsed, train_steps=trainer.state.step,
                                        final_score=score, seconds_per_step=elapsed / max(1, trainer.state.step),
                                        critic_updates=getattr(trainer, 'critic_updates', 0),
                                        actor_updates=getattr(trainer, 'actor_updates', 0),
                                        alpha_updates=getattr(trainer, 'alpha_updates', 0),
                                        risk_updates=getattr(trainer, 'risk_updates', 0)))
    print(f'[done] stage={args.stage} steps={trainer.state.step} score={score} '
          f'wall={elapsed:.1f}s critic_updates={getattr(trainer, "critic_updates", 0)} '
          f'actor_updates={getattr(trainer, "actor_updates", 0)}', flush=True)
    log(f'stage {args.stage} 完成', f'步数 {trainer.state.step}；score={score}；耗时 {elapsed:.1f} s；'
        f'critic 更新 {getattr(trainer, "critic_updates", 0)}，actor 更新 {getattr(trainer, "actor_updates", 0)}。')


if __name__ == '__main__':
    main()
