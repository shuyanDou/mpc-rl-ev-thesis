"""Read-only plant-integration diagnostics (checklist 5). No training, no parameter updates.

5.1 open loop: one fixed initial state and one fixed action sequence, integrated at several
    RK4 sub-step counts and under both actuator-saturation semantics.
5.2 closed loop: fixed mu = 0.10, full episode per setting.
5.3 pick the SMALLEST sub-step count that meets the pre-declared stability thresholds.
5.4 compare 'clip once per 0.1 s step' against 'hard saturation inside every sub-step'.
"""
from common import *
import argparse

# 5.3 thresholds declared BEFORE looking at the numbers.
THRESHOLDS = dict(lap_time_rel=0.01,        # < 1 % lap-time change vs the next finer setting
                  max_abs_n_abs=0.005,      # < 5 mm change of the largest lateral deviation
                  state_rel=0.01)           # < 1 % relative final-state error vs ground truth

SUBSTEPS = [1, 2, 5, 10]
REFERENCE_SUBSTEPS = 40     # ground truth for the open-loop comparison
SATURATIONS = ['per_substep', 'per_step']


def open_loop(x0, actions, substeps, saturation):
    """Integrate a fixed action sequence, mirroring RaceCarEnv.step's clip order."""
    env = make_env(substeps, saturation)
    raw = env.unwrapped
    plant = env.plant
    x = np.asarray(x0, dtype=np.float64).copy()
    traj = [x.copy()]
    lo, hi = raw.action_space.low, raw.action_space.high
    for u in actions:
        u = np.clip(np.asarray(u, dtype=np.float64), lo, hi)
        x = plant(x, u, raw.cfg.dt)
        x = np.asarray(x, dtype=np.float64).copy()
        # 'per_step' reproduces the environment: one clip after the whole step.
        x[4] = min(max(x[4], raw.cfg.throttle_min), raw.cfg.throttle_max)
        x[5] = min(max(x[5], raw.cfg.delta_min), raw.cfg.delta_max)
        traj.append(x.copy())
    pathlength = float(raw._pathlength)
    env.close()
    return np.array(traj), pathlength


def crossing_time(states, s_target):
    ix = np.flatnonzero((states[:-1] <= s_target) & (states[1:] > s_target))
    if not len(ix):
        return None
    i = int(ix[0])
    return DT * (i + (s_target - states[i]) / (states[i + 1] - states[i]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='integration_sweep')
    p.add_argument('--mu', type=float, default=MU_DEFAULT)
    args = p.parse_args()
    out = OUTPUT / args.name
    out.mkdir(exist_ok=False)
    kwargs = dict(solver='SQP', n=N_HORIZON, horizon=T_HORIZON, tol=1e-4,
                  rate_scale=1e4, exact=True, mu_bounds=MU_BOX_SCAN)
    assert abs(T_HORIZON / N_HORIZON - DT) < 1e-12, 'shooting interval must equal the control period'
    save_json(out / 'config.json', dict(**kwargs, dt=DT, max_steps=MAX_STEPS, mu=args.mu,
        substeps=SUBSTEPS, reference_substeps=REFERENCE_SUBSTEPS, saturations=SATURATIONS,
        thresholds=THRESHOLDS, reward=dict(w_progress=REWARD.w_progress, w_time=REWARD.w_time,
        w_bonus=REWARD.w_bonus, w_violation=REWARD.w_violation), timeout_penalty=TIMEOUT_PENALTY))

    controller = make_controller(**kwargs)

    # --------------------------------------------------- 5.2 closed loop, every setting
    closed = []
    action_sequences = {}
    for saturation in SATURATIONS:
        for substeps in SUBSTEPS:
            result, rows = rollout(controller, mu=args.mu, substeps=substeps,
                                   saturation=saturation, fallback=None)
            result['saturation'] = saturation
            closed.append(result)
            save_csv(out / f'closed_{saturation}_sub{substeps}.csv', rows)
            action_sequences[(saturation, substeps)] = np.array([[r['u0'], r['u1']] for r in rows])
            print('[closed]', saturation, substeps, {k: result[k] for k in
                  ['steps', 'completion', 'violation', 'timeout', 'lap_time_interp_s', 'score',
                   'solver_failures', 'max_abs_n', 'nominal_boundary_violations',
                   'saturation_steps']}, flush=True)
    save_json(out / 'closed_loop.json', closed)
    save_csv(out / 'closed_loop.csv', [{k: v for k, v in r.items()
                                        if not isinstance(v, dict)} for r in closed])

    # ------------------------------------------------ 5.1 open loop, identical actions
    # The action sequence comes from the finest closed-loop run so it is a realistic,
    # constraint-respecting sequence rather than an arbitrary excitation.
    actions = action_sequences[('per_substep', max(SUBSTEPS))]
    x0 = make_env().reset(seed=0)[0].copy()
    ref_traj, pathlength = open_loop(x0, actions, REFERENCE_SUBSTEPS, 'per_substep')
    rows = []
    for saturation in SATURATIONS:
        for substeps in SUBSTEPS + [REFERENCE_SUBSTEPS]:
            traj, _ = open_loop(x0, actions, substeps, saturation)
            err = np.abs(traj - ref_traj)
            scale = np.maximum(np.abs(ref_traj).max(axis=0), 1e-9)
            rows.append(dict(saturation=saturation, plant_substeps=substeps,
                rk4_step_s=DT / substeps,
                max_state_error=float(err.max()),
                max_state_error_rel=float((err / scale).max()),
                final_state_error=float(np.linalg.norm(traj[-1] - ref_traj[-1])),
                final_state_error_rel=float(np.linalg.norm((traj[-1] - ref_traj[-1]) / scale)),
                final_s=float(traj[-1, 0]), final_v=float(traj[-1, 3]),
                max_abs_n=float(np.abs(traj[:, 1]).max()),
                nominal_violation=bool(np.abs(traj[:, 1]).max() > NOMINAL_N_MAX),
                hard_violation=bool(np.abs(traj[:, 1]).max() > HARD_N_MAX),
                finish_crossing_s=crossing_time(traj[:, 0], pathlength),
                start_crossing_s=crossing_time(traj[:, 0], 0.0),
                max_abs_D=float(np.abs(traj[:, 4]).max()),
                max_abs_delta=float(np.abs(traj[:, 5]).max())))
            print('[open]', rows[-1], flush=True)
    save_csv(out / 'open_loop.csv', rows)
    save_json(out / 'open_loop.json', rows)

    # ----------------------------------------------------------- 5.3 recommendation
    verdict = []
    for saturation in SATURATIONS:
        series = sorted([r for r in closed if r['saturation'] == saturation],
                        key=lambda r: r['plant_substeps'])
        for coarse, fine in zip(series, series[1:]):
            lap_c, lap_f = coarse['lap_time_interp_s'], fine['lap_time_interp_s']
            rel = None if not (lap_c and lap_f) else abs(lap_c - lap_f) / lap_f
            verdict.append(dict(saturation=saturation,
                substeps=coarse['plant_substeps'], finer=fine['plant_substeps'],
                lap_time_rel_change=rel,
                lap_time_ok=bool(rel is not None and rel < THRESHOLDS['lap_time_rel']),
                safety_class_same=bool((coarse['completion'], coarse['violation'], coarse['timeout'],
                    coarse['nominal_boundary_violations'] > 0) ==
                    (fine['completion'], fine['violation'], fine['timeout'],
                     fine['nominal_boundary_violations'] > 0)),
                solver_failures_same=bool(coarse['solver_failures'] == fine['solver_failures']),
                max_abs_n_change=abs(coarse['max_abs_n'] - fine['max_abs_n']),
                max_abs_n_ok=bool(abs(coarse['max_abs_n'] - fine['max_abs_n'])
                                  < THRESHOLDS['max_abs_n_abs'])))
    save_json(out / 'verdict.json', verdict)
    for v in verdict:
        print('[verdict]', v, flush=True)
    log('积分收敛诊断（清单五）',
        f'无训练、无参数更新。dt={DT}，N={N_HORIZON}，固定 μ={args.mu}。'
        f'开环用最细设置的动作序列在 substeps={SUBSTEPS}+{REFERENCE_SUBSTEPS} 下重放；'
        f'闭环对 {SATURATIONS} 两种执行器饱和语义各跑一遍。阈值（事先声明）：{THRESHOLDS}。\n\n'
        f'结果：`{args.name}/closed_loop.csv`、`{args.name}/open_loop.csv`、`{args.name}/verdict.json`')


if __name__ == '__main__':
    main()
