"""Task-1 round 2: on-policy pair refresh inside SAC-FOP training (exp13.md, remedy 2).

Every ``trainer.refresh_every`` environment steps (checked at episode boundaries, after the actor
has been released) the trainer calls ``refresh_pairs``:

1. source states = replay transitions written since the previous refresh, i.e. states visited by
   the CURRENT policy (primary solve converged, no fallback, finite); near-boundary states are
   oversampled exactly as in collect_onpolicy_pairs.weighted_sample;
2. centre = the current deterministic mu(s); candidates mu(s) -+ h, clipped into the actor box;
3. each candidate solves the stored MPC context without shifting, executes that first action on a
   restored plant, then the CURRENT deterministic actor finishes the episode;
4. both safe -> a smooth pair (dG = discounted return difference) for the slope loss;
   exactly one safe -> a cliff pair (dG = +-1) for the rank loss; otherwise discarded.

The new records are appended to the trainer's live PairDatasets. Nothing is written into the
transition replay and the rollouts are not counted as online environment steps; their number is
logged in ``refresh_log.jsonl`` so the extra interaction is reported separately.
"""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import torch

from common import no_shift
from probe_critic import restore

HARD_N_MAX = 0.17


def _safe(end: str, failures: int, max_abs_n) -> bool:
    return bool(end == "lap" and failures == 0 and max_abs_n is not None
                and np.isfinite(max_abs_n) and max_abs_n <= HARD_N_MAX)


def _candidate(trainer, obs: np.ndarray, ctx, meta: dict, mu: float, gamma: float) -> dict:
    pi = trainer.pi
    tensor_obs = torch.as_tensor(obs, dtype=torch.float32)[None]
    with torch.no_grad(), no_shift(pi.controller):
        context, action = pi.controller(tensor_obs, torch.tensor([[mu]], dtype=torch.float32),
                                        ctx=copy.deepcopy(ctx))
    status0 = int(np.asarray(context.status).reshape(-1)[0])
    u0 = action.detach().cpu().numpy()[0].astype(float)
    if status0 != 0 or not np.isfinite(u0).all():
        return dict(mu=mu, u0=u0.tolist(), G=None, end="first_solver_failure", safe=False, steps=0)
    env, _ = restore(obs, meta)
    o, r, te, tr, info = env.step(u0)
    total, disc, steps, failures = float(r), 1.0, 1, 0
    max_abs_n = float(info["exp"]["max_abs_n_substep"])
    while not (te or tr):
        with torch.no_grad():
            res = pi(torch.as_tensor(o, dtype=torch.float32)[None], context, deterministic=True)
        context, act = res.ctx, res.action
        st = int(np.asarray(context.status).reshape(-1)[0])
        u = act.detach().cpu().numpy()[0].astype(float)
        if st != 0 or not np.isfinite(u).all():
            failures += 1
            break
        o, r, te, tr, info = env.step(u)
        disc *= gamma
        total += disc * float(r)
        steps += 1
        max_abs_n = max(max_abs_n, float(info["exp"]["max_abs_n_substep"]))
    end = ("continuation_solver_failure" if failures else "lap" if te else
           "off_track" if info.get("task", {}).get("violation", False) else "timeout")
    env.close()
    return dict(mu=mu, u0=u0.tolist(), G=total, end=end, steps=steps,
                safe=_safe(end, failures, max_abs_n), max_abs_n=max_abs_n)


def refresh_pairs(trainer, since_step: int) -> dict:
    t0 = time.time()
    rng = trainer._refresh_rng
    lo_box, hi_box = trainer.refresh_mu_box
    h = float(trainer.refresh_h)
    entries = [row for row in trainer.buffer.buffer
               if float(row[7]["global_step"]) >= since_step
               and int(float(row[7]["primary_status"])) == 0
               and int(float(row[7]["fallback_used"])) == 0
               and np.isfinite(np.asarray(row[0], dtype=float)).all()]
    if len(entries) > trainer.refresh_states:
        w = np.array([1.0 + 5.0 * float(r[7]["near_boundary"])
                      + 3.0 * min(abs(float(r[7]["max_abs_n"])) / HARD_N_MAX, 1.0)
                      for r in entries])
        idx = rng.choice(len(entries), size=trainer.refresh_states, replace=False, p=w / w.sum())
        entries = [entries[int(i)] for i in sorted(idx)]
    smooth, cliff, discarded, rollouts = [], [], 0, 0
    was_training = trainer.pi.training
    trainer.pi.eval()
    try:
        for row in entries:
            obs = np.asarray(row[0], dtype=np.float32)
            meta = {k: float(v) for k, v in row[7].items()}
            with torch.no_grad():
                centre = float(trainer.pi(torch.as_tensor(obs)[None], deterministic=True,
                                          only_param=True).param.reshape(-1)[0])
            mu_lo, mu_hi = max(lo_box, centre - h), min(hi_box, centre + h)
            if mu_hi - mu_lo < 0.5 * h:
                discarded += 1
                continue
            rollouts += 2
            lo = _candidate(trainer, obs, row[6], meta, mu_lo, trainer.cfg.gamma)
            hi = _candidate(trainer, obs, row[6], meta, mu_hi, trainer.cfg.gamma)
            base = dict(obs=obs.tolist(), u_lo=lo["u0"], u_hi=hi["u0"], mu_lo=mu_lo, mu_hi=mu_hi,
                        h=h, weight=1.0, centre=centre, refresh_step=int(trainer.state.step),
                        source_episode=int(meta["episode_id"]), source_step=int(meta["step_id"]),
                        end_lo=lo["end"], end_hi=hi["end"])
            usable = (lo["G"] is not None and hi["G"] is not None
                      and np.isfinite(lo["u0"]).all() and np.isfinite(hi["u0"]).all())
            if usable and lo["safe"] and hi["safe"]:
                smooth.append(base | dict(g_lo=lo["G"], g_hi=hi["G"], dG=hi["G"] - lo["G"]))
            elif usable and lo["safe"] != hi["safe"]:
                sign = 1.0 if hi["safe"] else -1.0
                cliff.append(base | dict(g_lo=0.0, g_hi=sign, dG=sign))
            else:
                discarded += 1
    finally:
        trainer.pi.train(was_training)
    added_smooth = trainer.pair_buffer.extend(smooth) if trainer.pair_buffer is not None else 0
    added_cliff = (trainer.cliff_pair_buffer.extend(cliff)
                   if trainer.cliff_pair_buffer is not None and trainer.refresh_cliff else 0)
    out_dir = trainer.output_path / "refresh"
    out_dir.mkdir(exist_ok=True)
    for kind, recs in (("smooth", smooth), ("cliff", cliff)):
        with (out_dir / f"{kind}.jsonl").open("a") as fh:
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")
    summary = dict(step=int(trainer.state.step), since_step=int(since_step),
                   candidate_states=len(entries), rollouts=rollouts,
                   smooth=len(smooth), cliff=len(cliff), discarded=discarded,
                   smooth_positive=int(sum(r["dG"] > 0 for r in smooth)),
                   cliff_raise_safer=int(sum(r["dG"] > 0 for r in cliff)),
                   centre_mean=float(np.mean([r["centre"] for r in smooth + cliff])) if smooth + cliff else None,
                   pair_buffer_size=len(trainer.pair_buffer) if trainer.pair_buffer is not None else 0,
                   cliff_buffer_size=len(trainer.cliff_pair_buffer) if trainer.cliff_pair_buffer is not None else 0,
                   added_smooth=added_smooth, added_cliff=added_cliff,
                   wall_s=time.time() - t0)
    with (out_dir / "refresh_log.jsonl").open("a") as fh:
        fh.write(json.dumps(summary) + "\n")
    print("[refresh]", summary, flush=True)
    return summary
