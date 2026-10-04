"""Task-1 round 2, data for a sustained-mu safety critic C(s, mu).

D1 showed that the single-step cliff label (what a one-step critic sees) has no stable
direction. A risk signal that IS learnable has to aggregate over time. This script labels

    y(s, mu) = 1  if holding mu FIXED from state s to the end of the lap is NOT acceptable
               (hard-max 0.17 exceeded, off-track, timeout, solver failure)

Source states come from base laps with jittered starts (INIT_JITTER, nominal plant) at a base
mu cycling over BASE_MUS, so the state distribution is wider than one trajectory family.
At BRANCHES evenly spread steps of every base lap, the stored MPC context is copied and the
lap is continued at each mu in BRANCH_MUS. Splits are by base lap (every 5th lap = holdout).

  python t1r2_sustain_data.py --stage collect --shard 0/4
  python t1r2_sustain_data.py --stage aggregate
"""
from __future__ import annotations

from pathlib import Path
import argparse
import copy
import json

import numpy as np
import torch

from common import (OUTPUT, MU_BOX_SCAN, MU_START, annotate_acceptance, configure_run,
                    controller_kwargs, log_file_for, make_controller, save_json)
from prefill_boundary import make_perturbed_env, INIT_JITTER
from probe_critic import restore

HARD_N_MAX = 0.17
BASE_MUS = (0.11, 0.12, 0.13)
BRANCH_MUS = (0.10, 0.11, 0.12, 0.13, 0.14, 0.15)
BRANCHES = 8


def continue_fixed(controller, obs, ctx, step_id, mu, gamma):
    """Hold mu from this state to the end; same solve/no-shift convention as the pair data."""
    from common import no_shift
    tensor_obs = torch.as_tensor(obs, dtype=torch.float32)[None]
    with torch.no_grad(), no_shift(controller):
        context, action = controller(tensor_obs, torch.tensor([[mu]], dtype=torch.float32),
                                     ctx=copy.deepcopy(ctx))
    st = int(np.asarray(context.status).reshape(-1)[0])
    u = action.detach().cpu().numpy()[0].astype(float)
    if st != 0 or not np.isfinite(u).all():
        return dict(end="first_solver_failure", G=None, max_abs_n=None, steps=0, safe=False)
    env, _ = restore(obs, {"step_id": step_id})
    o, r, te, tr, info = env.step(u)
    total, disc, steps, fail = float(r), 1.0, 1, 0
    mx = float(info["exp"]["max_abs_n_substep"])
    while not (te or tr):
        with torch.no_grad():
            context, action = controller(torch.as_tensor(o, dtype=torch.float32)[None],
                                         torch.tensor([[mu]], dtype=torch.float32), ctx=context)
        st = int(np.asarray(context.status).reshape(-1)[0])
        u = action.detach().cpu().numpy()[0].astype(float)
        if st != 0 or not np.isfinite(u).all():
            fail += 1
            break
        o, r, te, tr, info = env.step(u)
        disc *= gamma
        total += disc * float(r)
        steps += 1
        mx = max(mx, float(info["exp"]["max_abs_n_substep"]))
    end = ("continuation_solver_failure" if fail else "lap" if te else
           "off_track" if info.get("task", {}).get("violation", False) else "timeout")
    env.close()
    safe = bool(end == "lap" and mx <= HARD_N_MAX)
    return dict(end=end, G=total, max_abs_n=mx, steps=steps, safe=safe)


def base_lap(controller, mu, seed):
    """Closed-loop lap at fixed mu; returns per-step (obs, ctx_before, step_id)."""
    env = make_perturbed_env((1.0, 1.0, 1.0), INIT_JITTER, seed=seed)
    obs, _ = env.reset(seed=seed)
    ctx, rows, done = None, [], False
    while not done:
        tensor_obs = torch.as_tensor(obs, dtype=torch.float32)[None]
        with torch.no_grad():
            new_ctx, action = controller(tensor_obs, torch.tensor([[mu]], dtype=torch.float32), ctx=ctx)
        st = int(np.asarray(new_ctx.status).reshape(-1)[0])
        u = action.detach().cpu().numpy()[0].astype(float)
        # the context the next solve warm-starts from is what a branch must start from
        rows.append(dict(obs=np.asarray(obs, dtype=np.float32).copy(), ctx=copy.deepcopy(new_ctx),
                         step_id=len(rows) + 1, status=st))
        if st != 0 or not np.isfinite(u).all():
            break
        obs, r, te, tr, info = env.step(u)
        done = te or tr
    env.close()
    return rows


def collect(output: Path, shard: str, n_laps: int, seed0: int, gamma: float) -> None:
    configure_run(alat_mode="report", plant_mode="nominal", warm_start_mode="shifted",
                  solver_profile="smooth")
    kwargs = controller_kwargs(threads=1, mu_bounds=MU_BOX_SCAN, mu_default=MU_START,
                               warm_start_mode="shifted", solver_profile="smooth")
    controller = make_controller(**kwargs)
    index, count = (int(x) for x in shard.split("/"))
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / f"shard{index}of{count}.jsonl"
    done = set()
    for p in raw.glob("shard*.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["lap"])
    for lap in range(n_laps):
        if lap % count != index or lap in done:
            continue
        seed, mu0 = seed0 + lap, BASE_MUS[lap % len(BASE_MUS)]
        rows = base_lap(controller, mu0, seed)
        # branch points: evenly spread over the on-track part of the lap (s > 0)
        on = [i for i, r in enumerate(rows) if float(r["obs"][0]) > 0 and r["status"] == 0]
        picks = [on[int(round(k))] for k in np.linspace(0, len(on) - 1, BRANCHES)] if on else []
        recs = []
        for i in picks:
            r = rows[i]
            # Same convention as the replay/pair data: the context is the OUTPUT of the solve at
            # this step, and the branch re-solves the same time index without shifting.
            ctx = r["ctx"]
            for mu in BRANCH_MUS:
                out = continue_fixed(controller, r["obs"], ctx, r["step_id"], mu, gamma)
                recs.append(dict(lap=lap, seed=seed, base_mu=mu0, step_id=r["step_id"],
                                 s=float(r["obs"][0]), obs=r["obs"].tolist(), mu=mu, **out))
        with dest.open("a") as fh:
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")
            if not recs:
                fh.write(json.dumps(dict(lap=lap, seed=seed, base_mu=mu0, empty=True)) + "\n")
        print(f"[{shard}] lap {lap} base_mu={mu0} branches={len(picks)} "
              f"unsafe={sum(not x['safe'] for x in recs)}/{len(recs)}", flush=True)


def aggregate(output: Path) -> dict:
    recs = []
    for p in sorted((output / "raw").glob("shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("empty"):
                    recs.append(r)
    out = {"schema": "t1r2_sustain_data_v1", "records": len(recs),
           "laps": len({r["lap"] for r in recs})}
    by_mu = {}
    for mu in BRANCH_MUS:
        rs = [r for r in recs if abs(r["mu"] - mu) < 1e-9]
        by_mu[f"{mu:.2f}"] = dict(n=len(rs), p_unsafe=float(np.mean([not r["safe"] for r in rs])) if rs else None)
    out["p_unsafe_by_mu"] = by_mu
    bins = [-3, 1, 3.4, 5.5, 6.8, 7.8, 8.3, 20]
    table = {}
    for a, b in zip(bins, bins[1:]):
        row = {}
        for mu in BRANCH_MUS:
            rs = [r for r in recs if a <= r["s"] < b and abs(r["mu"] - mu) < 1e-9]
            row[f"{mu:.2f}"] = (round(float(np.mean([not r["safe"] for r in rs])), 3), len(rs)) if rs else None
        table[f"s[{a},{b})"] = row
    out["p_unsafe_by_s_bin_and_mu"] = table
    save_json(output / "summary.json", out)
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("collect", "aggregate"), required=True)
    p.add_argument("--output", default="task1_r2/sustain_data")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--n-laps", type=int, default=40)
    p.add_argument("--seed0", type=int, default=5000)
    p.add_argument("--gamma", type=float, default=.995)
    a = p.parse_args()
    torch.set_num_threads(1)
    output = OUTPUT / a.output
    output.mkdir(parents=True, exist_ok=True)
    configure_run(log_file=log_file_for(a.output))
    if a.stage == "collect":
        collect(output, a.shard, a.n_laps, a.seed0, a.gamma)
    else:
        aggregate(output)


if __name__ == "__main__":
    main()
