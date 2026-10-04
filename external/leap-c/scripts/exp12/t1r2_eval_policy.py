"""Task-1 round 2: evaluate SAC-FOP actor checkpoints on the D2 start grid.

Same starts (seed 0 + jittered seeds 3000..3028), same plant, same rollout/fallback/acceptance
code as t1r2_fixed_landscape.py, so every checkpoint is paired start-by-start with the fixed-mu
curve. Reports, per checkpoint:

  acceptable rate (Wilson 95%), mean acceptable lap time,
  lap-mean mu, within-lap mu std / P90-P10, fraction of steps within 0.002 of the box ceiling,
  mu by track segment (before / in / after the danger corner at s 6.8-8.4).

  python t1r2_eval_policy.py --run task1_r2/runA --steps 1000,2000,3000 --shard 0/2
  python t1r2_eval_policy.py --run task1_r2/runA --stage aggregate
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import torch

from common import (OUTPUT, Fallback, annotate_acceptance, configure_run, make_controller,
                    rollout, save_json)
from evaluate import apply_run_switches, load_actor
from prefill_boundary import make_perturbed_env, INIT_JITTER
from t1r2_fixed_landscape import wilson

SEGMENTS = {"start_to_6.8": (-3.0, 6.8), "danger_6.8_8.4": (6.8, 8.4), "after_8.4": (8.4, 99.0)}


def collect(run: Path, steps, shard: str, seeds, scales, out_name: str = "t1r2_eval") -> None:
    cfg = json.loads((run / "run_config.json").read_text())
    apply_run_switches(cfg)
    box = cfg.get("mu_box_used") or cfg["controller"]["mu_bounds"]
    index, count = (int(x) for x in shard.split("/"))
    out = run / out_name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    dest = out / "raw" / f"shard{index}of{count}.jsonl"
    done = set()
    for p in (out / "raw").glob("shard*.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    jobs = [(st, sc, seed) for st in steps for sc in scales for seed in seeds]
    loaded = {}
    for j, (st, sc, seed) in enumerate(jobs):
        key = f"step{st}_sc{sc[0]:.3f},{sc[1]:.3f},{sc[2]:.3f}_seed{seed}"
        if j % count != index or key in done:
            continue
        if st not in loaded:
            loaded.clear()
            pi, _, kwargs, _ = load_actor(run, st)
            # single-threaded solver for parallel evaluation (threads do not change results,
            # exp12 docs/07); same swap SmokeTrainer.validate does
            kwargs = {**kwargs, "threads": 1}
            pi.controller = make_controller(**kwargs)
            loaded[st] = (pi, kwargs, Fallback(kwargs, make_perturbed_env(sc).unwrapped.cfg))
        pi, kwargs, fallback = loaded[st]
        env = make_perturbed_env(sc, None if seed == 0 else INIT_JITTER, seed=seed)
        result, rows = rollout(pi.controller, policy=pi, fallback=fallback, env=env, seed=seed,
                               diagnostics=False)
        annotate_acceptance(result)
        s = np.array([r["x0"] for r in rows])
        mu = np.array([r["mu"] for r in rows])
        on = s > 0
        rec = {k: v for k, v in result.items() if not isinstance(v, (dict, list))}
        rec.update(key=key, step=st, scales=list(sc), seed=seed,
                   mu_p10=float(np.percentile(mu[on], 10)) if on.any() else None,
                   mu_p90=float(np.percentile(mu[on], 90)) if on.any() else None,
                   ceiling_fraction=float(np.mean(mu >= box[1] - 0.002)),
                   **{f"mu_{k}": (float(mu[(s >= a) & (s < b)].mean()) if ((s >= a) & (s < b)).any() else None)
                      for k, (a, b) in SEGMENTS.items()})
        with dest.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{shard}] {key} ok={rec['is_acceptable_hard_max']} lap={rec['lap_time_interp_s']} "
              f"mu={rec['mu']:.4f} p10-p90={rec['mu_p10']}-{rec['mu_p90']} ceil={rec['ceiling_fraction']:.2f}",
              flush=True)


def aggregate(run: Path, out_name: str = "t1r2_eval") -> dict:
    out = run / out_name
    rows = {}
    for p in sorted((out / "raw").glob("shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    groups = {}
    for r in rows.values():
        groups.setdefault((r["step"], tuple(r["scales"])), []).append(r)
    table = []
    for (st, sc), rs in sorted(groups.items()):
        ok = [r for r in rs if r["is_acceptable_hard_max"]]
        laps = [r["lap_time_interp_s"] for r in ok if r["lap_time_interp_s"] is not None]
        table.append(dict(
            step=st, scales=list(sc), n=len(rs), acceptable=len(ok),
            acceptable_rate=len(ok) / len(rs), acceptable_wilson95=wilson(len(ok), len(rs)),
            lap_mean_acceptable=float(np.mean(laps)) if laps else None,
            mu_lap_mean=float(np.mean([r["mu"] for r in rs])),
            mu_within_lap_std=float(np.mean([r["mu_std"] for r in rs])),
            mu_p90_minus_p10=float(np.mean([r["mu_p90"] - r["mu_p10"] for r in rs if r["mu_p10"] is not None])),
            ceiling_fraction=float(np.mean([r["ceiling_fraction"] for r in rs])),
            **{f"mu_{k}": float(np.mean([r[f'mu_{k}'] for r in rs if r[f'mu_{k}'] is not None]))
               for k in SEGMENTS},
            off_track=sum(bool(r["violation"]) for r in rs),
            hard_excess_laps=sum(r["hard_boundary_excess"] > 0 for r in rs),
            solver_or_fallback_laps=sum((r["solver_failures"] > 0) or (r["fallback_count"] > 0) for r in rs)))
    res = {"schema": "t1r2_eval_policy_v1", "run": str(run), "table": table}
    save_json(out / "summary.json", res)
    for t in table:
        print(f"step {t['step']} {t['scales']} ok={t['acceptable']}/{t['n']} lap_ok={t['lap_mean_acceptable']} "
              f"mu={t['mu_lap_mean']:.4f} std={t['mu_within_lap_std']:.4f} p90-p10={t['mu_p90_minus_p10']:.4f} "
              f"ceil={t['ceiling_fraction']:.2f} seg={t['mu_start_to_6.8']:.4f}/{t['mu_danger_6.8_8.4']:.4f}/{t['mu_after_8.4']:.4f}")
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stage", choices=("collect", "aggregate"), default="collect")
    p.add_argument("--steps", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--seed0", type=int, default=3000)
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--scales", default="1,1,1")
    p.add_argument("--no-nominal-start", action="store_true",
                   help="only jittered seeds seed0..seed0+n-1 (fresh confirmation set)")
    p.add_argument("--out-name", default="t1r2_eval",
                   help="sub-directory of the run for raw/summary (keeps confirmation separate)")
    a = p.parse_args()
    torch.set_num_threads(1)
    run = Path(a.run) if Path(a.run).is_dir() else OUTPUT / a.run
    configure_run()
    if a.stage == "collect":
        steps = [int(x) for x in a.steps.split(",") if x]
        seeds = (list(range(a.seed0, a.seed0 + a.n_seeds)) if a.no_nominal_start
                 else [0] + list(range(a.seed0, a.seed0 + a.n_seeds - 1)))
        scales = [tuple(float(x) for x in item.split(",")) for item in a.scales.split(";")]
        collect(run, steps, a.shard, seeds, scales, a.out_name)
    else:
        aggregate(run, a.out_name)


if __name__ == "__main__":
    main()
