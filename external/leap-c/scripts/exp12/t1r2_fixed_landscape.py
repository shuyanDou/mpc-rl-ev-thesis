"""Task-1 round 2, D2: fixed-mu safety/lap-time landscape over MANY starts (and plants).

exp12 compared controllers on 1-3 deterministic starts. The closed loop is branchy (lap time
jumps 6.7 <-> 7.1 s between mu=.1162 and .1163), so a single start is one draw of a chaotic
function. This script estimates P(acceptable | mu) and the lap-time distribution per mu on a
fixed grid of start seeds, which is

  * the reference curve for the "same-mean fixed mu" counterfactual of any learned policy,
  * the evidence for where to put the actor's mu cap,
  * reusable as the fixed-mu frontier of task 2 (same rollout/acceptance code).

Every lap uses common.rollout + the layered Fallback + annotate_acceptance, i.e. exactly the
evaluate.py semantics (hard gate: completion, all-substep |n|<=0.17, no timeout, no solver
failure, no fallback).

  python t1r2_fixed_landscape.py --stage collect --shard 0/4
  python t1r2_fixed_landscape.py --stage aggregate
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import torch

from common import (OUTPUT, MU_BOX_SCAN, MU_START, Fallback, annotate_acceptance, configure_run,
                    controller_kwargs, log_file_for, make_controller, rollout, save_json)
from prefill_boundary import make_perturbed_env, INIT_JITTER

DEFAULT_MUS = (0.10, 0.105, 0.11, 0.1125, 0.115, 0.1169, 0.12, 0.1225, 0.125, 0.1275,
               0.13, 0.135, 0.14, 0.145, 0.15)


def parse_scales(text: str) -> list[tuple[float, float, float]]:
    out = []
    for item in text.split(";"):
        a, b, c = (float(x) for x in item.split(","))
        out.append((a, b, c))
    return out


def job_list(mus, scales, seeds):
    return [(mu, sc, seed) for sc in scales for mu in mus for seed in seeds]


def key(mu, sc, seed) -> str:
    return f"mu{mu:.5f}_sc{sc[0]:.3f},{sc[1]:.3f},{sc[2]:.3f}_seed{seed}"


def collect(output: Path, shard: str, mus, scales, seeds) -> None:
    switches = configure_run(alat_mode="report", plant_mode="nominal",
                             warm_start_mode="shifted", solver_profile="smooth")
    kwargs = controller_kwargs(threads=1, mu_bounds=MU_BOX_SCAN, mu_default=MU_START,
                               warm_start_mode=switches["warm_start_mode"],
                               solver_profile=switches["solver_profile"])
    index, count = (int(x) for x in shard.split("/"))
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / f"shard{index}of{count}.jsonl"
    done = set()
    for p in raw.glob("shard*.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    controller = make_controller(**kwargs)
    fallback = None
    for j, (mu, sc, seed) in enumerate(job_list(mus, scales, seeds)):
        if j % count != index or key(mu, sc, seed) in done:
            continue
        env = make_perturbed_env(sc, None if seed == 0 else INIT_JITTER, seed=seed)
        if fallback is None:
            fallback = Fallback(kwargs, env.unwrapped.cfg)
        result, _ = rollout(controller, mu=mu, fallback=fallback, env=env, seed=seed,
                            diagnostics=False)
        annotate_acceptance(result)
        rec = {k: v for k, v in result.items() if not isinstance(v, (dict, list))}
        rec.update(key=key(mu, sc, seed), mu_fixed=mu, scales=list(sc), seed=seed)
        with dest.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{shard}] {rec['key']} ok={rec['is_acceptable_hard_max']} "
              f"lap={rec['lap_time_interp_s']} maxn={rec['max_abs_n']:.4f}", flush=True)
    save_json(output / f"config_shard{index}.json", dict(switches=switches, controller=kwargs))


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - hw), float(c + hw)]


def aggregate(output: Path) -> dict:
    rows = {}
    for p in sorted((output / "raw").glob("shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    groups = {}
    for r in rows.values():
        groups.setdefault((tuple(r["scales"]), r["mu_fixed"]), []).append(r)
    table = []
    for (sc, mu), rs in sorted(groups.items()):
        ok = [r for r in rs if r["is_acceptable_hard_max"]]
        laps = [r["lap_time_interp_s"] for r in ok if r["lap_time_interp_s"] is not None]
        all_laps = [r["lap_time_interp_s"] for r in rs if r["completion"] and r["lap_time_interp_s"]]
        table.append(dict(
            scales=list(sc), mu=mu, n=len(rs), acceptable=len(ok),
            acceptable_rate=len(ok) / len(rs), acceptable_wilson95=wilson(len(ok), len(rs)),
            completion=sum(r["completion"] for r in rs),
            off_track=sum(bool(r["violation"]) for r in rs),
            hard_excess_laps=sum(r["hard_boundary_excess"] > 0 for r in rs),
            solver_or_fallback_laps=sum((r["solver_failures"] > 0) or (r["fallback_count"] > 0) for r in rs),
            timeouts=sum(bool(r["timeout"]) for r in rs),
            lap_mean_acceptable=float(np.mean(laps)) if laps else None,
            lap_median_acceptable=float(np.median(laps)) if laps else None,
            lap_p10_p90_acceptable=[float(np.percentile(laps, 10)), float(np.percentile(laps, 90))] if laps else None,
            lap_mean_completed=float(np.mean(all_laps)) if all_laps else None,
            fast_branch_fraction_completed=float(np.mean(np.array(all_laps) < 6.9)) if all_laps else None,
            max_abs_n_median=float(np.median([r["max_abs_n"] for r in rs])),
            max_abs_n_p90=float(np.percentile([r["max_abs_n"] for r in rs], 90)),
        ))
    out = {"schema": "t1r2_fixed_landscape_v1", "laps": len(rows), "table": table}
    save_json(output / "summary.json", out)
    for t in table:
        print(f"{t['scales']} mu={t['mu']:.4f} ok={t['acceptable']}/{t['n']} "
              f"[{t['acceptable_wilson95'][0]:.2f},{t['acceptable_wilson95'][1]:.2f}] "
              f"lap_ok={t['lap_mean_acceptable']} fast={t['fast_branch_fraction_completed']} "
              f"off={t['off_track']} hardx={t['hard_excess_laps']} solv={t['solver_or_fallback_laps']} "
              f"to={t['timeouts']} maxn_med={t['max_abs_n_median']:.4f}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("collect", "aggregate"), required=True)
    p.add_argument("--output", default="task1_r2/d2_fixed_landscape")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--mus", default=",".join(str(m) for m in DEFAULT_MUS))
    p.add_argument("--scales", default="1,1,1")
    p.add_argument("--seed0", type=int, default=3000)
    p.add_argument("--n-seeds", type=int, default=30,
                   help="seed 0 (nominal start) + n-1 jittered starts seed0..")
    p.add_argument("--no-nominal-start", action="store_true",
                   help="use only jittered seeds seed0..seed0+n-1 (fresh confirmation set)")
    a = p.parse_args()
    torch.set_num_threads(1)
    output = OUTPUT / a.output
    output.mkdir(parents=True, exist_ok=True)
    configure_run(log_file=log_file_for(a.output))
    mus = [float(x) for x in a.mus.split(",")]
    seeds = (list(range(a.seed0, a.seed0 + a.n_seeds)) if a.no_nominal_start
             else [0] + list(range(a.seed0, a.seed0 + a.n_seeds - 1)))
    if a.stage == "collect":
        collect(output, a.shard, mus, parse_scales(a.scales), seeds)
    else:
        aggregate(output)


if __name__ == "__main__":
    main()
