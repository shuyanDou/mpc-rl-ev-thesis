"""Task-1 round 2, D3: does a hand-designed STATE-DEPENDENT mu beat the fixed-mu frontier?

exp12 step C found a curvature-preview schedule (base .10, peak .13, entry gain .75, rate
.015) that was 109 ms faster than the best fixed mu on ONE nominal start, but positive on only
2 of 5 paired scenarios. This script re-evaluates that family on the same start grid as D2
(seed 0 + jittered seeds 3000..), so the comparison with the fixed-mu curve is paired by start.

If no member of the family lies outside the fixed-mu (acceptable-rate, lap-time) frontier,
then the actor's features carry no exploitable state-dependent prize at this start
distribution, and an RL actor cannot be expected to find one either.

Candidates are selected on the D2 seeds; the best ones must be confirmed on fresh seeds
(--seed0 4000) before any claim. Both stages write to separate output directories.

  python t1r2_oracle_landscape.py --stage collect --shard 0/2
  python t1r2_oracle_landscape.py --stage aggregate
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import torch

from common import (OUTPUT, MU_BOX_SCAN, MU_START, Fallback, annotate_acceptance, configure_run,
                    controller_kwargs, log_file_for, make_controller, rollout, save_json)
from continuous_mu_oracle import ContinuousCurvatureMuPolicy, ContinuousMuConfig
from prefill_boundary import make_perturbed_env, INIT_JITTER
from t1r2_fixed_landscape import wilson

# (base_mu, peak_mu, entry_gain, max_delta_mu); peak < base = LOWER mu in corners.
DEFAULT_CANDIDATES = (
    (0.10, 0.13, 0.75, 0.015),     # exp12 step C best (nominal single start)
    (0.10, 0.13, 0.50, 0.015),
    (0.10, 0.14, 0.75, 0.015),
    (0.11, 0.13, 0.75, 0.015),
    (0.11, 0.14, 0.75, 0.015),
    (0.115, 0.13, 0.75, 0.015),
    (0.115, 0.14, 0.75, 0.015),
    (0.105, 0.125, 0.75, 0.010),
    (0.12, 0.14, 0.75, 0.010),
    (0.13, 0.10, 0.75, 0.015),     # inverse: fast straights, slow corners
    (0.125, 0.105, 0.75, 0.015),
    (0.14, 0.11, 0.75, 0.015),
    (0.135, 0.115, 0.50, 0.010),
)


# Position oracle (privileged: uses arc length s, which the actor does NOT observe):
# ("pos", mu_high, mu_low, s_a, s_b, rate) -> mu_low on [s_a, s_b], mu_high elsewhere.
# D1 located 127/192 unsafe max|n| events at s 8.0-8.5, the exit of the short last corner
# (kappa -4 on 7.818-8.210 after a 1 m straight), so the window covers its approach and exit.
POSITION_CANDIDATES = (
    ("pos", 0.13, 0.11, 6.8, 8.4, 0.015),
    ("pos", 0.13, 0.115, 6.8, 8.4, 0.015),
    ("pos", 0.13, 0.10, 6.8, 8.4, 0.015),
    ("pos", 0.14, 0.11, 6.8, 8.4, 0.015),
    ("pos", 0.14, 0.115, 6.8, 8.4, 0.015),
    ("pos", 0.14, 0.12, 6.8, 8.4, 0.015),
    ("pos", 0.15, 0.11, 6.8, 8.4, 0.015),
    ("pos", 0.14, 0.11, 7.3, 8.4, 0.015),
    ("pos", 0.14, 0.11, 6.0, 8.4, 0.015),
)


class PositionMuPolicy:
    """mu_low inside an arc-length window, mu_high elsewhere, with a per-step rate limit."""

    def __init__(self, controller, mu_high, mu_low, s_a, s_b, rate):
        self.controller = controller
        self.mu_high, self.mu_low, self.s_a, self.s_b, self.rate = mu_high, mu_low, s_a, s_b, rate
        self.previous_mu = None

    def __call__(self, obs, ctx=None, deterministic=True):
        from types import SimpleNamespace
        s = float(obs[0, 0])
        target = self.mu_low if self.s_a <= s <= self.s_b else self.mu_high
        if self.previous_mu is None:
            mu = target
        else:
            mu = self.previous_mu + float(np.clip(target - self.previous_mu, -self.rate, self.rate))
        self.previous_mu = float(mu)
        param = torch.tensor([[mu]], dtype=obs.dtype, device=obs.device)
        new_ctx, action = self.controller(obs, param, ctx=ctx)
        return SimpleNamespace(ctx=new_ctx, action=action, param=param)


def cand_name(c) -> str:
    if c[0] == "pos":
        return f"pos_h{c[1]:.3f}_l{c[2]:.3f}_s{c[3]:.1f}-{c[4]:.1f}_r{c[5]:.3f}"
    return f"b{c[0]:.3f}_p{c[1]:.3f}_g{c[2]:.2f}_r{c[3]:.3f}"


def make_policy(controller, c):
    if c[0] == "pos":
        return PositionMuPolicy(controller, *c[1:])
    cfg = ContinuousMuConfig(base_mu=c[0], peak_mu=c[1], entry_gain=c[2], max_delta_mu=c[3])
    return ContinuousCurvatureMuPolicy(controller, cfg)


def collect(output: Path, shard: str, candidates, seeds) -> None:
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
    jobs = [(c, seed) for c in candidates for seed in seeds]
    for j, (c, seed) in enumerate(jobs):
        k = f"{cand_name(c)}_seed{seed}"
        if j % count != index or k in done:
            continue
        env = make_perturbed_env((1.0, 1.0, 1.0), None if seed == 0 else INIT_JITTER, seed=seed)
        if fallback is None:
            fallback = Fallback(kwargs, env.unwrapped.cfg)
        policy = make_policy(controller, c)
        result, _ = rollout(controller, policy=policy, fallback=fallback, env=env, seed=seed,
                            diagnostics=False)
        annotate_acceptance(result)
        rec = {kk: v for kk, v in result.items() if not isinstance(v, (dict, list))}
        rec.update(key=k, candidate=cand_name(c), config=list(c), seed=seed)
        with dest.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{shard}] {k} ok={rec['is_acceptable_hard_max']} lap={rec['lap_time_interp_s']} "
              f"mu_mean={rec['mu']:.4f} maxn={rec['max_abs_n']:.4f}", flush=True)
    save_json(output / f"config_shard{index}.json", dict(switches=switches, controller=kwargs))


def aggregate(output: Path) -> dict:
    rows = {}
    for p in sorted((output / "raw").glob("shard*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    groups = {}
    for r in rows.values():
        groups.setdefault(r["candidate"], []).append(r)
    table = []
    for name, rs in sorted(groups.items()):
        ok = [r for r in rs if r["is_acceptable_hard_max"]]
        laps = [r["lap_time_interp_s"] for r in ok if r["lap_time_interp_s"] is not None]
        table.append(dict(candidate=name, config=rs[0]["config"], n=len(rs), acceptable=len(ok),
                          acceptable_rate=len(ok) / len(rs),
                          acceptable_wilson95=wilson(len(ok), len(rs)),
                          lap_mean_acceptable=float(np.mean(laps)) if laps else None,
                          mu_lap_mean=float(np.mean([r["mu"] for r in rs])),
                          mu_within_lap_std_mean=float(np.mean([r["mu_std"] for r in rs])),
                          off_track=sum(bool(r["violation"]) for r in rs),
                          hard_excess_laps=sum(r["hard_boundary_excess"] > 0 for r in rs),
                          solver_or_fallback_laps=sum((r["solver_failures"] > 0) or (r["fallback_count"] > 0) for r in rs)))
    out = {"schema": "t1r2_oracle_landscape_v1", "laps": len(rows), "table": table}
    save_json(output / "summary.json", out)
    for t in table:
        print(f"{t['candidate']} ok={t['acceptable']}/{t['n']} lap_ok={t['lap_mean_acceptable']} "
              f"mu_mean={t['mu_lap_mean']:.4f} mu_std={t['mu_within_lap_std_mean']:.4f} "
              f"off={t['off_track']} hardx={t['hard_excess_laps']} solv={t['solver_or_fallback_laps']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("collect", "aggregate"), required=True)
    p.add_argument("--output", default="task1_r2/d3_oracle_landscape")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--candidates", default=None,
                   help="semicolon list of base,peak,gain,rate; default = DEFAULT_CANDIDATES")
    p.add_argument("--seed0", type=int, default=3000)
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--no-nominal-start", action="store_true",
                   help="use only jittered seeds (for the fresh confirmation set)")
    a = p.parse_args()
    torch.set_num_threads(1)
    output = OUTPUT / a.output
    output.mkdir(parents=True, exist_ok=True)
    configure_run(log_file=log_file_for(a.output))
    cands = DEFAULT_CANDIDATES + POSITION_CANDIDATES if a.candidates is None else [
        tuple(float(x) for x in item.split(",")) for item in a.candidates.split(";")]
    if a.no_nominal_start:
        seeds = list(range(a.seed0, a.seed0 + a.n_seeds))
    else:
        seeds = [0] + list(range(a.seed0, a.seed0 + a.n_seeds - 1))
    if a.stage == "collect":
        collect(output, a.shard, cands, seeds)
    else:
        aggregate(output)


if __name__ == "__main__":
    main()
