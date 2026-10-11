"""Phase 1, first round, of PROTOCOL.md: choose the MPCC platform (|n| slack weight, tau_min).

The second round (MPC-side bound tightening, track rule) is ``tune2.py``.

    python -m formal.mpcc_track_bound.tune --stage reconcile                       # ~1 min
    python -m formal.mpcc_track_bound.tune --stage run --config z100_smooth --shard 0/2
    python -m formal.mpcc_track_bound.tune --stage select

Every configuration drives the constants MUS from the 20 tune starts (5000-5019) only; the
validation and test starts are not touched in this phase. ``select`` applies the rule of
PROTOCOL.md and writes ``tune_summary/selection.json``, which phase 2 reads.

``reconcile`` checks the code path before any formal lap: the current platform reproduces two
laps of the earlier sweep bitwise, and the build-time weight z = 100 reproduces the laptop
diagnostic of 2026-10-11 (same weight set at run time with ``cost_set``).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import OUTPUT_ROOT, REPO_ROOT, run_dir

import common as exp12

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound.jobs import load_stage, run_shard, write_json

MUS = tuple(round(0.100 + 0.005 * i, 4) for i in range(41))        # 0.100 ... 0.300
assert MUS[-1] == 0.3 and len(MUS) == 41
CRITERION_RANGE = (0.12, 0.20)        # mu range of the exit and solver-failure criteria
MAX_FAIL_FRACTION = 0.05
LAP_TIE_S = 0.010
ROUND1_RULE = "pass_012"              # the rule this round was registered and selected under


def stage_name(config: str) -> str:
    return f"tune_{config}"


def jobs(config: str) -> list[dict]:
    return [dict(config=config, mu=mu, split="tune", seed=seed)
            for seed in B.TUNE_STARTS for mu in MUS]


class Worker:
    def __init__(self, config: str) -> None:
        self.config = config
        self.kwargs = B.controller_kwargs(config)
        self.controller = exp12.make_controller(**self.kwargs)
        self.fallback = exp12.Fallback(self.kwargs, exp12.make_env().unwrapped.cfg)

    def __call__(self, job: dict) -> dict:
        assert job["config"] == self.config
        return B.drive(self.controller, self.fallback, job["seed"], mu=job["mu"])


# ------------------------------------------------------------------------- reconcile

# Earlier formal laps (mpcc_margin_schedule sweep, thesis-vm) and the 2026-10-11 laptop
# diagnostic (z = 100 set with cost_set at run time on the current platform's solver).
RECONCILE = (
    ("current, const 0.1265, start 8000", B.CURRENT, dict(mu=0.1265), 8000, 7.0471427927403525),
    ("current, hand (0.135, 0.115), start 8000", B.CURRENT, dict(hand=(0.135, 0.115)), 8000,
     6.986400860286757),
    ("z100_smooth, const 0.15, start 8000", "z100_smooth", dict(mu=0.15), 8000, 6.841784051500582),
)


def reconcile() -> None:
    B.configure_evaluation()
    same = 0
    workers = {}
    for label, config, what, seed, expected in RECONCILE:
        if config not in workers:
            workers[config] = Worker(config)
        w = workers[config]
        if "mu" in what:
            rec = B.drive(w.controller, w.fallback, seed, mu=what["mu"])
        else:
            pol = M.hand_schedule_policy(w.controller, *what["hand"])
            rec = B.drive(w.controller, w.fallback, seed, policy=pol)
        ok = rec["lap_time_interp_s"] == expected
        same += ok
        print(f"{label}: lap {rec['lap_time_interp_s']!r} expected {expected!r} "
              f"{'IDENTICAL' if ok else 'DIFFERS'}", flush=True)
    print(f"{same}/{len(RECONCILE)} laps bitwise identical")
    raise SystemExit(0 if same == len(RECONCILE) else 1)


# --------------------------------------------------------------------------- select

def config_summary(config: str, recs: list[dict]) -> dict:
    by_mu = {}
    for r in recs:
        by_mu.setdefault(r["job"]["mu"], []).append(r)
    table = {f"{mu:.4f}": {rule: B.summarise(sorted(by_mu[mu], key=lambda r: r["job"]["seed"]),
                                             rule) for rule in B.RULES}
             for mu in MUS}
    lo, hi = CRITERION_RANGE
    inside = [r for r in recs if lo - 1e-9 <= r["job"]["mu"] <= hi + 1e-9]
    exits = int(sum(r["exit_012"] for r in inside))
    fails = int(sum(r["solver_fail"] for r in inside))
    best_mu = min(MUS, key=lambda mu: (B.selection_key(table[f"{mu:.4f}"][ROUND1_RULE]), mu))
    best = table[f"{best_mu:.4f}"][ROUND1_RULE]
    c = B.parse_config(config)
    return dict(
        config=config, n_slack_l1=c["n_slack_l1"], solver_profile=c["solver_profile"],
        max_iter=c["max_iter"], laps=len(recs), range_laps=len(inside), range_exits=exits,
        range_solver_fail_laps=fails, range_fail_fraction=fails / len(inside),
        range_wall_s_mean=float(np.mean([r["wall_s"] for r in inside])),
        all_exits=int(sum(r["exit_012"] for r in recs)),
        all_solver_fail_laps=int(sum(r["solver_fail"] for r in recs)),
        feasible=bool(exits == 0 and fails / len(inside) <= MAX_FAIL_FRACTION),
        best_mu=best_mu, best_pass=best["pass_count"], best_lap=best["mean_lap_passed"],
        table=table)


def select() -> None:
    root = OUTPUT_ROOT / B.EXPERIMENT
    configs = sorted({p.name.split("_shard")[0][len("tune_"):]
                      for p in root.glob("tune_*_shard*of*") if p.is_dir()})
    missing = [c for c in B.PHASE1_CONFIGS if c not in configs]
    if missing:
        raise SystemExit(f"phase-1 configurations without results: {missing}")
    summaries = {c: config_summary(c, load_stage(stage_name(c), jobs(c))) for c in configs}
    feasible = [s for s in summaries.values() if s["feasible"]]
    chosen, reason = None, None
    if feasible:
        top = min(feasible, key=lambda s: (-s["best_pass"], s["best_lap"]))
        near = [s for s in feasible if s["best_pass"] == top["best_pass"]
                and s["best_lap"] <= top["best_lap"] + LAP_TIE_S]
        chosen = min(near, key=lambda s: (s["range_wall_s_mean"],
                                          s["n_slack_l1"] if s["n_slack_l1"] else 0.1,
                                          B.PROFILES.index(s["solver_profile"]), s["max_iter"]))
        reason = (f"{len(feasible)} feasible; best constant {top['best_lap']:.4f} s "
                  f"({top['config']}); {len(near)} within {LAP_TIE_S * 1000:.0f} ms, "
                  f"lowest wall time per lap among them")
    else:
        clean = sorted((s for s in summaries.values() if s["range_exits"] == 0),
                       key=lambda s: (s["range_solver_fail_laps"], s["config"]))
        reason = ("no feasible configuration at the current iteration limits; "
                  + (f"step 1b: rerun {[s['config'] for s in clean[:2]]} with max_iter 400"
                     if clean else "no configuration without exits: stop, Shuyan decides"))
    out = run_dir(B.EXPERIMENT, "tune_summary")
    write_json(out / "summary.json", dict(mus=MUS, criterion_range=CRITERION_RANGE,
                                          max_fail_fraction=MAX_FAIL_FRACTION,
                                          configs={c: summaries[c] for c in configs}))
    selection = dict(chosen=None if chosen is None else chosen["config"], reason=reason)
    if chosen is not None:
        selection.update(controller_kwargs=B.controller_kwargs(chosen["config"]),
                         mu_star_tune=chosen["best_mu"], best_pass=chosen["best_pass"],
                         best_lap=chosen["best_lap"])
    write_json(out / "selection.json", selection)
    lines = ["config,mu,rule,pass,n,mean_lap_passed,exit_laps,solver_fail_laps,wall_s_mean,max_abs_n_median"]
    for c in configs:
        for mu, v in summaries[c]["table"].items():
            for rule in B.RULES:
                s = v[rule]
                lines.append(f"{c},{mu},{rule},{s['pass_count']},{s['n_laps']},"
                             f"{s['mean_lap_passed']:.4f},{s['exit_laps']},{s['solver_fail_laps']},"
                             f"{s['wall_s_mean']:.2f},{s['max_abs_n_median']:.4f}")
    (out / "table.csv").write_text("\n".join(lines) + "\n")
    print(f"{'config':18s} {'exits':>5s} {'fails':>5s} {'frac':>5s} {'wall':>5s} feasible  best mu  pass  lap")
    for c in configs:
        s = summaries[c]
        print(f"{c:18s} {s['range_exits']:5d} {s['range_solver_fail_laps']:5d} "
              f"{s['range_fail_fraction']:5.3f} {s['range_wall_s_mean']:5.2f} {str(s['feasible']):8s} "
              f"{s['best_mu']:.4f}  {s['best_pass']:2d}/20 {s['best_lap']:.4f}")
    print("selection:", json.dumps(selection, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("reconcile", "run", "select"))
    parser.add_argument("--config")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.stage == "reconcile":
        reconcile()
    elif args.stage == "run":
        B.parse_config(args.config)
        switches = B.configure_evaluation()
        run_shard(stage_name(args.config), args.shard, jobs(args.config), Worker(args.config),
                  dict(switches=switches, config=B.parse_config(args.config),
                       controller=B.controller_kwargs(args.config), mus=MUS,
                       starts=B.TUNE_STARTS, hard_substep_failure=True))
    else:
        select()


if __name__ == "__main__":
    main()
