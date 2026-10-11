"""Phase 1, second round, of PROTOCOL.md (Shuyan 2026-10-12): the MPC-side |n| bound.

    python -m formal.mpcc_track_bound.tune2 --stage reconcile                        # ~2 min
    python -m formal.mpcc_track_bound.tune2 --stage run --config z100_smooth_b0p10 --shard 0/4
    python -m formal.mpcc_track_bound.tune2 --stage select
    python -m formal.mpcc_track_bound.tune2 --stage select_clean     # revised rule, 2026-10-12

Slack weight 100 and tau_min 1e-3 (the best of the first round) with the MPC's own |n| bound at
0.12 (control, identical to the first round's z100_smooth), 0.11, 0.10 and 0.09; constants
0.100-0.350; tune starts 5000-5019 only. Primary rule ``track_012`` (the car's path). ``select``
writes ``tune2_summary/selection.json``, which phase 2 reads.

``reconcile``: (1) the control reproduces a first-round lap bitwise; (2) with the build-time
bound 0.10 no control step ends beyond 0.10 m (+1 mm for the plant's finer integration). The same
lap with the bound set at run time on the control's solver is printed for information only: it
is not bitwise equal because the feasible initializer (``mpcc_initializer_v2.py``) fills the
initial slacks from the bound the OCP was built with (0.12 there), found 2026-10-12.
"""

from __future__ import annotations

import argparse
import glob
import json

import numpy as np

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import OUTPUT_ROOT, REPO_ROOT, run_dir

import common as exp12

from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound.jobs import load_stage, run_shard, write_json

MUS = tuple(round(0.100 + 0.005 * i, 4) for i in range(51))        # 0.100 ... 0.350
assert MUS[-1] == 0.35 and len(MUS) == 51
BOUNDS = (None, 0.11, 0.10, 0.09)                                   # None = 0.12 (control)
CONFIGS = tuple(B.config_name(100.0, "smooth", bound=b) for b in BOUNDS)
CRITERION_RANGE = (0.12, 0.30)        # mu range in which no lap may fail the track rule
LAP_TIE_S = 0.010
RULE = "track_012"


def stage_name(config: str) -> str:
    return f"tune2_{config}"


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


def round1_laps(config: str = "z100_smooth") -> dict:
    """First-round laps of ``config`` keyed by (mu, seed), from the VM output or the pulled copy."""
    out = {}
    for root in (OUTPUT_ROOT / B.EXPERIMENT,
                 REPO_ROOT / "gce_results" / "thesis-vm" / "formal" / B.EXPERIMENT):
        for f in glob.glob(str(root / f"tune_{config}_shard*of*" / "laps.jsonl")):
            for line in open(f):
                r = json.loads(line)
                out[(r["job"]["mu"], r["job"]["seed"])] = r
        if out:
            return out
    return out


# ------------------------------------------------------------------------- reconcile

def reconcile() -> None:
    B.configure_evaluation()
    ref = round1_laps()
    mu, seed = 0.15, 5000
    ok = 0
    control = Worker(CONFIGS[0])
    rec = B.drive(control.controller, control.fallback, seed, mu=mu)
    old = ref[(mu, seed)]["lap_time_interp_s"]
    same = rec["lap_time_interp_s"] == old
    ok += same
    print(f"control (z100_smooth) mu {mu} start {seed}: lap {rec['lap_time_interp_s']!r} first round {old!r} "
          f"{'IDENTICAL' if same else 'DIFFERS'}", flush=True)
    # bound 0.10 set at run time on the control's solver (stages 1..N-1 carry the soft constraints)
    solver = control.controller.planner.diff_mpc.diff_mpc_fun.forward_batch_solver.ocp_solvers[0]
    for k in range(1, 20):
        solver.constraints_set(k, "lh", np.array([-4.0, -4.0, -0.10, -1.0, -0.40]))
        solver.constraints_set(k, "uh", np.array([4.0, 4.0, 0.10, 1.0, 0.40]))
    runtime = B.drive(control.controller, control.fallback, seed, mu=mu)
    built = Worker(B.config_name(100.0, "smooth", bound=0.10))
    buildtime = B.drive(built.controller, built.fallback, seed, mu=mu)
    held = buildtime["completion"] and buildtime["max_abs_n_step_end"] <= 0.10 + 1e-3
    ok += held
    print(f"build-time bound 0.10, mu {mu} start {seed}: lap {buildtime['lap_time_interp_s']!r}, step-end "
          f"max|n| {buildtime['max_abs_n_step_end']:.4f}, substep max|n| {buildtime['max_abs_n']:.4f} "
          f"{'HOLDS' if held else 'VIOLATED'}", flush=True)
    print(f"  (info) run-time bound 0.10 on the control's solver: lap {runtime['lap_time_interp_s']!r}, "
          f"difference {1000 * (runtime['lap_time_interp_s'] - buildtime['lap_time_interp_s']):+.3f} ms "
          f"(initializer slacks from the build-time bound)", flush=True)
    print(f"{ok}/2 checks passed")
    raise SystemExit(0 if ok == 2 else 1)


# --------------------------------------------------------------------------- select

def config_summary(config: str, recs: list[dict]) -> dict:
    by_mu = {}
    for r in recs:
        by_mu.setdefault(r["job"]["mu"], []).append(r)
    table = {f"{mu:.4f}": {rule: B.summarise(sorted(by_mu[mu], key=lambda r: r["job"]["seed"]), rule)
                           for rule in B.RULES} for mu in MUS}
    lo, hi = CRITERION_RANGE
    inside = [r for r in recs if lo - 1e-9 <= r["job"]["mu"] <= hi + 1e-9]
    track_fail = [r for r in inside if not r[RULE]]
    best_mu = min(MUS, key=lambda mu: (B.selection_key(table[f"{mu:.4f}"][RULE]), mu))
    best = table[f"{best_mu:.4f}"][RULE]
    c = B.parse_config(config)
    levels = {}
    for r in recs:
        for lv in r.get("fallback_levels", []):
            levels[lv] = levels.get(lv, 0) + 1
    return dict(
        config=config, n_bound=c["n_bound"] if c["n_bound"] is not None else 0.12,
        laps=len(recs), range_laps=len(inside), range_track_failures=len(track_fail),
        range_exits=int(sum(r["exit_012"] for r in inside)),
        range_incomplete=int(sum(not r["completion"] for r in inside)),
        range_solver_fail_laps=int(sum(r["solver_fail"] for r in inside)),
        range_failed_solves=int(sum(r["solver_failures"] for r in inside)),
        range_solves=int(sum(r["steps"] for r in inside)),
        range_wall_s_mean=float(np.mean([r["wall_s"] for r in inside])),
        all_track_failures=int(sum(not r[RULE] for r in recs)),
        fallback_levels=levels, feasible=bool(len(track_fail) == 0),
        best_mu=best_mu, best_pass=best["pass_count"], best_lap=best["mean_lap_passed"],
        table=table)


def select() -> None:
    summaries = {c: config_summary(c, load_stage(stage_name(c), jobs(c))) for c in CONFIGS}
    # consistency: the control repeats the first round's z100_smooth wherever both drove a lap
    ref = round1_laps()
    ctrl = load_stage(stage_name(CONFIGS[0]), jobs(CONFIGS[0]))
    pairs = [(r, ref[(r["job"]["mu"], r["job"]["seed"])]) for r in ctrl
             if (r["job"]["mu"], r["job"]["seed"]) in ref]
    identical = sum(a["lap_time_interp_s"] == b["lap_time_interp_s"] and a["max_abs_n"] == b["max_abs_n"]
                    for a, b in pairs)
    feasible = [s for s in summaries.values() if s["feasible"]]
    chosen = None
    if feasible:
        top = min(feasible, key=lambda s: (-s["best_pass"], s["best_lap"]))
        near = [s for s in feasible if s["best_pass"] == top["best_pass"]
                and s["best_lap"] <= top["best_lap"] + LAP_TIE_S]
        chosen = min(near, key=lambda s: (s["range_wall_s_mean"], -s["n_bound"]))
        reason = (f"{len(feasible)} feasible; fastest best constant {top['best_lap']:.4f} s ({top['config']}); "
                  f"{len(near)} within {LAP_TIE_S * 1000:.0f} ms; lowest wall time, then the larger bound")
    else:
        reason = "no configuration without track failures in the criterion range: stop, Shuyan decides"
    out = run_dir(B.EXPERIMENT, "tune2_summary")
    write_json(out / "summary.json", dict(
        mus=MUS, criterion_range=CRITERION_RANGE, rule=RULE,
        control_vs_round1=dict(laps_compared=len(pairs), identical=int(identical)),
        configs=summaries))
    selection = dict(chosen=None if chosen is None else chosen["config"], reason=reason, rule=RULE)
    if chosen is not None:
        selection.update(controller_kwargs=B.controller_kwargs(chosen["config"]),
                         mu_star_tune=chosen["best_mu"], best_pass=chosen["best_pass"],
                         best_lap=chosen["best_lap"])
    write_json(out / "selection.json", selection)
    lines = ["config,mu,rule,pass,n,mean_lap_passed,exit_laps,solver_fail_laps,wall_s_mean,max_abs_n_median"]
    for c in CONFIGS:
        for mu, v in summaries[c]["table"].items():
            for rule in B.RULES:
                s = v[rule]
                lines.append(f"{c},{mu},{rule},{s['pass_count']},{s['n_laps']},{s['mean_lap_passed']:.4f},"
                             f"{s['exit_laps']},{s['solver_fail_laps']},{s['wall_s_mean']:.2f},"
                             f"{s['max_abs_n_median']:.4f}")
    (out / "table.csv").write_text("\n".join(lines) + "\n")
    print(f"control vs first round: {identical}/{len(pairs)} laps identical")
    print(f"{'config':20s} {'trackfail':>9s} {'exits':>5s} {'incompl':>7s} {'failsolves':>10s} {'wall':>5s} "
          f"feasible  best mu  pass  lap")
    for c in CONFIGS:
        s = summaries[c]
        print(f"{c:20s} {s['range_track_failures']:9d} {s['range_exits']:5d} {s['range_incomplete']:7d} "
              f"{s['range_failed_solves']:5d}/{s['range_solves']:<6d} {s['range_wall_s_mean']:5.2f} "
              f"{str(s['feasible']):8s} {s['best_mu']:.4f}  {s['best_pass']:2d}/20 {s['best_lap']:.4f}  "
              f"fallback levels {s['fallback_levels']}")
    print("selection:", json.dumps(selection, default=str))


def select_clean() -> None:
    """Revised platform rule (Shuyan 2026-10-12, after the second round failed the gate).

    Per configuration: the clean ceiling = the largest mu such that every mu from 0.100 up to it
    has 20/20 ``track_012`` laps; the best constant inside [0.100, ceiling]. Chosen: the fastest
    such best constant; within 10 ms the lower mean wall time per lap, then the larger bound.
    Writes ``tune2_revised/selection.json`` (the gate's ``tune2_summary`` is left as it was).
    """
    per = {}
    for c in CONFIGS:
        recs = load_stage(stage_name(c), jobs(c))
        by_mu = {}
        for r in recs:
            by_mu.setdefault(r["job"]["mu"], []).append(r)
        ceiling = None
        for mu in MUS:
            if all(r[RULE] for r in by_mu[mu]) and len(by_mu[mu]) == len(B.TUNE_STARTS):
                ceiling = mu
            else:
                break
        clean = [mu for mu in MUS if ceiling is not None and mu <= ceiling + 1e-9]
        summ = {mu: B.summarise(by_mu[mu], RULE) for mu in clean}
        best = min(clean, key=lambda mu: (B.selection_key(summ[mu]), mu)) if clean else None
        cfg = B.parse_config(c)
        per[c] = dict(config=c, n_bound=cfg["n_bound"] if cfg["n_bound"] is not None else 0.12,
                      clean_ceiling=ceiling, best_mu=best,
                      best_pass=summ[best]["pass_count"] if best else 0,
                      best_lap=summ[best]["mean_lap_passed"] if best else float("inf"),
                      wall_s_mean=float(np.mean([r["wall_s"] for mu in clean for r in by_mu[mu]])) if clean else float("inf"),
                      first_failing_mu=next((mu for mu in MUS if ceiling is None or mu > ceiling), None))
    top = min(per.values(), key=lambda s: s["best_lap"])
    near = [s for s in per.values() if s["best_lap"] <= top["best_lap"] + LAP_TIE_S]
    chosen = min(near, key=lambda s: (s["wall_s_mean"], -s["n_bound"]))
    out = run_dir(B.EXPERIMENT, "tune2_revised")
    selection = dict(chosen=chosen["config"], rule=RULE,
                     reason=(f"revised rule: fastest best constant inside each configuration's contiguous "
                             f"clean range from mu 0.100; {chosen['config']} ceiling {chosen['clean_ceiling']}, "
                             f"best mu {chosen['best_mu']} {chosen['best_lap']:.4f} s"),
                     controller_kwargs=B.controller_kwargs(chosen["config"]),
                     mu_star_tune=chosen["best_mu"], best_pass=chosen["best_pass"],
                     best_lap=chosen["best_lap"], clean_ceiling=chosen["clean_ceiling"], configs=per)
    write_json(out / "selection.json", selection)
    for c in CONFIGS:
        s = per[c]
        print(f"{c:20s} clean up to {s['clean_ceiling']}  best {s['best_mu']}  {s['best_lap']:.4f} s  "
              f"wall {s['wall_s_mean']:.2f}")
    print("chosen:", chosen["config"], "mu*", chosen["best_mu"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("reconcile", "run", "select", "select_clean"))
    parser.add_argument("--config", choices=CONFIGS)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.stage == "reconcile":
        reconcile()
    elif args.stage == "run":
        switches = B.configure_evaluation()
        run_shard(stage_name(args.config), args.shard, jobs(args.config), Worker(args.config),
                  dict(switches=switches, config=B.parse_config(args.config),
                       controller=B.controller_kwargs(args.config), mus=MUS, rule=RULE,
                       starts=B.TUNE_STARTS, hard_substep_failure=True))
    elif args.stage == "select_clean":
        select_clean()
    else:
        select()


if __name__ == "__main__":
    main()
