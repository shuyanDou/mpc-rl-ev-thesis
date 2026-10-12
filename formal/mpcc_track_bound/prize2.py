"""Phase 2b of PROTOCOL.md (Shuyan 2026-10-12, added after the phase-2 results): a schedule grid
around the validation-selected constant 0.35, and constants above 0.35.

    python -m formal.mpcc_track_bound.prize2 --stage const_ext --shard 3/10   # 0.355-0.450, val + test
    python -m formal.mpcc_track_bound.prize2 --stage hand2_val --shard 1/6    # 32 schedules, val
    python -m formal.mpcc_track_bound.prize2 --stage select2                  # over every candidate
    python -m formal.mpcc_track_bound.prize2 --stage hand2_test --shard 0/2   # only if a new schedule is selected
    python -m formal.mpcc_track_bound.prize2 --stage aggregate2

Phase 2's grid (centred on the tune-start optimum 0.25) never reached the region of the
validation-selected constant 0.35, which sits at the top of phase 2's constant grid. This phase
adds both families there and repeats phase 2's selection and decision over all candidates
(phase 2's laps are reused unchanged). Same platform, starts, rule and statistics as phase 2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import OUTPUT_ROOT, run_dir

from formal.mpcc_margin_schedule.evaluate import paired
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound import prize as Z
from formal.mpcc_track_bound.jobs import load_stage, run_shard, write_json

CONST_EXT = tuple(round(0.355 + 0.005 * i, 4) for i in range(20))          # 0.355 ... 0.450
assert CONST_EXT[-1] == 0.45
G2_STRAIGHT = (0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.42, 0.45)
G2_CORNER = (0.31, 0.33, 0.35, 0.37)
G2 = tuple((s, c) for s in G2_STRAIGHT for c in G2_CORNER)                  # 32 pairs


def const_ext_jobs() -> list[dict]:
    return [dict(kind="const", mu=mu, split=split, seed=seed)
            for split in ("val", "test") for seed in Z.starts(split) for mu in CONST_EXT]


def hand2_val_jobs() -> list[dict]:
    return Z.hand_jobs(list(G2), "val")


def selection_path() -> Path:
    return run_dir(B.EXPERIMENT, "prize2_selection") / "selection.json"


def phase2_hand_recs() -> list[dict]:
    recs = load_stage("hand_val", Z.hand_val_jobs())
    if list((OUTPUT_ROOT / B.EXPERIMENT).glob("hand_ext_shard*of*")):
        recs += load_stage("hand_ext", Z.hand_ext_jobs())
    return recs


def select2() -> None:
    p = Z.load_plan()
    const_recs = load_stage("const", Z.const_jobs()) + load_stage("const_ext", const_ext_jobs())
    hand_recs = phase2_hand_recs() + load_stage("hand2_val", hand2_val_jobs())
    g = Z.group(const_recs + hand_recs)
    mus = sorted(set(p["const_mus"]) | set(CONST_EXT))
    pairs = sorted({(r["job"]["mu_s"], r["job"]["mu_c"]) for r in hand_recs})
    rule = B.PRIMARY_RULE
    cval = {mu: B.summarise(g[(f"const_{mu:.4f}", "val")], rule) for mu in mus}
    hval = {pr: B.summarise(g[(f"sched_{pr[0]:.4f}_{pr[1]:.4f}", "val")], rule) for pr in pairs}
    best_c = min(mus, key=lambda mu: (B.selection_key(cval[mu]), mu))
    best_h = min(pairs, key=lambda pr: (B.selection_key(hval[pr]), pr))
    tested = json.loads(Z.hand_selection_path().read_text())["selected"]
    # check: the schedule (0.35, 0.35) and the constant 0.35 must drive identical laps
    a = {r["job"]["seed"]: r["lap_time_interp_s"] for r in g[("sched_0.3500_0.3500", "val")]}
    b = {r["job"]["seed"]: r["lap_time_interp_s"] for r in g[("const_0.3500", "val")]}
    same = sum(a[s] == b[s] for s in a)
    write_json(selection_path(), dict(
        rule=rule, best_constant=best_c, best_constant_val=cval[best_c],
        best_schedule=list(best_h), best_schedule_val=hval[best_h],
        schedule_needs_test=bool(list(best_h) != list(tested)),
        check_sched_0p35_equals_const_0p35=f"{same}/{len(a)} laps identical",
        constants={f"{mu:.4f}": cval[mu] for mu in mus},
        schedules={f"{s:.4f},{c:.4f}": hval[(s, c)] for s, c in pairs}))
    print(f"best constant {best_c}: val {cval[best_c]['pass_count']}/20 {cval[best_c]['mean_lap_passed']:.4f}")
    print(f"best schedule {best_h}: val {hval[best_h]['pass_count']}/20 {hval[best_h]['mean_lap_passed']:.4f}"
          f"  (needs test laps: {list(best_h) != list(tested)})")
    print(f"check schedule (0.35, 0.35) = constant 0.35: {same}/{len(a)} laps identical")
    top = sorted(pairs, key=lambda pr: (B.selection_key(hval[pr]), pr))[:10]
    for pr in top:
        print(f"  schedule {pr}: {hval[pr]['pass_count']}/20 {hval[pr]['mean_lap_passed']:.4f}")
    topc = sorted(mus, key=lambda mu: (B.selection_key(cval[mu]), mu))[:8]
    for mu in topc:
        print(f"  constant {mu}: {cval[mu]['pass_count']}/20 {cval[mu]['mean_lap_passed']:.4f}")


def hand2_test_jobs() -> list[dict]:
    sel = json.loads(selection_path().read_text())
    if not sel["schedule_needs_test"]:
        return []
    return Z.hand_jobs([tuple(sel["best_schedule"])], "test")


def aggregate2() -> None:
    sel = json.loads(selection_path().read_text())
    p = Z.load_plan()
    recs = load_stage("const", Z.const_jobs()) + load_stage("const_ext", const_ext_jobs())
    recs += load_stage("hand_test", Z.hand_test_jobs())
    if sel["schedule_needs_test"]:
        recs += load_stage("hand2_test", hand2_test_jobs())
    g = Z.group(recs)
    mus = sorted(set(p["const_mus"]) | set(CONST_EXT))
    by_seed = lambda key: {r["job"]["seed"]: r for r in g[(key, "test")]}  # noqa: E731
    hs, hc = sel["best_schedule"]
    names = {"schedule": f"sched_{hs:.4f}_{hc:.4f}", "constant": f"const_{sel['best_constant']:.4f}",
             "phase2_constant": "const_0.3500"}
    hind = min(mus, key=lambda mu: (B.selection_key(B.summarise(g[(f"const_{mu:.4f}", "test")], B.PRIMARY_RULE)), mu))
    names["hindsight_constant"] = f"const_{hind:.4f}"
    comps = {}
    for a, b in (("schedule", "constant"), ("schedule", "phase2_constant"), ("schedule", "hindsight_constant"),
                 ("constant", "phase2_constant")):
        if names[a] == names[b]:
            continue
        for rule in B.RULES:
            comps[f"{a} vs {b} [{rule}]"] = paired(by_seed(names[a]), by_seed(names[b]), rule)
    d = comps[f"schedule vs constant [{B.PRIMARY_RULE}]"]
    prize = bool(d["pass_policy"] >= d["pass_ref"] - 1 and d["both"] > 0
                 and d["lap_diff_ci_ms"][0] > 0 and d["lap_diff_ms"] >= Z.PRIZE_MIN_MS)
    test = {k: {rule: B.summarise(g[(v, "test")], rule) for rule in B.RULES} for k, v in names.items()}
    ext = {f"{mu:.4f}": B.summarise(g[(f"const_{mu:.4f}", "test")], B.PRIMARY_RULE) for mu in CONST_EXT}
    out = run_dir(B.EXPERIMENT, "prize2_summary")
    write_json(out / "summary.json", dict(selection=sel, names=names, test=test, comparisons=comps,
                                          constants_ext_test=ext,
                                          decision=dict(prize=prize, rule="as phase 2", comparison=d)))
    for k, v in test.items():
        s = v[B.PRIMARY_RULE]
        print(f"{k:20s} {names[k]:24s} test {s['pass_count']}/60 {s['mean_lap_passed']:.4f}")
    for k, v in comps.items():
        print(f"{k}: pass {v['pass_policy']} vs {v['pass_ref']}, diff {v['lap_diff_ms']:.1f} ms "
              f"[{v['lap_diff_ci_ms'][0]:.1f}, {v['lap_diff_ci_ms'][1]:.1f}], faster {v['faster_fraction']:.2f}")
    print("DECISION: prize", prize)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("const_ext", "hand2_val", "select2",
                                                            "hand2_test", "aggregate2"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    Z.SMOKE = args.smoke
    if args.stage == "select2":
        select2()
    elif args.stage == "aggregate2":
        aggregate2()
    else:
        switches = B.configure_evaluation()
        jobs = dict(const_ext=const_ext_jobs, hand2_val=hand2_val_jobs, hand2_test=hand2_test_jobs)[args.stage]()
        if not jobs:
            raise SystemExit(f"{args.stage}: no jobs (nothing to drive)")
        worker = Z.PlatformWorker()
        run_shard(args.stage, args.shard, jobs, worker, dict(switches=switches, smoke=Z.SMOKE,
                                                              hard_substep_failure=True,
                                                              controller=worker.kwargs, plan=Z.load_plan(),
                                                              phase="2b"))


if __name__ == "__main__":
    main()
