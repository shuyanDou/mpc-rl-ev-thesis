"""E1 fixed-mu sweep and E2 hand schedules (PROTOCOL.md), pure MPCC, no learning.

    python -m formal.mpcc_margin_schedule.sweep --stage reconcile        # laptop, ~2 min
    python -m formal.mpcc_margin_schedule.sweep --stage run --shard 3/16
    python -m formal.mpcc_margin_schedule.sweep --stage aggregate

``reconcile`` drives development laps through this module and requires them to be bitwise
equal: fixed mu 0.10, 0.1169, 0.125 on starts 3000, 3001, 3004 (exp13 task 1's 30-start sweep,
under its own switches, as formal/mpcc_nominal_training/reconcile.py does) and the hand
schedule (0.135, 0.115) on starts 6000, 6001 (exp13 task 1's 60-start confirmation).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from formal.common import mpcc as P
from formal.common.paths import LEAPC_ROOT

import common as exp12

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.jobs import load_stage, run_shard, write_json
from formal.common.paths import run_dir

STAGE = "sweep"
MUS = sorted({round(x, 4) for x in (
    [0.100, 0.1025, 0.105, 0.1075, 0.110, 0.1125]
    + [0.1140 + 0.0005 * i for i in range(33)]
    + [0.1325, 0.135, 0.1169])})
assert len(MUS) == 42, len(MUS)

DEV = LEAPC_ROOT / "output" / "exp12" / "task1_r2"


def jobs() -> list[dict]:
    out = []
    for split, seeds in (("val", M.VALIDATION_STARTS), ("test", M.TEST_STARTS)):
        for seed in seeds:
            for mu in MUS:
                out.append(dict(kind="const", mu=mu, split=split, seed=seed))
            for mu_s, mu_c in M.HAND_SCHEDULES:
                out.append(dict(kind="sched", mu_s=mu_s, mu_c=mu_c, split=split, seed=seed))
    return out


class Worker:
    def __init__(self) -> None:
        self.kwargs = P.controller_kwargs(threads=1)
        self.controller = exp12.make_controller(**self.kwargs)
        self.fallback = exp12.Fallback(self.kwargs, exp12.make_env().unwrapped.cfg)

    def __call__(self, job: dict) -> dict:
        if job["kind"] == "const":
            return M.drive(self.controller, self.fallback, job["seed"], mu=job["mu"])
        policy = M.hand_schedule_policy(self.controller, job["mu_s"], job["mu_c"])
        return M.drive(self.controller, self.fallback, job["seed"], policy=policy)


def reconcile() -> None:
    fields = ("lap_time_interp_s", "is_acceptable_hard_max", "solver_failures",
              "fallback_count", "completion", "max_abs_n")
    worker = None
    same = total = 0
    # fixed mu: the development sweep ran with HARD_SUBSTEP_FAILURE off (module default)
    P.configure()
    ref = {}
    for path in (DEV / "d2_fixed_landscape" / "raw").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            ref[(round(r["mu_fixed"], 5), r["seed"])] = r
    worker = Worker()
    for mu in (0.10, 0.1169, 0.125):
        for seed in (3000, 3001, 3004):
            rec = worker(dict(kind="const", mu=mu, seed=seed))
            old = ref[(round(mu, 5), seed)]
            diff = {k: (rec[k], old[k]) for k in fields if rec[k] != old[k]}
            total += 1
            same += not diff
            print(f"const {mu:.4f} seed {seed}: lap {rec['lap_time_interp_s']} "
                  f"{'IDENTICAL' if not diff else f'DIFFERS {diff}'}", flush=True)
    ref = {}
    for path in (DEV / "d3_confirm3" / "raw").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            ref[(tuple(r["config"][:2]), r["seed"])] = r
    for seed in (6000, 6001):
        rec = worker(dict(kind="sched", mu_s=0.135, mu_c=0.115, seed=seed))
        old = ref[((0.135, 0.115), seed)]
        diff = {k: (rec[k], old[k]) for k in fields if k in old and rec[k] != old[k]}
        total += 1
        same += not diff
        print(f"sched (0.135, 0.115) seed {seed}: lap {rec['lap_time_interp_s']} "
              f"{'IDENTICAL' if not diff else f'DIFFERS {diff}'}", flush=True)
    print(f"{same}/{total} laps bitwise identical to the development laps")
    raise SystemExit(0 if same == total else 1)


def policy_key(job: dict) -> str:
    if job["kind"] == "const":
        return f"const_{job['mu']:.4f}"
    return f"sched_{job['mu_s']:.3f}_{job['mu_c']:.3f}"


def aggregate() -> None:
    recs = load_stage(STAGE, jobs())
    groups: dict[tuple, list] = {}
    for r in recs:
        groups.setdefault((policy_key(r["job"]), r["job"]["split"]), []).append(r)
    table = {}
    for (key, split), laps in sorted(groups.items()):
        laps = sorted(laps, key=lambda r: r["job"]["seed"])
        table.setdefault(key, {})[split] = {
            rule: M.summarise(laps, rule) for rule in M.RULES}
        table[key][split]["max_abs_n_median"] = float(np.median([r["max_abs_n"] for r in laps]))
    selection = {}
    for rule in M.RULES:
        consts = [(M.selection_key(table[f"const_{mu:.4f}"]["val"][rule]), mu) for mu in MUS]
        best_mu = min(consts)[1]                       # ties: the smaller mu (tuple order)
        selection[f"const_val_{rule[-3:]}"] = dict(
            mu=best_mu, val=table[f"const_{best_mu:.4f}"]["val"][rule],
            test=table[f"const_{best_mu:.4f}"]["test"][rule])
    out = run_dir(M.EXPERIMENT, "sweep_summary")
    write_json(out / "summary.json", dict(stage=STAGE, n_laps=len(recs), mus=MUS,
                                          hand_schedules=M.HAND_SCHEDULES, table=table,
                                          selection=selection))
    lines = ["policy,split,rule,pass,n,mean_lap_passed,max_abs_n_median"]
    for key, splits in table.items():
        for split, v in splits.items():
            for rule in M.RULES:
                s = v[rule]
                lines.append(f"{key},{split},{rule},{s['pass_count']},{s['n_laps']},"
                             f"{s['mean_lap_passed']:.4f},{v['max_abs_n_median']:.4f}")
    (out / "table.csv").write_text("\n".join(lines) + "\n")
    for name, sel in selection.items():
        print(f"{name}: mu {sel['mu']:.4f}  val {sel['val']['pass_count']}/20 "
              f"{sel['val']['mean_lap_passed']:.3f}  test {sel['test']['pass_count']}/60 "
              f"{sel['test']['mean_lap_passed']:.3f}")
    for mu_s, mu_c in M.HAND_SCHEDULES:
        v = table[f"sched_{mu_s:.3f}_{mu_c:.3f}"]
        print(f"sched ({mu_s}, {mu_c}): " + "  ".join(
            f"{rule} val {v['val'][rule]['pass_count']}/20 {v['val'][rule]['mean_lap_passed']:.3f} "
            f"test {v['test'][rule]['pass_count']}/60 {v['test'][rule]['mean_lap_passed']:.3f}"
            for rule in M.RULES))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("reconcile", "run", "aggregate"))
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.stage == "reconcile":
        reconcile()
    elif args.stage == "run":
        switches = M.configure_evaluation()
        run_shard(STAGE, args.shard, jobs(), Worker(), dict(
            switches=switches, controller=P.controller_kwargs(threads=1), mus=MUS,
            hand_schedules=M.HAND_SCHEDULES, hard_substep_failure=True))
    else:
        aggregate()


if __name__ == "__main__":
    main()
