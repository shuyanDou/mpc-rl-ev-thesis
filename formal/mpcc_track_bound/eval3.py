"""Phase 3 test evaluation and success check (PROTOCOL.md, phase 3).

    python -m formal.mpcc_track_bound.eval3 --stage plan                  # from validations only
    python -m formal.mpcc_track_bound.eval3 --stage run --shard 3/16      # each policy x 60 test starts
    python -m formal.mpcc_track_bound.eval3 --stage aggregate
    python -m formal.mpcc_track_bound.eval3 --set p3z --stage plan       # phase 3z (SAC-ZOP, entropy in z)

``plan`` reads only the runs' validation files: per run the last checkpoint (50 000) and the
checkpoint selected on validation (``track_012``: more admissible laps, then the faster mean
lap, then the earlier step; a selected step 0 is the initial constant 0.10). The references
(constants 0.10, 0.225, 0.35 and the schedule (0.38, 0.35)) are not driven again: phases 2 and
2b drove them on the same platform and test starts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import run_dir

import common as exp12
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig

from formal.mpcc_margin_schedule.evaluate import paired
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound import prize as Z
from formal.mpcc_track_bound import prize2 as Q
from formal.mpcc_track_bound.jobs import load_stage, run_shard, write_json

SEEDS = (0, 1, 2)
# phase 3: the 12 runs of 2026-10-12; phase 3z (2026-10-13): SAC-ZOP again with the entropy in z
SETS = {
    "p3": dict(prefix="p3", arms=tuple(f"{a}_{b}" for a in ("fop", "zop") for b in ("state", "global")),
               stage="eval3"),
    "p3z": dict(prefix="p3z", arms=("zop_state", "zop_global"), stage="eval3z"),
}
SET = "p3"
ARMS = SETS[SET]["arms"]
RUNS = tuple(f"p3_{arm}_seed{s}" for arm in ARMS for s in SEEDS)


def use_set(name: str) -> None:
    global SET, ARMS, RUNS
    SET, ARMS = name, SETS[name]["arms"]
    RUNS = tuple(f"{SETS[name]['prefix']}_{arm}_seed{s}" for arm in ARMS for s in SEEDS)
LAST = 50_000
STABLE_FROM = 30_000
GAIN_S = 0.6
SMOKE = False


def plan_path() -> Path:
    return run_dir(B.EXPERIMENT, f"{SETS[SET]['stage']}_plan") / "plan.json"


def validations(run: str) -> list[dict]:
    root = run_dir(B.EXPERIMENT, run)
    return sorted((json.loads(p.read_text()) for p in root.glob("validation_*.json")), key=lambda v: v["step"])


def key(v: dict) -> tuple:
    s = v["summary"][B.PRIMARY_RULE]
    lap = s["mean_lap_passed"]
    return (-s["pass_count"], lap if np.isfinite(lap) else float("inf"), v["step"])


def plan() -> None:
    out = {}
    for run in RUNS:
        vals = validations(run)
        steps = [v["step"] for v in vals]
        if LAST not in steps:
            raise SystemExit(f"{run}: no validation at {LAST}")
        sel = min(vals, key=key)
        s0 = next(v for v in vals if v["step"] == 0)["summary"][B.PRIMARY_RULE]
        last = next(v for v in vals if v["step"] == LAST)["summary"][B.PRIMARY_RULE]
        stable = all(v["summary"][B.PRIMARY_RULE]["pass_count"] == v["summary"][B.PRIMARY_RULE]["n_laps"]
                     for v in vals if v["step"] >= STABLE_FROM)
        cond_a = bool(last["pass_count"] == last["n_laps"] and np.isfinite(last["mean_lap_passed"])
                      and last["mean_lap_passed"] <= s0["mean_lap_passed"] - GAIN_S)
        out[run] = dict(selected=sel["step"], last=LAST, step0_lap=s0["mean_lap_passed"],
                        last_pass=last["pass_count"], last_lap=last["mean_lap_passed"],
                        cond_a=cond_a, cond_b=bool(stable), success=bool(cond_a and stable),
                        curve=[dict(step=v["step"], **{k: v["summary"][B.PRIMARY_RULE][k] for k in
                                    ("pass_count", "mean_lap_passed", "mu_lap_mean", "mu_lap_p90_p10",
                                     "exit_laps", "solver_fail_laps")}) for v in vals])
    pre = SETS[SET]["prefix"]
    arms = {arm: dict(seeds_successful=sum(out[f"{pre}_{arm}_seed{s}"]["success"] for s in SEEDS),
                      success=sum(out[f"{pre}_{arm}_seed{s}"]["success"] for s in SEEDS) >= 2) for arm in ARMS}
    write_json(plan_path(), dict(runs=out, arms=arms, rule=dict(
        a=f"last checkpoint 20/20 {B.PRIMARY_RULE} and >= {GAIN_S} s faster than step 0",
        b=f"20/20 at every checkpoint from {STABLE_FROM}", arm="at least 2 of 3 seeds")))
    for run, r in out.items():
        print(f"{run}: selected {r['selected']}, last {r['last_pass']}/20 {r['last_lap']:.3f} "
              f"(step 0 {r['step0_lap']:.3f}) a={r['cond_a']} b={r['cond_b']} success={r['success']}")
    for arm, a in arms.items():
        print(f"{arm}: {a['seeds_successful']}/3 seeds -> {'SUCCESS' if a['success'] else 'no'}")


def jobs() -> list[dict]:
    p = json.loads(plan_path().read_text())
    out = []
    for run, r in p["runs"].items():
        for step in sorted({r["selected"], r["last"]}):
            for seed in (B.TUNE_STARTS[:2] if SMOKE else B.TEST_STARTS):
                out.append(dict(kind="p3", run=run, step=step, split="test", seed=seed))
    return out


class Worker:
    """One controller per run configuration; actors swapped per checkpoint."""

    def __init__(self) -> None:
        self.controllers, self.cfgs, self._loaded = {}, {}, (None, None)

    def _setup(self, run: str):
        if run not in self.cfgs:
            cfg = json.loads((run_dir(B.EXPERIMENT, run) / "run_config.json").read_text())
            kw = dict(cfg["controller"], threads=1)
            kw["mu_bounds"] = tuple(kw["mu_bounds"])
            self.cfgs[run] = (cfg, kw)
        cfg, kw = self.cfgs[run]
        k = json.dumps(kw, sort_keys=True)
        if k not in self.controllers:
            self.controllers[k] = (exp12.make_controller(**kw), exp12.Fallback(kw, exp12.make_env().unwrapped.cfg))
        return cfg, self.controllers[k]

    def __call__(self, job: dict) -> dict:
        cfg, (controller, fallback) = self._setup(job["run"])
        if job["step"] == 0:      # the initial actor is the constant 0.10 (no step-0 file)
            return B.drive(controller, fallback, job["seed"], mu=0.10)
        if self._loaded[0] != (job["run"], job["step"]):
            a = cfg["trainer"]["actor"]
            mlp = a["mlp"]
            acfg = HierachicalMPCActorConfig(
                noise=a["noise"], extractor_name=a["extractor_name"],
                mlp=MlpConfig(hidden_dims=tuple(mlp["hidden_dims"]) if mlp["hidden_dims"] else None,
                              activation=mlp["activation"], weight_init=mlp["weight_init"],
                              batchnorm=mlp["batchnorm"]),
                distribution_name=a["distribution_name"], distribution_kwargs=a["distribution_kwargs"],
                residual=a["residual"], entropy_correction=a["entropy_correction"])
            env = exp12.make_env()
            pi = HierachicalMPCActor(acfg, env.observation_space, env.action_space, controller)
            env.close()
            path = run_dir(B.EXPERIMENT, job["run"]) / "ckpts" / f"{job['step']}_pi.ckpt"
            pi.load_state_dict(torch.load(path, weights_only=False))
            pi.eval()
            self._loaded = ((job["run"], job["step"]), pi)
        pi = self._loaded[1]
        pi.controller = controller
        return B.drive(controller, fallback, job["seed"], policy=pi)


def aggregate() -> None:
    p = json.loads(plan_path().read_text())
    recs = load_stage(SETS[SET]["stage"], jobs())
    refs = load_stage("const", Z.const_jobs()) + load_stage("const_ext", Q.const_ext_jobs())
    refs += load_stage("hand2_test", Q.hand2_test_jobs())
    ref_by = {}
    for r in refs:
        j = r["job"]
        if j["split"] != "test":
            continue
        name = (f"const_{j['mu']:.4f}" if j["kind"] == "const" else f"sched_{j['mu_s']:.2f}_{j['mu_c']:.2f}")
        ref_by.setdefault(name, {})[j["seed"]] = r
    references = {"const 0.10 (initial)": "const_0.1000", "const 0.225": "const_0.2250",
                  "const 0.35 (phase 2)": "const_0.3500", "schedule (0.38, 0.35)": "sched_0.38_0.35"}
    pol = {}
    for r in recs:
        j = r["job"]
        pol.setdefault((j["run"], j["step"]), {})[j["seed"]] = r
    table = {}
    for (run, step), laps in sorted(pol.items()):
        roles = [x for x, s in (("selected", p["runs"][run]["selected"]), ("last", LAST)) if s == step]
        entry = dict(run=run, step=step, roles=roles,
                     **{rule: B.summarise(list(laps.values()), rule) for rule in B.RULES})
        entry["vs"] = {name: paired(laps, ref_by[key_], B.PRIMARY_RULE) for name, key_ in references.items()}
        table[f"{run}@{step}"] = entry
    ref_summary = {name: B.summarise(list(ref_by[k].values()), B.PRIMARY_RULE) for name, k in references.items()}
    out = run_dir(B.EXPERIMENT, f"{SETS[SET]['stage']}_summary")
    write_json(out / "summary.json", dict(plan=p, references=ref_summary, policies=table))
    lines = ["| policy | role | test track | lap [s] | vs const 0.10 [ms] | vs const 0.225 [ms] | vs const 0.35 [ms] | vs schedule [ms] |",
             "|---|---|---|---|---|---|---|---|"]
    for k, e in table.items():
        s = e[B.PRIMARY_RULE]
        cells = []
        for name in references:
            v = e["vs"][name]
            cells.append(f"{v['lap_diff_ms']:+.0f} [{v['lap_diff_ci_ms'][0]:+.0f}, {v['lap_diff_ci_ms'][1]:+.0f}] "
                         f"({v['pass_policy']} vs {v['pass_ref']})")
        lines.append(f"| {k} | {'/'.join(e['roles'])} | {s['pass_count']}/60 | {s['mean_lap_passed']:.3f} | "
                     + " | ".join(cells) + " |")
    lines += ["", "| reference | test track | lap [s] |", "|---|---|---|"]
    lines += [f"| {n} | {s['pass_count']}/60 | {s['mean_lap_passed']:.3f} |" for n, s in ref_summary.items()]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    global SMOKE
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("plan", "run", "aggregate"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--set", choices=tuple(SETS), default="p3")
    args = parser.parse_args()
    SMOKE = args.smoke
    use_set(args.set)
    if args.stage == "plan":
        plan()
    elif args.stage == "aggregate":
        aggregate()
    else:
        switches = B.configure_evaluation()
        run_shard(SETS[SET]["stage"], args.shard, jobs(), Worker(),
                  dict(switches=switches, smoke=SMOKE, phase=3, set=SET))


if __name__ == "__main__":
    main()
