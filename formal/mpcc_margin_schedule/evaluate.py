"""E7: final test evaluation and decision (PROTOCOL.md).

    python -m formal.mpcc_margin_schedule.evaluate --stage plan          # fixes the policy list
    python -m formal.mpcc_margin_schedule.evaluate --stage run --shard 3/16
    python -m formal.mpcc_margin_schedule.evaluate --stage aggregate

``plan`` reads only the training runs' manifests and validation files (never a test lap) and
writes the list of policies: for e5a, e5b and e6, per seed, the checkpoint selected on the
validation starts under pass_012 and the last checkpoint (a selected step 0 is the initial
actor, i.e. the constant 0.125, for which no checkpoint file exists); for every e5 checkpoint also the
residual-off version, the constant equal to the full policy's lap-mean mu on the validation
starts, and the swapped backbone (mu_s and mu_c exchanged, residual off).

References and existing checkpoints are not driven again: their test laps come from E1/E2
(``sweep``) and E3 (``e3test``), which used the same starts, controller settings and rules.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from formal.common import mpcc as P
from formal.common.paths import run_dir

import common as exp12
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.actor import ScheduleResidualActor
from formal.mpcc_margin_schedule.jobs import load_stage, run_shard, write_json

TRAIN_RUNS = tuple(f"{c}_seed{s}" for c in ("e5a", "e5b", "e6") for s in (0, 1))
LAST_STEP = 100_000
INITIAL_MU = 0.125
BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 20261006


def root() -> Path:
    return run_dir(M.EXPERIMENT, "x").parent


def plan_path() -> Path:
    return run_dir(M.EXPERIMENT, "e7_plan") / "plan.json"


# ------------------------------------------------------------------------ plan

def plan(runs: tuple[str, ...]) -> None:
    policies = []
    for run in runs:
        d = root() / run
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") != "finished":
            raise SystemExit(f"{run}: status {m.get('status')}")
        selected = int(m["results"]["selected_step"])
        for role, step in (("selected", selected), ("last", LAST_STEP)):
            base = dict(run=run, step=step, role=role)
            if step == 0:
                # No step-0 checkpoint is saved. The step-0 actor of every run is the constant
                # INITIAL_MU (e5: backbone at the box centre, residual zero; e6: anchored), so
                # its test laps are those of that constant.
                policies.append(dict(base, kind="const", variant="full", mu=INITIAL_MU))
                continue
            if run.startswith("e6"):
                policies.append(dict(base, kind="e6", variant="full"))
                continue
            val = json.loads((d / f"validation_{step}.json").read_text())
            mu_s, mu_c = val["backbone"]
            same_mean = float(np.mean([r["mu_lap_mean"] for r in val["laps"]]))
            policies += [
                dict(base, kind="e5", variant="full"),
                dict(base, kind="e5", variant="residual_off"),
                dict(base, kind="const", variant="same_mean", mu=same_mean),
                dict(base, kind="e5", variant="swapped", backbone=[mu_c, mu_s]),
            ]
    # the same checkpoint can be both selected and last: drive it once
    unique, seen = [], set()
    for p in policies:
        key = json.dumps({k: v for k, v in p.items() if k != "role"}, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    write_json(plan_path(), dict(stage="e7_plan", runs=list(runs), policies=unique,
                                 roles=policies))
    print(f"{len(unique)} policies x {len(M.TEST_STARTS)} test starts")


def jobs() -> list[dict]:
    pol = json.loads(plan_path().read_text())["policies"]
    out = []
    for p in pol:
        spec = {k: v for k, v in p.items() if k != "role"}
        for seed in M.TEST_STARTS:
            out.append(dict(spec, seed=seed))
    return out


# ------------------------------------------------------------------------ run

class Worker:
    def __init__(self) -> None:
        self.controllers = {}
        self.fallbacks = {}
        self.cfgs = {}
        self._loaded = (None, None)

    def _kwargs(self, run: str) -> dict:
        if run not in self.cfgs:
            self.cfgs[run] = json.loads((root() / run / "run_config.json").read_text())
        kw = dict(self.cfgs[run]["controller"], threads=1)
        kw["mu_bounds"] = tuple(kw["mu_bounds"])
        return kw

    def _controller(self, kwargs: dict):
        key = json.dumps(kwargs, sort_keys=True)
        if key not in self.controllers:
            self.controllers[key] = exp12.make_controller(**kwargs)
            self.fallbacks[key] = exp12.Fallback(kwargs, exp12.make_env().unwrapped.cfg)
        return self.controllers[key], self.fallbacks[key]

    def _actor(self, job: dict, controller):
        key = (job["run"], job["step"])
        if self._loaded[0] != key:
            cfg = self.cfgs[job["run"]]
            if job["kind"] == "e5":
                space = M.ScheduleObsWrapper(exp12.make_env(), lambda: (0.125, 0.125)).observation_space
                pi = ScheduleResidualActor(controller, space)
            else:
                a = cfg["trainer"]["actor"]
                mlp = a["mlp"]
                acfg = HierachicalMPCActorConfig(
                    noise=a["noise"], extractor_name=a["extractor_name"],
                    mlp=MlpConfig(hidden_dims=tuple(mlp["hidden_dims"]), activation=mlp["activation"],
                                  weight_init=mlp["weight_init"], batchnorm=mlp["batchnorm"]),
                    distribution_name=a["distribution_name"],
                    distribution_kwargs=a["distribution_kwargs"],
                    residual=a["residual"], entropy_correction=a["entropy_correction"])
                env = exp12.make_env()
                pi = HierachicalMPCActor(acfg, env.observation_space, env.action_space, controller)
            state = torch.load(root() / job["run"] / "ckpts" / f"{job['step']}_pi.ckpt",
                               weights_only=False)
            pi.load_state_dict(state)
            pi.eval()
            self._loaded = (key, pi)
        pi = self._loaded[1]
        pi.controller = controller
        return pi

    def __call__(self, job: dict) -> dict:
        if job["kind"] == "const":
            controller, fallback = self._controller(P.controller_kwargs(threads=1))
            return M.drive(controller, fallback, job["seed"], mu=job["mu"])
        controller, fallback = self._controller(self._kwargs(job["run"]))
        pi = self._actor(job, controller)
        if job["kind"] == "e6":
            return M.drive(controller, fallback, job["seed"], policy=pi)
        pi.residual_off = job["variant"] in ("residual_off", "swapped")
        backbone = tuple(job["backbone"]) if job["variant"] == "swapped" else pi.backbone_mean()
        rec = M.drive(controller, fallback, job["seed"], policy=pi, backbone=backbone)
        pi.residual_off = False
        return dict(rec, backbone_used=list(backbone))


# ------------------------------------------------------------------------ statistics

def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [math.nan, math.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(policy: dict, ref: dict, rule: str) -> dict:
    """``policy`` and ``ref`` map start seed -> lap record."""
    seeds = sorted(set(policy) & set(ref))
    a = [policy[s][rule] for s in seeds]
    b = [ref[s][rule] for s in seeds]
    both = [s for s in seeds if policy[s][rule] and ref[s][rule]]
    diff = np.array([ref[s]["lap_time_interp_s"] - policy[s]["lap_time_interp_s"] for s in both])
    out = dict(n=len(seeds), pass_policy=int(sum(a)), pass_ref=int(sum(b)),
               wilson_policy=wilson(int(sum(a)), len(seeds)),
               wilson_ref=wilson(int(sum(b)), len(seeds)),
               policy_only=int(sum(x and not y for x, y in zip(a, b))),
               ref_only=int(sum(y and not x for x, y in zip(a, b))),
               both=len(both))
    out["mcnemar_p"] = mcnemar_exact(out["policy_only"], out["ref_only"])
    if len(both):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        boots = diff[rng.integers(0, len(diff), size=(BOOTSTRAP, len(diff)))].mean(axis=1)
        out |= dict(lap_diff_ms=1000 * float(diff.mean()),
                    lap_diff_ci_ms=[1000 * float(np.percentile(boots, 2.5)),
                                    1000 * float(np.percentile(boots, 97.5))],
                    faster_fraction=float(np.mean(diff > 0)))
    else:
        out |= dict(lap_diff_ms=math.nan, lap_diff_ci_ms=[math.nan, math.nan],
                    faster_fraction=math.nan)
    out["meets_rule"] = bool(out["pass_policy"] >= out["pass_ref"] - 1
                             and out["both"] > 0 and out["lap_diff_ci_ms"][0] > 0)
    return out


# ------------------------------------------------------------------------ aggregate

def aggregate() -> None:
    plan_ = json.loads(plan_path().read_text())
    recs = load_stage("e7", jobs())
    laps = {}
    for r in recs:
        spec = {k: v for k, v in r["job"].items() if k != "seed"}
        laps.setdefault(json.dumps(spec, sort_keys=True), {})[r["job"]["seed"]] = r
    sweep = json.loads((root() / "sweep_summary" / "summary.json").read_text())
    sweep_laps = {}
    for r in load_stage("sweep"):
        j = r["job"]
        if j["split"] != "test":
            continue
        key = f"const_{j['mu']:.4f}" if j["kind"] == "const" else f"sched_{j['mu_s']:.3f}_{j['mu_c']:.3f}"
        sweep_laps.setdefault(key, {})[j["seed"]] = r
    refs = {
        "const_val_012": sweep_laps[f"const_{sweep['selection']['const_val_012']['mu']:.4f}"],
        "const_val_017": sweep_laps[f"const_{sweep['selection']['const_val_017']['mu']:.4f}"],
        **{f"hand_{s:.3f}_{c:.3f}": sweep_laps[f"sched_{s:.3f}_{c:.3f}"]
           for s, c in M.HAND_SCHEDULES},
    }

    def get(p: dict) -> dict:
        spec = {k: v for k, v in p.items() if k != "role"}
        return laps[json.dumps(spec, sort_keys=True)]

    results = []
    for p in plan_["roles"]:
        if p["variant"] not in ("full",):
            continue
        pol = get(p)
        row = dict(run=p["run"], step=p["step"], role=p["role"], kind=p["kind"],
                   summary={rule: M.summarise(list(pol.values()), rule) for rule in M.RULES},
                   vs={name: {rule: paired(pol, ref, rule) for rule in M.RULES}
                       for name, ref in refs.items()})
        if p["kind"] == "e5":
            for variant in ("residual_off", "same_mean", "swapped"):
                ctrl = next(q for q in plan_["roles"] if q["run"] == p["run"]
                            and q["step"] == p["step"] and q["variant"] == variant)
                c = get(ctrl)
                row[f"control_{variant}"] = dict(
                    summary={rule: M.summarise(list(c.values()), rule) for rule in M.RULES},
                    full_vs_control={rule: paired(pol, c, rule) for rule in M.RULES},
                    control_vs_const_val_012={rule: paired(c, refs["const_val_012"], rule)
                                              for rule in M.RULES})
        results.append(row)
    # E3 checkpoints that beat const_val_012 on validation (their test laps are E3's)
    e3 = json.loads((root() / "e3_selection" / "selection.json").read_text())
    base_val = sweep["selection"]["const_val_012"]["val"]
    e3_rows = []
    e3_laps = {}
    for r in load_stage("e3test"):
        j = r["job"]
        e3_laps.setdefault((j["run"], j["step"]), {})[j["seed"]] = r
    for run, v in e3["runs"].items():
        st = v["selected_012"]
        val = v["val"][str(st)]["pass_012"]
        if M.selection_key(val) < M.selection_key(base_val):
            pol = e3_laps[(run, st)]
            e3_rows.append(dict(run=run, step=st, val=val,
                                vs={rule: paired(pol, refs["const_val_012"], rule)
                                    for rule in M.RULES}))
    ref_summary = {name: {rule: M.summarise(list(ref.values()), rule) for rule in M.RULES}
                   for name, ref in refs.items()}
    out = run_dir(M.EXPERIMENT, "e7_summary")
    write_json(out / "summary.json", dict(stage="e7", references=ref_summary,
                                          selection=sweep["selection"], policies=results,
                                          e3_candidates=e3_rows))
    lines = ["| policy | rule | pass | lap [s] | vs const_val_012: pass | diff [ms] | 95 % CI | meets rule |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in ref_summary.items():
        for rule in M.RULES:
            lines.append(f"| {name} | {rule} | {s[rule]['pass_count']}/60 | "
                         f"{s[rule]['mean_lap_passed']:.3f} | | | | |")
    for row in results:
        for rule in M.RULES:
            v = row["vs"]["const_val_012"][rule]
            lines.append(f"| {row['run']}@{row['step']} ({row['role']}) | {rule} | "
                         f"{row['summary'][rule]['pass_count']}/60 | "
                         f"{row['summary'][rule]['mean_lap_passed']:.3f} | "
                         f"{v['pass_policy']} vs {v['pass_ref']} | {v['lap_diff_ms']:.1f} | "
                         f"[{v['lap_diff_ci_ms'][0]:.1f}, {v['lap_diff_ci_ms'][1]:.1f}] | "
                         f"{v['meets_rule']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("plan", "run", "aggregate"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--runs", default=",".join(TRAIN_RUNS),
                        help="training runs to evaluate (only finished runs are allowed)")
    args = parser.parse_args()
    if args.stage == "plan":
        plan(tuple(r for r in args.runs.split(",") if r))
    elif args.stage == "run":
        switches = M.configure_evaluation()
        run_shard("e7", args.shard, jobs(), Worker(), dict(switches=switches, plan=str(plan_path())))
    else:
        aggregate()


if __name__ == "__main__":
    main()
