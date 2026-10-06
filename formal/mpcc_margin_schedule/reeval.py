"""E3: the 10 runs of formal/mpcc_nominal_training under both pass rules (PROTOCOL.md).

    python -m formal.mpcc_margin_schedule.reeval --stage val --shard 3/16      # 200 ckpts x 20
    python -m formal.mpcc_margin_schedule.reeval --stage select                 # writes e3_selection
    python -m formal.mpcc_margin_schedule.reeval --stage test --shard 3/16     # selected x 60
    python -m formal.mpcc_margin_schedule.reeval --stage aggregate

``--runs-root`` is the folder holding the pulled nominal runs (default: the laptop's
gce_results copy; on the VM the same path is filled by rsync before the run).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from formal.common import mpcc as P
from formal.common.paths import REPO_ROOT, run_dir

import common as exp12
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.jobs import load_stage, run_shard, write_json

RUNS_ROOT = REPO_ROOT / "gce_results" / "thesis-vm" / "formal" / "mpcc_nominal_training"
CONFIGS = ("state_fixed_alpha", "state_fixed_alpha_no_pair", "state_alpha0", "state_auto_alpha",
           "global_mu_per_lap")
RUNS = tuple(f"{c}_seed{s}" for c in CONFIGS for s in (0, 1))
# step 0 has no checkpoint (the step-0 actor is the constant 0.10 of every run, covered by E1)
STEPS = tuple(range(5_000, 100_001, 5_000))
LAST_STEP = STEPS[-1]


def val_jobs() -> list[dict]:
    return [dict(run=r, step=st, split="val", seed=seed)
            for r in RUNS for st in STEPS for seed in M.VALIDATION_STARTS]


def selection_path() -> Path:
    return run_dir(M.EXPERIMENT, "e3_selection") / "selection.json"


def test_jobs() -> list[dict]:
    sel = json.loads(selection_path().read_text())
    steps = sorted({(r, st) for r, v in sel["runs"].items() for st in v["test_steps"]})
    return [dict(run=r, step=st, split="test", seed=seed)
            for r, st in steps for seed in M.TEST_STARTS]


class Worker:
    """One controller per process; every checkpoint's actor shares it."""

    def __init__(self, runs_root: Path) -> None:
        self.root = runs_root
        cfgs = {r: json.loads((runs_root / r / "run_config.json").read_text()) for r in RUNS}
        kw = [{**c["controller"], "threads": 1} for c in cfgs.values()]
        if any(k != kw[0] for k in kw):
            raise SystemExit("the nominal runs do not share one controller configuration")
        self.kwargs = {**kw[0], "mu_bounds": tuple(kw[0]["mu_bounds"])}
        self.cfgs = cfgs
        self.controller = exp12.make_controller(**self.kwargs)
        env = exp12.make_env()
        self.spaces = (env.observation_space, env.action_space)
        env.close()
        self.fallback = exp12.Fallback(self.kwargs, exp12.make_env().unwrapped.cfg)
        self._loaded = (None, None)

    def actor(self, run: str, step: int):
        if self._loaded[0] != (run, step):
            a = self.cfgs[run]["trainer"]["actor"]
            mlp = a["mlp"]
            acfg = HierachicalMPCActorConfig(
                noise=a["noise"], extractor_name=a["extractor_name"],
                mlp=MlpConfig(hidden_dims=tuple(mlp["hidden_dims"]) if mlp["hidden_dims"] else None,
                              activation=mlp["activation"], weight_init=mlp["weight_init"],
                              batchnorm=mlp["batchnorm"]),
                distribution_name=a["distribution_name"],
                distribution_kwargs=a["distribution_kwargs"],
                residual=a["residual"], entropy_correction=a["entropy_correction"])
            pi = HierachicalMPCActor(acfg, *self.spaces, self.controller)
            state = torch.load(self.root / run / "ckpts" / f"{step}_pi.ckpt", weights_only=False)
            pi.load_state_dict(state)
            pi.eval()
            self._loaded = ((run, step), pi)
        return self._loaded[1]

    def __call__(self, job: dict) -> dict:
        pi = self.actor(job["run"], job["step"])
        return M.drive(self.controller, self.fallback, job["seed"], policy=pi)


def select() -> None:
    recs = load_stage("e3val", val_jobs())
    by = {}
    for r in recs:
        by.setdefault((r["job"]["run"], r["job"]["step"]), []).append(r)
    out = {}
    for run in RUNS:
        summaries = {st: {rule: M.summarise(by[(run, st)], rule) for rule in M.RULES}
                     for st in STEPS}
        chosen = {rule: min(STEPS, key=lambda st: (M.selection_key(summaries[st][rule]), st))
                  for rule in M.RULES}
        nominal = json.loads((RUNS_ROOT_ARG / run / "manifest.json").read_text())
        original = nominal["results"]["selected_step"]
        test_steps = sorted({chosen["pass_012"], chosen["pass_017"], LAST_STEP, original})
        out[run] = dict(selected_012=chosen["pass_012"], selected_017=chosen["pass_017"],
                        last=LAST_STEP, original_5start=original, test_steps=test_steps,
                        val={str(st): summaries[st] for st in STEPS})
        print(f"{run}: 012 -> {chosen['pass_012']} "
              f"({summaries[chosen['pass_012']]['pass_012']['pass_count']}/20 "
              f"{summaries[chosen['pass_012']]['pass_012']['mean_lap_passed']:.3f}), "
              f"017 -> {chosen['pass_017']}, original {original}")
    write_json(selection_path(), dict(stage="e3_selection", runs=out))


def aggregate() -> None:
    sel = json.loads(selection_path().read_text())
    recs = load_stage("e3test", test_jobs())
    by = {}
    for r in recs:
        by.setdefault((r["job"]["run"], r["job"]["step"]), []).append(r)
    table = {}
    for (run, st), laps in sorted(by.items()):
        laps = sorted(laps, key=lambda r: r["job"]["seed"])
        roles = [k for k in ("selected_012", "selected_017", "last", "original_5start")
                 if sel["runs"][run][k] == st]
        table[f"{run}@{st}"] = dict(run=run, step=st, roles=roles,
                                    **{rule: M.summarise(laps, rule) for rule in M.RULES})
    write_json(run_dir(M.EXPERIMENT, "e3_summary") / "summary.json",
               dict(stage="e3test", n_laps=len(recs), table=table))
    for k, v in table.items():
        print(f"{k:38s} {','.join(v['roles']):40s} "
              f"012 {v['pass_012']['pass_count']}/60 {v['pass_012']['mean_lap_passed']:.3f}  "
              f"017 {v['pass_017']['pass_count']}/60 {v['pass_017']['mean_lap_passed']:.3f}")


RUNS_ROOT_ARG = RUNS_ROOT


def main() -> None:
    global RUNS_ROOT_ARG
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("val", "select", "test", "aggregate"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    args = parser.parse_args()
    RUNS_ROOT_ARG = args.runs_root
    if args.stage in ("val", "test"):
        switches = M.configure_evaluation()
        stage_jobs = val_jobs() if args.stage == "val" else test_jobs()
        run_shard(f"e3{args.stage}", args.shard, stage_jobs, Worker(args.runs_root), dict(
            switches=switches, runs_root=str(args.runs_root), runs=RUNS, steps=STEPS,
            hard_substep_failure=True))
    elif args.stage == "select":
        select()
    else:
        aggregate()


if __name__ == "__main__":
    main()
