"""Phase 2 of PROTOCOL.md: on the platform chosen in phase 1, is there a prize for a
position-dependent mu over the best constant mu?

    python -m formal.mpcc_track_bound.prize --stage plan                     # writes prize_plan
    python -m formal.mpcc_track_bound.prize --stage const --shard 3/10       # constants, val + test
    python -m formal.mpcc_track_bound.prize --stage hand_val --shard 1/4     # schedule grid, val
    python -m formal.mpcc_track_bound.prize --stage ref --ref old_alpha0     # fixed references, test
    python -m formal.mpcc_track_bound.prize --stage select_hand              # val selection (+ edge)
    python -m formal.mpcc_track_bound.prize --stage hand_ext --shard 0/2     # only if on the edge
    python -m formal.mpcc_track_bound.prize --stage hand_test --shard 0/2    # selected schedule, test
    python -m formal.mpcc_track_bound.prize --stage aggregate                # tables and decision

``plan`` reads only phase 1's second-round ``tune2_revised/selection.json`` (tune starts).
Primary rule ``bound.PRIMARY_RULE`` = ``track_012`` (Shuyan 2026-10-12); ``pass_012`` is reported. ``--smoke`` replaces
every start set by tune starts 5000-5001 and is for code checks only (scratch output).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import OUTPUT_ROOT, REPO_ROOT, run_dir

import common as exp12
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.evaluate import paired, wilson
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound.jobs import load_stage, run_shard, write_json

SMOKE = False
# 2026-10-12, before any phase-2 lap: offsets scaled with mu* (0.25 instead of the ~0.15 the
# protocol was written for; +-0.06 is the same +-24 % of mu* as +-0.03 was of 0.125).
GRID_OFFSETS = (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06)
RING_OFFSETS = (-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08)
PRIZE_MIN_MS = 20.0
PLATFORM_SUMMARY = "tune2_revised"      # phase 1, second round, revised rule (Shuyan 2026-10-12)

# Fixed references on the test starts (reported, never selected). "old" = the current
# platform (every earlier formal run), "new" = the platform chosen in phase 1.
REFERENCE_RUNS = {
    "alpha0": ("mpcc_nominal_training", "state_alpha0_seed1", 45_000),
    "e6": ("mpcc_margin_schedule", "e6_seed1", 55_000),
}
REFERENCES = ("old_const", "old_hand", "old_alpha0", "old_e6", "new_alpha0", "new_e6")
OLD_BASELINE_MU = 0.1265
OLD_HAND = (0.135, 0.115)


def starts(split: str) -> tuple[int, ...]:
    return B.TUNE_STARTS[:2] if SMOKE else B.SPLITS[split]


def r4(x: float) -> float:
    return round(float(x), 4)


# ---------------------------------------------------------------------------- plan

def plan_path() -> Path:
    return run_dir(B.EXPERIMENT, "prize_plan") / "plan.json"


def plan() -> None:
    sel = json.loads((run_dir(B.EXPERIMENT, PLATFORM_SUMMARY) / "selection.json").read_text())
    if sel.get("chosen") is None:
        raise SystemExit(f"phase 1 chose no platform: {sel.get('reason')}")
    mu_star = float(sel["mu_star_tune"])
    hi = 0.35 if mu_star >= 0.24 else 0.30
    coarse = {r4(0.100 + 0.005 * i) for i in range(int(round((hi - 0.100) / 0.005)) + 1)}
    fine = {r4(mu_star + 0.001 * k) for k in range(-10, 11)}
    mus = sorted(m for m in coarse | fine if m > 0)
    centre = r4(round(mu_star / 0.005) * 0.005)
    grid = sorted({(r4(centre + a), r4(centre + b)) for a in GRID_OFFSETS for b in GRID_OFFSETS
                   if centre + a > 0 and centre + b > 0})
    if SMOKE:   # code check only: three constants and four schedules
        mus = [r4(mu_star - 0.005), r4(mu_star), r4(mu_star + 0.005)]
        grid = [(r4(centre + a), r4(centre + b)) for a, b in ((0, 0), (0.01, -0.01), (0.03, 0), (0, 0.03))]
    write_json(plan_path(), dict(platform=sel["chosen"], controller_kwargs=sel["controller_kwargs"],
                                 mu_star_tune=mu_star, const_mus=mus, hand_centre=centre,
                                 hand_grid=grid))
    print(f"platform {sel['chosen']}, mu* {mu_star}, {len(mus)} constants, "
          f"schedule grid centred on {centre} ({len(grid)} pairs)")


def load_plan() -> dict:
    return json.loads(plan_path().read_text())


def const_jobs() -> list[dict]:
    p = load_plan()
    return [dict(kind="const", mu=mu, split=split, seed=seed)
            for split in ("val", "test") for seed in starts(split) for mu in p["const_mus"]]


def hand_jobs(pairs, split: str) -> list[dict]:
    return [dict(kind="sched", mu_s=a, mu_c=b, split=split, seed=seed)
            for seed in starts(split) for a, b in pairs]


def hand_val_jobs() -> list[dict]:
    return hand_jobs([tuple(x) for x in load_plan()["hand_grid"]], "val")


def hand_selection_path() -> Path:
    return run_dir(B.EXPERIMENT, "prize_hand_selection") / "selection.json"


def ring_pairs() -> list[tuple[float, float]]:
    p = load_plan()
    c = p["hand_centre"]
    grid = {tuple(x) for x in p["hand_grid"]}
    ring = {(r4(c + a), r4(c + b)) for a in RING_OFFSETS for b in RING_OFFSETS}
    out = sorted(x for x in ring - grid if x[0] > 0 and x[1] > 0)
    return out[:2] if SMOKE else out


def hand_ext_jobs() -> list[dict]:
    return hand_jobs(ring_pairs(), "val")


def hand_test_jobs() -> list[dict]:
    sel = json.loads(hand_selection_path().read_text())
    return hand_jobs([tuple(sel["selected"])], "test")


def ref_jobs(ref: str) -> list[dict]:
    return [dict(kind="ref", ref=ref, split="test", seed=seed) for seed in starts("test")]


# ------------------------------------------------------------------------- workers

class PlatformWorker:
    """Constants and hand schedules on the chosen platform (one controller per process)."""

    def __init__(self) -> None:
        kw = dict(load_plan()["controller_kwargs"])
        kw["mu_bounds"] = tuple(kw["mu_bounds"])
        self.kwargs = kw
        self.controller = exp12.make_controller(**kw)
        self.fallback = exp12.Fallback(kw, exp12.make_env().unwrapped.cfg)

    def __call__(self, job: dict) -> dict:
        if job["kind"] == "const":
            return B.drive(self.controller, self.fallback, job["seed"], mu=job["mu"])
        pol = M.hand_schedule_policy(self.controller, job["mu_s"], job["mu_c"])
        return B.drive(self.controller, self.fallback, job["seed"], policy=pol)


def find_run(experiment: str, run: str) -> Path:
    for root in (OUTPUT_ROOT / experiment, REPO_ROOT / "gce_results" / "thesis-vm" / "formal" / experiment):
        if (root / run / "run_config.json").exists():
            return root / run
    raise SystemExit(f"run {experiment}/{run} not found")


class ReferenceWorker:
    """One fixed reference per process: a constant, a hand schedule or a trained actor."""

    def __init__(self, ref: str) -> None:
        self.ref = ref
        platform, what = ref.split("_", 1)
        if what in REFERENCE_RUNS:
            experiment, run, step = REFERENCE_RUNS[what]
            rdir = find_run(experiment, run)
            cfg = json.loads((rdir / "run_config.json").read_text())
            kw = dict(cfg["controller"], threads=1)
            kw["mu_bounds"] = tuple(kw["mu_bounds"])
            if platform == "new":   # the actor's own box and anchor, the chosen platform's solver
                new = load_plan()["controller_kwargs"]
                for k in ("solver_profile", "tol", "nlp_solver_max_iter", "n_slack_l1", "n_bound"):
                    if k in new:
                        kw[k] = new[k]
            self.kwargs = kw
            self.controller = exp12.make_controller(**kw)
            a = cfg["trainer"]["actor"]
            mlp = a["mlp"]
            acfg = HierachicalMPCActorConfig(
                noise=a["noise"], extractor_name=a["extractor_name"],
                mlp=MlpConfig(hidden_dims=tuple(mlp["hidden_dims"]) if mlp["hidden_dims"] else None,
                              activation=mlp["activation"], weight_init=mlp["weight_init"],
                              batchnorm=mlp["batchnorm"]),
                distribution_name=a["distribution_name"],
                distribution_kwargs=a["distribution_kwargs"],
                residual=a["residual"], entropy_correction=a["entropy_correction"])
            env = exp12.make_env()
            pi = HierachicalMPCActor(acfg, env.observation_space, env.action_space, self.controller)
            env.close()
            pi.load_state_dict(torch.load(rdir / "ckpts" / f"{step}_pi.ckpt", weights_only=False))
            pi.eval()
            self.policy = lambda: pi
            self.source = dict(run_dir=str(rdir), step=step)
        else:
            assert platform == "old"
            self.kwargs = B.controller_kwargs(B.CURRENT)
            self.controller = exp12.make_controller(**self.kwargs)
            if what == "const":
                self.policy = None
            else:
                self.policy = lambda: M.hand_schedule_policy(self.controller, *OLD_HAND)
            self.source = dict(mu=OLD_BASELINE_MU) if what == "const" else dict(hand=OLD_HAND)
        self.fallback = exp12.Fallback(self.kwargs, exp12.make_env().unwrapped.cfg)

    def __call__(self, job: dict) -> dict:
        assert job["ref"] == self.ref
        if self.policy is None:
            return B.drive(self.controller, self.fallback, job["seed"], mu=OLD_BASELINE_MU)
        return B.drive(self.controller, self.fallback, job["seed"], policy=self.policy())


# ------------------------------------------------------------------------ selection

def policy_key(job: dict) -> str:
    if job["kind"] == "const":
        return f"const_{job['mu']:.4f}"
    if job["kind"] == "sched":
        return f"sched_{job['mu_s']:.4f}_{job['mu_c']:.4f}"
    return f"ref_{job['ref']}"


def group(recs: list[dict]) -> dict:
    out = {}
    for r in recs:
        out.setdefault((policy_key(r["job"]), r["job"]["split"]), []).append(r)
    return {k: sorted(v, key=lambda r: r["job"]["seed"]) for k, v in out.items()}


def select_hand() -> None:
    p = load_plan()
    recs = load_stage("hand_val", hand_val_jobs())
    ext = list((OUTPUT_ROOT / B.EXPERIMENT).glob("hand_ext_shard*of*"))
    if ext:
        recs += load_stage("hand_ext", hand_ext_jobs())
    g = group(recs)
    pairs = sorted({(r["job"]["mu_s"], r["job"]["mu_c"]) for r in recs})
    summ = {pr: B.summarise(g[(f"sched_{pr[0]:.4f}_{pr[1]:.4f}", "val")], B.PRIMARY_RULE)
            for pr in pairs}
    best = min(pairs, key=lambda pr: (B.selection_key(summ[pr]), pr))
    c = p["hand_centre"]
    offsets = RING_OFFSETS if ext else GRID_OFFSETS
    edge = max(abs(best[0] - c), abs(best[1] - c)) >= max(offsets) - 1e-9
    write_json(hand_selection_path(), dict(
        selected=list(best), val=summ[best], on_edge=bool(edge), extended=bool(ext),
        extend_needed=bool(edge and not ext),
        table={f"{a:.4f},{b:.4f}": summ[(a, b)] for a, b in pairs}))
    print(f"selected schedule {best}: val {summ[best]['pass_count']}/{summ[best]['n_laps']} "
          f"{summ[best]['mean_lap_passed']:.4f}; on edge {edge}; extended {bool(ext)}"
          + ("  -> run hand_ext, then select_hand again" if edge and not ext else ""))


# ------------------------------------------------------------------------ aggregate

def aggregate() -> None:
    p = load_plan()
    recs = load_stage("const", const_jobs())
    hsel = json.loads(hand_selection_path().read_text())
    if hsel["extend_needed"]:
        raise SystemExit("the selected schedule is on the grid edge: run hand_ext first")
    recs += load_stage("hand_test", hand_test_jobs())
    for ref in REFERENCES:
        recs += load_stage(f"ref_{ref}", ref_jobs(ref))
    g = group(recs)
    table = {}
    for (key, split), laps in sorted(g.items()):
        table.setdefault(key, {})[split] = {rule: B.summarise(laps, rule) for rule in B.RULES}
    const_keys = [f"const_{mu:.4f}" for mu in p["const_mus"]]
    const_val = min(p["const_mus"], key=lambda mu: (
        B.selection_key(table[f"const_{mu:.4f}"]["val"][B.PRIMARY_RULE]), mu))
    hindsight = min(p["const_mus"], key=lambda mu: (
        B.selection_key(table[f"const_{mu:.4f}"]["test"][B.PRIMARY_RULE]), mu))
    hand = tuple(hsel["selected"])
    by_seed = lambda key: {r["job"]["seed"]: r for r in g[(key, "test")]}  # noqa: E731
    names = {
        "const_val": f"const_{const_val:.4f}", "hand_val": f"sched_{hand[0]:.4f}_{hand[1]:.4f}",
        "const_hindsight": f"const_{hindsight:.4f}",
        **{f"ref_{r}": f"ref_{r}" for r in REFERENCES}}
    comparisons = {}
    pairs_to_compare = [
        ("hand_val", "const_val"),                 # the decision
        ("const_val", "ref_old_const"),            # gain of the platform change itself
        ("const_val", "ref_old_hand"), ("const_val", "ref_old_alpha0"), ("const_val", "ref_old_e6"),
        ("ref_old_alpha0", "ref_old_const"), ("ref_old_e6", "ref_old_const"),   # replication
        ("ref_old_hand", "ref_old_const"),
        ("ref_new_alpha0", "const_val"), ("ref_new_e6", "const_val"),
        ("hand_val", "const_hindsight"),
    ]
    for a, b in pairs_to_compare:
        for rule in B.RULES:
            comparisons[f"{a} vs {b} [{rule}]"] = paired(by_seed(names[a]), by_seed(names[b]), rule)
    d = comparisons[f"hand_val vs const_val [{B.PRIMARY_RULE}]"]
    prize = bool(d["pass_policy"] >= d["pass_ref"] - 1 and d["both"] > 0
                 and d["lap_diff_ci_ms"][0] > 0 and d["lap_diff_ms"] >= PRIZE_MIN_MS)
    decision = dict(rule=f"pass >= const - 1, 95 % CI lower bound > 0, mean gain >= {PRIZE_MIN_MS} ms",
                    prize=prize, next_phase="3A (training)" if prize else "3B (multi-condition task)",
                    const_val=const_val, hand_val=list(hand), const_hindsight=hindsight,
                    comparison=d)
    out = run_dir(B.EXPERIMENT, "prize_summary")
    write_json(out / "summary.json", dict(plan=p, hand_selection=hsel, table=table, names=names,
                                          comparisons=comparisons, decision=decision))
    lines = ["| policy | split | rule | pass | lap [s] | exits | solver-failure laps | max abs n median |",
             "|---|---|---|---|---|---|---|---|"]
    for key in const_keys + [names["hand_val"]] + [f"ref_{r}" for r in REFERENCES]:
        for split, v in table.get(key, {}).items():
            for rule in B.RULES:
                s = v[rule]
                lines.append(f"| {key} | {split} | {rule} | {s['pass_count']}/{s['n_laps']} | "
                             f"{s['mean_lap_passed']:.4f} | {s['exit_laps']} | {s['solver_fail_laps']} | "
                             f"{s['max_abs_n_median']:.4f} |")
    lines += ["", "| comparison | pass | diff [ms] | 95 % CI | faster | McNemar p |", "|---|---|---|---|---|---|"]
    for k, v in comparisons.items():
        lines.append(f"| {k} | {v['pass_policy']} vs {v['pass_ref']} | {v['lap_diff_ms']:.1f} | "
                     f"[{v['lap_diff_ci_ms'][0]:.1f}, {v['lap_diff_ci_ms'][1]:.1f}] | "
                     f"{v['faster_fraction']:.2f} | {v['mcnemar_p']:.3f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print(f"const_val {const_val}, hand_val {hand}, hindsight const {hindsight}")
    for k, v in comparisons.items():
        print(f"{k}: pass {v['pass_policy']} vs {v['pass_ref']}, diff {v['lap_diff_ms']:.1f} ms "
              f"[{v['lap_diff_ci_ms'][0]:.1f}, {v['lap_diff_ci_ms'][1]:.1f}]")
    print("DECISION:", json.dumps({k: v for k, v in decision.items() if k != "comparison"}))


def main() -> None:
    global SMOKE
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=(
        "plan", "const", "hand_val", "ref", "select_hand", "hand_ext", "hand_test", "aggregate"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--ref", choices=REFERENCES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    SMOKE = args.smoke
    if args.stage == "plan":
        plan()
    elif args.stage == "select_hand":
        select_hand()
    elif args.stage == "aggregate":
        aggregate()
    else:
        switches = B.configure_evaluation()
        if args.stage == "ref":
            worker = ReferenceWorker(args.ref)
            stage, jobs = f"ref_{args.ref}", ref_jobs(args.ref)
            extra = dict(reference=args.ref, source=worker.source, controller=worker.kwargs)
        else:
            worker = PlatformWorker()
            stage = args.stage
            jobs = dict(const=const_jobs, hand_val=hand_val_jobs, hand_ext=hand_ext_jobs,
                        hand_test=hand_test_jobs)[stage]()
            extra = dict(controller=worker.kwargs, plan=load_plan())
        run_shard(stage, args.shard, jobs, worker, dict(switches=switches, smoke=SMOKE,
                                                         hard_substep_failure=True, **extra))


if __name__ == "__main__":
    main()
