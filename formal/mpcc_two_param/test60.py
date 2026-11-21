"""PROTOCOL.md, supplement 2026-11-20 (b): the twelve learner runs and the constant references on
60 fresh test starts.

    python -m formal.mpcc_two_param.test60 --stage plan                # validation files only
    python -m formal.mpcc_two_param.test60 --stage reconcile           # bitwise against earlier laps
    python -m formal.mpcc_two_param.test60 --stage run --shard 3/16
    python -m formal.mpcc_two_param.test60 --stage aggregate

``plan`` reads only the runs' validation files (starts 7000-7019, rule track_012). Per run and
budget it takes the last checkpoint and the checkpoint selected on validation: more laps inside,
then the faster mean lap, then the earlier step (the rule of formal/mpcc_track_bound/eval3.py).
Budgets: SAC-ZOP 50 000; SAC-FOP 50 000 (equal budget) and 100 000. A selected step 0 is the
initial pair, driven as the constant (0.10, 10).

Learners are driven exactly as their validations were (ctrl2.py controller and fallback, the
checkpoint's actor, deterministic). Constants are driven exactly as the map that selected the
best constant (formal/mpcc_mu_qc_map_z100/ctrl.py, z = 100 on all five soft constraints): the
best constant (1.85, 25.12), the other 11 of the map's 12 fastest admissible pairs, and the
initial pair. The two controllers agree at (1.85, 25.12) to 1e-6 s but not bitwise (laptop check
2026-11-20), so each reference is driven on the controller the thesis used for it.

Test starts 8400-8459: n ~ U[-0.02, 0.02], s and alpha nominal (the validation distribution),
never used before in this project. Each job is one lap; a lap does not depend on the job order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from formal.common import manifest
from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import OUTPUT_ROOT, REPO_ROOT, run_dir

from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.mpc_actor import HierachicalMPCActor, HierachicalMPCActorConfig

from formal.mpcc_margin_schedule.evaluate import paired
from formal.mpcc_mu_qc_map_z100 import ctrl as ZC
from formal.mpcc_track_bound import bound as B
from formal.mpcc_two_param import ctrl2 as C
from formal.mpcc_two_param import train2 as T

EXPERIMENT = "mpcc_two_param"
STAGE = "test60"
RULE = B.PRIMARY_RULE                                                # track_012
TEST_STARTS = tuple(range(8400, 8460))
VAL_STARTS = T.VAL_STARTS                                            # 7000-7019
SEEDS = (0, 1, 2)
ARMS = {"zop_state": ("zop_state_seed{k}", (50_000,)),
        "zop_global": ("zop_global_seed{k}", (50_000,)),
        "fop_state": ("fop_state_seed{k}_100k", (50_000, 100_000)),
        "fop_global": ("fop_global_seed{k}_100k", (50_000, 100_000))}
INITIAL = (0.10, 10.0)
BEST = (1.85, 25.1189)
# the 12 fastest admissible pairs of the z = 100 map (mpcc_mu_qc_map_two_z/summary/pairs.csv)
TOP12 = ((1.85, 25.1189), (1.85, 12.5893), (1.9, 19.9526), (1.85, 15.8489), (1.7, 7.9433),
         (1.9, 15.8489), (1.75, 10.0), (1.65, 6.3096), (1.75, 7.9433), (2.0, 12.5893),
         (2.0, 25.1189), (1.8, 19.9526))
CONSTANTS = TOP12 + (INITIAL,)
NEW_FILES = ("formal/mpcc_two_param/test60.py", "formal/mpcc_two_param/chain_test60.sh",
             "formal/mpcc_two_param/PROTOCOL.md")


def code_supplement() -> dict:
    """The files added to the VM tree after its stamp, with their sha256 (the stamp cannot list them)."""
    return {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest() for p in NEW_FILES}


def runs() -> list[tuple[str, int, str, tuple]]:
    return [(arm, k, name.format(k=k), budgets) for arm, (name, budgets) in ARMS.items() for k in SEEDS]


def plan_path() -> Path:
    return run_dir(EXPERIMENT, f"{STAGE}_plan") / "plan.json"


def validations(run: str) -> list[dict]:
    root = run_dir(EXPERIMENT, run)
    return sorted((json.loads(p.read_text()) for p in root.glob("validation_*.json")), key=lambda v: v["step"])


def key(v: dict) -> tuple:
    s = v["summary"][RULE]
    lap = s["mean_lap_passed"]
    return (-s["pass_count"], lap if np.isfinite(lap) else math.inf, v["step"])


# ------------------------------------------------------------------------------- plan

def check_top12() -> str:
    f = OUTPUT_ROOT / "mpcc_mu_qc_map_two_z" / "summary" / "pairs.csv"
    if not f.exists():
        return f"not checked ({f} missing)"
    import csv
    rows = [r for r in csv.DictReader(f.open()) if float(r["z"]) == 100.0 and int(r["val_track"]) == 20]
    rows.sort(key=lambda r: float(r["val_lap_mean"]))
    got = tuple((round(float(r["mu"]), 4), round(float(r["q_c"]), 4)) for r in rows[:12])
    if got != tuple((round(m, 4), round(q, 4)) for m, q in TOP12):
        raise SystemExit(f"TOP12 differs from the map: {got}")
    return "equal to the map's 12 fastest admissible pairs"


def plan() -> None:
    out = {}
    for arm, k, run, budgets in runs():
        vals = validations(run)
        steps = [v["step"] for v in vals]
        entry = dict(arm=arm, seed=k, budgets={})
        for b in budgets:
            if b not in steps:
                raise SystemExit(f"{run}: no validation at {b}")
            sel = min((v for v in vals if v["step"] <= b), key=key)
            entry["budgets"][str(b)] = dict(
                selected=sel["step"], last=b,
                selected_val=dict(pass_count=sel["summary"][RULE]["pass_count"],
                                  mean_lap=sel["summary"][RULE]["mean_lap_passed"]),
                last_val=dict(pass_count=next(v for v in vals if v["step"] == b)["summary"][RULE]["pass_count"],
                              mean_lap=next(v for v in vals if v["step"] == b)["summary"][RULE]["mean_lap_passed"]))
        out[run] = entry
    path = plan_path()
    if path.exists():
        raise SystemExit(f"{path} already exists; formal runs are never resumed or overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(runs=out, constants=[list(c) for c in CONSTANTS], test_starts=list(TEST_STARTS),
                                    rule=f"{RULE}: more inside, then faster mean lap, then earlier step",
                                    top12=check_top12(), code_supplement=code_supplement()), indent=1) + "\n")
    for run, e in out.items():
        print(run, {b: (x["selected"], x["selected_val"]) for b, x in e["budgets"].items()})


def jobs() -> list[dict]:
    p = json.loads(plan_path().read_text())
    pol = set()
    for run, e in p["runs"].items():
        for x in e["budgets"].values():
            for step in (x["selected"], x["last"]):
                pol.add((run, step))
    out = [dict(kind="policy", run=run, step=step, seed=s) for run, step in sorted(pol) if step > 0
           for s in TEST_STARTS]
    out += [dict(kind="const", mu=m, q_c=q, seed=s) for m, q in sorted(CONSTANTS) for s in TEST_STARTS]
    return out


# ------------------------------------------------------------------------------- driving

class Worker:
    """One ctrl2 controller for every learner checkpoint; one map controller per constant mu."""

    def __init__(self) -> None:
        self.ctrl2, self.fb2 = None, None
        self.zc, self.zfb = {}, None
        self.loaded = (None, None)

    def actor(self, run: str, step: int):
        if self.loaded[0] != (run, step):
            cfg = json.loads((run_dir(EXPERIMENT, run) / "run_config.json").read_text())
            a = cfg["trainer"]["actor"]
            mlp = a["mlp"]
            acfg = HierachicalMPCActorConfig(
                noise=a["noise"], extractor_name=a["extractor_name"],
                mlp=MlpConfig(hidden_dims=tuple(mlp["hidden_dims"]) if mlp["hidden_dims"] else None,
                              activation=mlp["activation"], weight_init=mlp["weight_init"],
                              batchnorm=mlp["batchnorm"]),
                distribution_name=a["distribution_name"], distribution_kwargs=a["distribution_kwargs"],
                residual=a["residual"], entropy_correction=a["entropy_correction"])
            env = T.make_train_env(0)
            pi = HierachicalMPCActor(acfg, env.observation_space, env.action_space, self.ctrl2)
            env.close()
            pi.load_state_dict(torch.load(run_dir(EXPERIMENT, run) / "ckpts" / f"{step}_pi.ckpt",
                                          weights_only=False))
            pi.eval()
            self.loaded = ((run, step), pi)
        return self.loaded[1]

    def __call__(self, job: dict) -> dict:
        if job["kind"] == "policy":
            if self.ctrl2 is None:
                self.ctrl2, self.fb2 = C.make_controller(threads=1), C.Fallback2()
            pi = self.actor(job["run"], job["step"])
            pi.controller = self.ctrl2
            with torch.no_grad():
                return C.drive(self.ctrl2, self.fb2, job["seed"], pi=pi)
        if self.zfb is None:
            self.zfb = ZC.make_fallback(ZC.SLACK_L1)
        mu = job["mu"]
        if mu not in self.zc:
            self.zc = {mu: ZC.make_controller(mu, slack_l1=ZC.SLACK_L1)}   # one compiled mu at a time
        return ZC.drive(self.zc[mu], self.zfb, job["q_c"], job["seed"])


def shard_dir(shard: str) -> Path:
    i, n = (int(x) for x in shard.split("/"))
    return run_dir(EXPERIMENT, f"{STAGE}_shard{i:02d}of{n:02d}")


def my_jobs(all_jobs: list[dict], shard: str) -> list[dict]:
    """Contiguous chunks of the job list (policy laps grouped by checkpoint, constants by mu)."""
    i, n = (int(x) for x in shard.split("/"))
    edges = np.linspace(0, len(all_jobs), n + 1).round().astype(int)
    return all_jobs[edges[i]:edges[i + 1]]


def rerun_dir(shard: str, piece: str) -> Path:
    i, n = (int(x) for x in shard.split("/"))
    j, m = (int(x) for x in piece.split("/"))
    return run_dir(EXPERIMENT, f"{STAGE}_rerun{i:02d}of{n:02d}_piece{j:02d}of{m:02d}")


def run_shard(shard: str, piece: str | None = None) -> None:
    """One shard, or (``piece`` j/m) the j-th contiguous piece of a shard's jobs into a new rerun directory."""
    out = shard_dir(shard) if piece is None else rerun_dir(shard, piece)
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    all_jobs = jobs()
    mine = my_jobs(all_jobs, shard)
    if piece is not None:
        mine = my_jobs(mine, piece)
    switches = B.configure_evaluation()
    record = manifest.start(out, EXPERIMENT, dict(stage=STAGE, shard=shard, piece=piece, n_jobs_total=len(all_jobs),
                                                  n_jobs_shard=len(mine), switches=switches,
                                                  test_starts=list(TEST_STARTS), code_supplement=code_supplement()))
    status, done, t0, work = "failed", 0, time.monotonic(), Worker()
    try:
        with (out / "laps.jsonl").open("a") as fh:
            for job in mine:
                t = time.monotonic()
                rec = dict(job=job, **work(job))
                rec["wall_s"] = time.monotonic() - t
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
                if done % 20 == 0:
                    # lap_time_interp_s is None on a lap that leaves the track (2026-11-20: a format of None
                    # ended shard 3 after 160 of its 161 laps)
                    print(f"[{STAGE} {shard}] {done}/{len(mine)} {job} {RULE}={rec[RULE]} "
                          f"lap={rec['lap_time_interp_s']}", flush=True)
        status = "finished"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, jobs_done=done, seconds_per_job=(time.monotonic() - t0) / max(done, 1))


# ------------------------------------------------------------------------------- reconcile

def map_laps(mu: float, q_c: float, seeds) -> dict:
    root = OUTPUT_ROOT / "mpcc_mu_qc_map_two_z"
    out = {}
    for f in root.glob("run_shard*of*/laps.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                j = r["job"]
                if j["z"] == 100.0 and abs(j["mu"] - mu) < 1e-9 and abs(j["q_c"] - q_c) < 1e-6 and j["seed"] in seeds:
                    out[j["seed"]] = r
    return out


def reconcile() -> None:
    """Learner laps against their validation files and constant laps against the map, bitwise."""
    out = run_dir(EXPERIMENT, f"{STAGE}_reconcile")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    checks = [("policy", "zop_state_seed0", 50_000, 7000), ("policy", "zop_state_seed0", 50_000, 7019),
              ("policy", "zop_global_seed1", 50_000, 7000), ("policy", "fop_state_seed0_100k", 50_000, 7000),
              ("const", BEST, None, 7000), ("const", BEST, None, 7008), ("const", INITIAL, None, 7000)]
    switches = B.configure_evaluation()
    record = manifest.start(out, EXPERIMENT, dict(stage=f"{STAGE}_reconcile", checks=[list(map(str, c)) for c in checks],
                                                  switches=switches, code_supplement=code_supplement()))
    status, results, work = "failed", [], Worker()
    keys = ("lap_time_interp_s", "max_abs_n", RULE, "steps")
    try:
        for kind, what, step, seed in checks:
            if kind == "policy":
                v = json.loads((run_dir(EXPERIMENT, what) / f"validation_{step}.json").read_text())
                ref = next(r for r in v["laps"] if r["seed"] == seed)
                now = work(dict(kind="policy", run=what, step=step, seed=seed))
                name = f"{what}@{step}"
            else:
                ref = map_laps(what[0], what[1], (seed,))[seed]
                now = work(dict(kind="const", mu=what[0], q_c=what[1], seed=seed))
                name = f"const {what}"
            eq = all(now.get(k) == ref.get(k) for k in keys)
            results.append(dict(name=name, seed=seed, equal=eq, now={k: now.get(k) for k in keys},
                                earlier={k: ref.get(k) for k in keys}))
            print(f"[reconcile] {name} start {seed}: {'bitwise' if eq else 'DIFFERENT'} "
                  f"{now['lap_time_interp_s']!r} vs {ref['lap_time_interp_s']!r}", flush=True)
        (out / "reconcile.json").write_text(json.dumps(results, indent=1) + "\n")
        status = "finished" if all(r["equal"] for r in results) else "mismatch"
    except Exception:
        traceback.print_exc()
        raise
    finally:
        manifest.finish(out, record, status, results=results)


# ------------------------------------------------------------------------------- aggregate

def exit_bound(inside: int, n: int) -> float:
    """One-sided 95 % upper bound of the exit rate when ``n - inside`` of ``n`` laps left the track."""
    from scipy.stats import beta
    k = n - inside
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def summarise(laps: dict) -> dict:
    rs = list(laps.values())
    ok = [r for r in rs if r[RULE]]
    return dict(n=len(rs), inside=len(ok), exit_rate_upper95=exit_bound(len(ok), len(rs)),
                mean_lap=float(np.mean([r["lap_time_interp_s"] for r in ok])) if ok else None,
                exits=int(sum(r["exit_012"] for r in rs)), fallback_laps=int(sum(r["solver_fail"] for r in rs)),
                exit_s=sorted(round(float(r["exit_s"]), 2) for r in rs if r.get("exit_012")))


def aggregate() -> None:
    p = json.loads(plan_path().read_text())
    recs, reruns = [], {}
    root = OUTPUT_ROOT.joinpath(EXPERIMENT)
    read = lambda d: [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]  # noqa: E731
    key = lambda j: json.dumps(j, sort_keys=True)  # noqa: E731
    for d in sorted(x for x in root.glob(f"{STAGE}_shard*of*") if x.is_dir()):
        m = json.loads((d / "manifest.json").read_text())
        if m.get("status") == "finished":
            recs += read(d)
            continue
        # a failed shard is replaced by its rerun pieces, which must cover its job list exactly
        i, n = int(d.name[len(f"{STAGE}_shard"):][:2]), int(d.name[-2:])
        pieces = sorted(x for x in root.glob(f"{STAGE}_rerun{i:02d}of{n:02d}_piece*") if x.is_dir())
        if not pieces or any(json.loads((x / "manifest.json").read_text()).get("status") != "finished" for x in pieces):
            raise SystemExit(f"{d} has status {m.get('status')!r} and no complete rerun")
        new = [r for x in pieces for r in read(x)]
        if sorted(key(r["job"]) for r in new) != sorted(key(j) for j in my_jobs(jobs(), f"{i}/{n}")):
            raise SystemExit(f"rerun of {d.name} does not cover its jobs exactly")
        old = {key(r["job"]): r for r in read(d)}
        keys = ("lap_time_interp_s", "max_abs_n", RULE, "steps")
        same = [all(r.get(k) == old[key(r["job"])].get(k) for k in keys) for r in new if key(r["job"]) in old]
        reruns[d.name] = dict(failed_laps_written=len(old), rerun_laps=len(new), overlap=len(same),
                              overlap_bitwise=int(sum(same)), pieces=[x.name for x in pieces])
        print(f"{d.name}: replaced by {len(pieces)} rerun pieces; {sum(same)}/{len(same)} overlapping laps bitwise")
        recs += new
    want = sorted(json.dumps(j, sort_keys=True) for j in jobs())
    got = sorted(json.dumps(r["job"], sort_keys=True) for r in recs)
    if want != got:
        raise SystemExit(f"job list incomplete or duplicated ({len(got)} of {len(want)})")
    pol, const = {}, {}
    for r in recs:
        j = r["job"]
        if j["kind"] == "policy":
            pol.setdefault((j["run"], j["step"]), {})[j["seed"]] = r
        else:
            const.setdefault((j["mu"], j["q_c"]), {})[j["seed"]] = r
    best, init = const[BEST], const[INITIAL]
    constants = {f"{m:g}_{q:g}": dict(mu=m, q_c=q, **summarise(c), gain_vs_best=paired(c, best, RULE))
                 for (m, q), c in const.items()}
    table = {}
    for run, e in p["runs"].items():
        for b, x in e["budgets"].items():
            for role in ("selected", "last"):
                step = x[role]
                laps = pol[(run, step)] if step > 0 else init
                table[f"{run}|{b}|{role}"] = dict(
                    arm=e["arm"], seed=e["seed"], budget=int(b), role=role, step=step,
                    val=x[f"{role}_val"], test=summarise(laps),
                    gain_vs_best=paired(laps, best, RULE), gain_vs_initial=paired(laps, init, RULE))
    out = run_dir(EXPERIMENT, f"{STAGE}_summary")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(plan=p, reruns=reruns, constants=constants, policies=table), indent=1,
                                                 default=float) + "\n")
    lines = ["gain = reference lap minus policy lap on starts where both are inside (positive: policy faster)", "",
             "| run | budget | role | step | val in / lap | test in / lap | exits at s | gain vs best [ms] (CI) | in: pol vs best |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, e in table.items():
        t, g = e["test"], e["gain_vs_best"]
        lines.append(f"| {k.split('|')[0]} | {e['budget']} | {e['role']} | {e['step']} | "
                     f"{e['val']['pass_count']} / {e['val']['mean_lap']:.3f} | {t['inside']} / "
                     f"{(t['mean_lap'] or float('nan')):.3f} | {t['exit_s']} | {g['lap_diff_ms']:+.1f} "
                     f"[{g['lap_diff_ci_ms'][0]:+.1f}, {g['lap_diff_ci_ms'][1]:+.1f}] | {g['pass_policy']} vs {g['pass_ref']} |")
    lines += ["", "| constant | test in / lap | exit-rate upper 95 % | gain vs best [ms] |", "|---|---|---|---|"]
    for k, c in sorted(constants.items(), key=lambda kv: (kv[1]["mean_lap"] or 99)):
        lines.append(f"| ({c['mu']}, {c['q_c']}) | {c['inside']} / {(c['mean_lap'] or float('nan')):.3f} | "
                     f"{c['exit_rate_upper95']:.3f} | {c['gain_vs_best']['lap_diff_ms']:+.1f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True, choices=("plan", "reconcile", "run", "aggregate"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--piece", default=None, help="j/m: rerun the j-th of m pieces of a failed shard")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    {"plan": plan, "reconcile": reconcile, "aggregate": aggregate}.get(a.stage, lambda: run_shard(a.shard, a.piece))()


if __name__ == "__main__":
    main()
