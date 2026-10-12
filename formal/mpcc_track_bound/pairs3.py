"""Phase 3 pair data on the chosen platform, and its offline gate (PROTOCOL.md, phase 3).

    python -m formal.mpcc_track_bound.pairs3 --stage run --shard 3/10
    python -m formal.mpcc_track_bound.pairs3 --stage aggregate
    python -m formal.mpcc_track_bound.pairs3 --stage gate

The design of mpcc_margin_schedule's E4b, moved to the chosen platform and to the phase-3 range:
a base lap at a constant mu ~ U[0.08, 0.40]; at one state on the lap, mu is moved by +-h for one
step (h in {0.005, 0.01}, half each), then the constant 0.20 drives to the lap end. Training
semantics of phase 3: a sub-step beyond 0.12 m ends the episode with -600; a step that needs
the fallback does NOT end it (rule track_012). Labels are discounted returns (gamma 0.995).
800 training (seeds 14000-14999) and 150 hold-out (15000-15199) valid pairs.

``gate``: the SAC-FOP critic architecture (11 observations) fitted on the pair loss alone must
reach a balanced sign accuracy of 0.65 on the hold-out pairs (as mpcc_margin_schedule's G-b6).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from formal.common import manifest
from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.common.paths import run_dir

import common as exp12

from formal.mpcc_margin_schedule import gate as G
from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule import pairs as PA
from formal.mpcc_track_bound import bound as B
from formal.mpcc_track_bound.jobs import load_stage, run_shard, write_json

STAGE = "pairs3"
BOX = (0.08, 0.40)
H_VALUES = (0.005, 0.01)
CONTINUATION_MU = 0.20
SEEDS = dict(train=tuple(range(14000, 15000)), holdout=tuple(range(15000, 15200)))
N_KEEP = dict(train=800, holdout=150)
GATE_THRESHOLD = 0.65


def platform_kwargs(**overrides) -> dict:
    sel = json.loads((run_dir(B.EXPERIMENT, "tune2_revised") / "selection.json").read_text())
    kw = dict(sel["controller_kwargs"], threads=1)
    kw["mu_bounds"] = tuple(kw["mu_bounds"])
    kw.update(overrides)
    return kw


def jobs() -> list[dict]:
    return [dict(kind="c", split=split, seed=seed) for split, seeds in SEEDS.items() for seed in seeds]


class Collector3(PA.Collector):
    """E4b's collector on the chosen platform; a fallback no longer ends the episode."""

    def __init__(self) -> None:          # noqa: D107 (parent __init__ replaced on purpose)
        self.kwargs = platform_kwargs()
        self.controller = exp12.make_controller(**self.kwargs)
        self.env_cfg = exp12.make_env().unwrapped.cfg
        self.fallback = exp12.Fallback(self.kwargs, self.env_cfg)

    def _env_step(self, env, fallback, obs, status, u, ctx, ctx_before):
        executed, ctx_exec, fb = fallback.resolve(obs, status, u, ctx, ctx_before=ctx_before)
        obs2, reward, terminated, truncated, info = env.step(executed)
        exp = info["exp"]
        end = ("violation" if exp["violation"] else "lap" if terminated else
               "timeout" if truncated else None)
        return obs2, float(reward), bool(terminated or truncated), ctx_exec, exp, end, fb

    def __call__(self, job: dict) -> dict:
        seed = job["seed"]
        rng = np.random.default_rng(seed)
        mu = float(rng.uniform(*BOX))
        h = float(rng.choice(H_VALUES))
        steps = self.base_lap(seed, lambda obs, st: (mu, mu))
        cands = [i for i, s in enumerate(steps) if s["status"] == 0 and not s["fallback"]
                 and s["obs"][0] > 0.0]
        out = dict(base=dict(policy="const", mu=mu), h=h, base_steps=len(steps),
                   base_end_max_abs_n=max(s["max_abs_n"] for s in steps))
        if not cands:
            return dict(out, valid=False, reason="no branch state")
        k = int(rng.choice(cands))
        src = steps[k]
        o11 = [float(x) for x in src["obs"]]
        res = {}
        for side, sign in (("lo", -1.0), ("hi", +1.0)):
            first = mu + sign * h
            r = self.branch(seed, src, first, lambda obs, st: (CONTINUATION_MU, st), None)
            r["obs"], r["mu"] = o11, first
            res[side] = r
        lo, hi = res["lo"], res["hi"]
        valid = lo["status0"] == 0 and hi["status0"] == 0
        return dict(out, valid=bool(valid), k=k, s=float(src["obs"][0]), mu_base_step=mu,
                    dim="mu_t", obs=o11, u_lo=lo["u0"], u_hi=hi["u0"], mu_lo=lo["mu"],
                    mu_hi=hi["mu"], g_lo=lo["G"], g_hi=hi["G"], dG=hi["G"] - lo["G"], weight=1.0,
                    end_lo=lo["end"], end_hi=hi["end"], steps_lo=lo["steps"], steps_hi=hi["steps"],
                    max_abs_n_lo=lo["max_abs_n"], max_abs_n_hi=hi["max_abs_n"],
                    status0_lo=lo["status0"], status0_hi=hi["status0"], gamma=PA.GAMMA)


def data_dir():
    return run_dir(B.EXPERIMENT, "pairs3_data")


def aggregate() -> None:
    recs = load_stage(STAGE, jobs())
    out = data_dir()
    summary = dict(stage=STAGE, n_jobs=len(recs), box=BOX, h=H_VALUES, continuation=CONTINUATION_MU)
    for split in ("train", "holdout"):
        rows = sorted((r for r in recs if r["job"]["split"] == split), key=lambda r: r["job"]["seed"])
        valid = [r for r in rows if r["valid"]]
        keep = valid[:N_KEEP[split]]
        if len(keep) < N_KEEP[split]:
            raise SystemExit(f"{STAGE} {split}: only {len(keep)} valid pairs")
        lines = []
        for r in keep:
            rec = {k: v for k, v in r.items() if k not in ("job", "wall_s")}
            rec["seed"], rec["split"] = r["job"]["seed"], split
            lines.append(json.dumps(rec))
        (out / f"{split}.jsonl").parent.mkdir(parents=True, exist_ok=True)
        (out / f"{split}.jsonl").write_text("\n".join(lines) + "\n")
        dG = np.array([r["dG"] for r in keep])
        ends = {}
        for r in keep:
            key = f"{r['end_lo']}/{r['end_hi']}"
            ends[key] = ends.get(key, 0) + 1
        summary[split] = dict(jobs=len(rows), valid=len(valid), kept=len(keep),
                              last_seed_used=keep[-1]["job"]["seed"],
                              positive=int((dG > 1e-6).sum()), negative=int((dG < -1e-6).sum()),
                              flat=int((np.abs(dG) <= 1e-6).sum()), ends=ends)
        print(f"{STAGE} {split}: {summary[split]}")
    write_json(out / "summary.json", summary)


def gate() -> None:
    out = run_dir(B.EXPERIMENT, "pairs3_gate")
    if out.exists():
        raise SystemExit(f"{out} already exists; formal runs are never resumed or overwritten")
    record = manifest.start(out, B.EXPERIMENT, dict(stage="pairs3_gate", updates=G.UPDATES,
                                                    batch=G.BATCH, lr=G.LR, seed=G.SEED,
                                                    threshold=GATE_THRESHOLD))
    status, t0, res = "failed", time.monotonic(), None
    try:
        res = G.fit("G-3", data_dir(), M.OBS_ENV)
        write_json(out / "gate.json", res)
        status = "finished"
    finally:
        manifest.finish(out, record, status, wall_s=time.monotonic() - t0,
                        **({} if res is None else dict(value=res["value"], passed=res["passed"])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("run", "aggregate", "gate"))
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.stage == "run":
        switches = B.configure_evaluation()
        run_shard(STAGE, args.shard, jobs(), Collector3(), dict(
            switches=switches, controller=platform_kwargs(), gamma=PA.GAMMA, box=BOX,
            h=H_VALUES, continuation=CONTINUATION_MU, fallback_ends_episode=False))
    elif args.stage == "aggregate":
        aggregate()
    else:
        gate()


if __name__ == "__main__":
    main()
