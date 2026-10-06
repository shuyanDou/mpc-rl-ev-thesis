"""E4: same-state pair data under the 0.12 m training reward (PROTOCOL.md).

    python -m formal.mpcc_margin_schedule.pairs --kind a --stage run --shard 3/16
    python -m formal.mpcc_margin_schedule.pairs --kind a --stage aggregate
    (same with --kind b)

E4a (schedule pairs, for the E5 critic): a base lap with (mu_s, mu_c) ~ U[0.105, 0.145]^2 under
the schedule rule; at one state, one of the two numbers is moved by +-h and held to the lap
end. E4b (per-step pairs, for the E5 residual and the E6 critic): a base lap with a constant
mu ~ U[0.11, 0.14] (half the seeds) or one of the two hand schedules; at one state, mu is moved
by +-h for one step, then the constant 0.125 drives to the lap end.

Every lap and branch runs under the E5/E6 training semantics: a sub-step beyond 0.12 m is a
violation (-600, episode ends), and a step that needs the fallback also ends the episode with
-600. Labels are discounted returns from the branch state (gamma 0.995). One pair per start
seed; the aggregate keeps the first 800 valid training and 150 valid hold-out pairs in seed
order (valid = both branch solves at the branch state converged).
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import torch

from formal.common import mpcc as P
from formal.common.paths import run_dir

import common as exp12
from prefill_boundary import restore as restore_snapshot, snapshot as snapshot_env

from formal.mpcc_margin_schedule import margin as M
from formal.mpcc_margin_schedule.jobs import load_stage, run_shard, write_json

GAMMA = 0.995
H_VALUES = (0.0025, 0.005)
PENALTY = float(exp12.REWARD.w_violation)          # 600
CONTINUATION_MU_B = 0.125
BOX_A = (0.105, 0.145)
BOX_B = (0.11, 0.14)
SEEDS = {
    "a": dict(train=tuple(range(10000, 11000)), holdout=tuple(range(11000, 11200))),
    "b": dict(train=tuple(range(12000, 13000)), holdout=tuple(range(13000, 13200))),
}
N_KEEP = dict(train=800, holdout=150)


def jobs(kind: str) -> list[dict]:
    return [dict(kind=kind, split=split, seed=seed)
            for split, seeds in SEEDS[kind].items() for seed in seeds]


class Collector:
    def __init__(self) -> None:
        self.kwargs = P.controller_kwargs(threads=1)
        self.controller = exp12.make_controller(**self.kwargs)
        self.env_cfg = exp12.make_env().unwrapped.cfg
        # One fallback for every lap and branch, reset before each (as the trainer and the
        # evaluation workers do): a new Fallback compiles its own solver at its first use.
        self.fallback = exp12.Fallback(self.kwargs, self.env_cfg)

    # ------------------------------------------------------------------ one step
    def _solve(self, obs, mu, ctx, shift=True):
        ob = torch.as_tensor(np.asarray(obs, dtype=np.float32))[None]
        mu_t = torch.tensor([[float(mu)]], dtype=torch.float32)
        with torch.no_grad():
            if shift:
                ctx, action = self.controller(ob, mu_t, ctx=ctx)
            else:
                with exp12.no_shift(self.controller):
                    ctx, action = self.controller(ob, mu_t, ctx=ctx)
        status = int(np.asarray(ctx.status).reshape(-1)[0])
        return ctx, action.numpy()[0].astype(np.float64), status

    def _env_step(self, env, fallback, obs, status, u, ctx, ctx_before):
        """The training step: fallback in front of the plant, a fallback ends the episode."""
        executed, ctx_exec, fb = fallback.resolve(obs, status, u, ctx, ctx_before=ctx_before)
        obs2, reward, terminated, truncated, info = env.step(executed)
        exp = info["exp"]
        end = None
        if fb["fallback_used"] and not exp["violation"]:
            reward = float(reward) - PENALTY
            truncated, end = True, "fallback"
        elif exp["violation"]:
            end = "violation"
        elif terminated:
            end = "lap"
        elif truncated:
            end = "timeout"
        return obs2, float(reward), bool(terminated or truncated), ctx_exec, exp, end, fb

    # ------------------------------------------------------------------ base lap
    def base_lap(self, seed: int, policy) -> list[dict]:
        """``policy(obs, state) -> (mu, new_state)``; returns every step with what a branch needs."""
        env = M.make_train_env(seed)
        obs, _ = env.reset(seed=seed)
        fallback = self.fallback
        fallback.reset()
        ctx, state, steps, done = None, None, [], False
        while not done:
            before = np.asarray(obs, dtype=np.float64).copy()
            snap = snapshot_env(env)
            mu, new_state = policy(before, state)
            solved, u, status = self._solve(before, mu, ctx)
            ctx_copy = copy.deepcopy(solved)
            obs, reward, done, ctx_exec, exp, end, fb = self._env_step(
                env, fallback, before, status, u, solved, ctx)
            steps.append(dict(obs=before, snap=snap, ctx=ctx_copy, mu=mu, state=state,
                              status=status, fallback=int(fb["fallback_used"]),
                              max_abs_n=float(exp["max_abs_n_substep"])))
            state, ctx = new_state, ctx_exec
        env.close()
        return steps

    # ------------------------------------------------------------------ branch
    def branch(self, seed: int, src: dict, first_mu: float, continuation, state) -> dict:
        """Return from ``src``: ``first_mu`` at the branch state, then ``continuation``."""
        solved, u0, status0 = self._solve(src["obs"], first_mu, copy.deepcopy(src["ctx"]),
                                          shift=False)
        env = M.make_train_env(seed)
        env.reset(seed=seed)
        obs = restore_snapshot(env, src["snap"])
        fallback = self.fallback
        fallback.reset()
        G, disc, n, max_n = 0.0, 1.0, 0, 0.0
        ctx, ctx_before, status, u = solved, copy.deepcopy(src["ctx"]), status0, u0
        while True:
            obs2, reward, done, ctx_exec, exp, end, _ = self._env_step(
                env, fallback, obs, status, u, ctx, ctx_before)
            G += disc * reward
            disc *= GAMMA
            n += 1
            max_n = max(max_n, float(exp["max_abs_n_substep"]))
            if done:
                break
            obs, ctx_before = np.asarray(obs2, dtype=np.float64), ctx_exec
            mu, state = continuation(obs, state)
            ctx, u, status = self._solve(obs, mu, ctx_exec)
        env.close()
        return dict(G=G, steps=n, end=end, status0=status0, u0=u0.tolist(), max_abs_n=max_n)

    # ------------------------------------------------------------------ one pair
    def __call__(self, job: dict) -> dict:
        seed, kind = job["seed"], job["kind"]
        rng = np.random.default_rng(seed)
        if kind == "a":
            mu_s, mu_c = (float(x) for x in rng.uniform(*BOX_A, size=2))
            dim = int(rng.integers(2))
            h = float(rng.choice(H_VALUES))
            base = dict(policy="schedule", mu_s=mu_s, mu_c=mu_c)
        else:
            which = rng.choice(["const", "sched0", "sched1"], p=[0.5, 0.25, 0.25])
            h = float(rng.choice(H_VALUES))
            if which == "const":
                mu = float(rng.uniform(*BOX_B))
                mu_s = mu_c = mu
                base = dict(policy="const", mu=mu)
            else:
                mu_s, mu_c = M.HAND_SCHEDULES[int(which[-1])]
                base = dict(policy="schedule", mu_s=mu_s, mu_c=mu_c)
        if base["policy"] == "const":
            policy = lambda obs, st: (base["mu"], base["mu"])      # noqa: E731
        else:
            def policy(obs, st, a=mu_s, c=mu_c):
                prev = a if st is None else st
                m = M.scheduled_mu(a, c, obs, prev)
                return m, m
        steps = self.base_lap(seed, policy)
        cands = [i for i, s in enumerate(steps)
                 if s["status"] == 0 and not s["fallback"] and s["obs"][0] > 0.0]
        out = dict(base=base, h=h, base_steps=len(steps),
                   base_end_max_abs_n=max(s["max_abs_n"] for s in steps))
        if not cands:
            return dict(out, valid=False, reason="no branch state")
        k = int(rng.choice(cands))
        src = steps[k]
        prev = src["state"] if src["state"] is not None else mu_s   # schedule state before k
        if base["policy"] == "const":
            prev = base["mu"]
        o11 = [float(x) for x in src["obs"]]
        res = {}
        for side, sign in (("lo", -1.0), ("hi", +1.0)):
            if kind == "a":
                b = [mu_s, mu_c]
                b[dim] += sign * h
                first = M.scheduled_mu(b[0], b[1], src["obs"], prev)

                def cont(obs, st, b0=b[0], b1=b[1]):
                    m = M.scheduled_mu(b0, b1, obs, st)
                    return m, m
                r = self.branch(seed, src, first, cont, first)
                r["obs"] = o11 + [b[0], b[1], prev]
                r["mu"] = (mu_s, mu_c)[dim] + sign * h
            else:
                center = src["mu"]
                first = center + sign * h
                cont = lambda obs, st: (CONTINUATION_MU_B, st)      # noqa: E731
                r = self.branch(seed, src, first, cont, None)
                r["obs"] = o11 + [mu_s, mu_c, prev]
                r["mu"] = first
            res[side] = r
        lo, hi = res["lo"], res["hi"]
        valid = lo["status0"] == 0 and hi["status0"] == 0
        rec = dict(out, valid=bool(valid), k=k, s=float(src["obs"][0]),
                   corner_weight=M.corner_weight(src["obs"]), mu_base_step=float(src["mu"]),
                   dim=("mu_s", "mu_c")[dim] if kind == "a" else "mu_t",
                   obs=lo["obs"], u_lo=lo["u0"], u_hi=hi["u0"], mu_lo=lo["mu"], mu_hi=hi["mu"],
                   g_lo=lo["G"], g_hi=hi["G"], dG=hi["G"] - lo["G"], weight=1.0,
                   end_lo=lo["end"], end_hi=hi["end"], steps_lo=lo["steps"], steps_hi=hi["steps"],
                   max_abs_n_lo=lo["max_abs_n"], max_abs_n_hi=hi["max_abs_n"],
                   status0_lo=lo["status0"], status0_hi=hi["status0"], gamma=GAMMA)
        if kind == "a":
            rec["obs_hi"] = hi["obs"]
        return rec


def aggregate(kind: str) -> None:
    recs = load_stage(f"pairs_{kind}", jobs(kind))
    out = run_dir(M.EXPERIMENT, f"pairs_{kind}_data")
    summary = dict(stage=f"pairs_{kind}", n_jobs=len(recs))
    for split in ("train", "holdout"):
        rows = sorted((r for r in recs if r["job"]["split"] == split),
                      key=lambda r: r["job"]["seed"])
        valid = [r for r in rows if r["valid"]]
        keep = valid[:N_KEEP[split]]
        if len(keep) < N_KEEP[split]:
            raise SystemExit(f"pairs_{kind} {split}: only {len(keep)} valid pairs")
        lines = []
        for r in keep:
            rec = {k: v for k, v in r.items() if k not in ("job", "wall_s")}
            rec["seed"] = r["job"]["seed"]
            rec["split"] = split
            lines.append(json.dumps(rec))
        path = out / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        dG = np.array([r["dG"] for r in keep])
        slope = dG / np.array([r["mu_hi"] - r["mu_lo"] for r in keep])
        ends = {}
        for r in keep:
            key = f"{r['end_lo']}/{r['end_hi']}"
            ends[key] = ends.get(key, 0) + 1
        summary[split] = dict(
            jobs=len(rows), valid=len(valid), kept=len(keep),
            last_seed_used=keep[-1]["job"]["seed"],
            positive=int((dG > 1e-6).sum()), negative=int((dG < -1e-6).sum()),
            flat=int((np.abs(dG) <= 1e-6).sum()),
            slope_median_abs=float(np.median(np.abs(slope))),
            slope_quantiles=[float(x) for x in np.percentile(slope, [5, 25, 50, 75, 95])],
            ends=ends,
            by_dim={d: int(sum(r["dim"] == d for r in keep))
                    for d in sorted({r["dim"] for r in keep})})
        print(f"pairs_{kind} {split}: {summary[split]}")
    write_json(out / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kind", required=True, choices=("a", "b"))
    parser.add_argument("--stage", required=True, choices=("run", "aggregate"))
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    if args.stage == "run":
        switches = P.configure()
        torch.set_num_threads(1)
        run_shard(f"pairs_{args.kind}", args.shard, jobs(args.kind), Collector(), dict(
            switches=switches, controller=P.controller_kwargs(threads=1), gamma=GAMMA,
            h_values=H_VALUES, penalty=PENALTY, n_max_train=M.N_MAX_MARGIN,
            box_a=BOX_A, box_b=BOX_B, continuation_mu_b=CONTINUATION_MU_B))
    else:
        aggregate(args.kind)


if __name__ == "__main__":
    main()
