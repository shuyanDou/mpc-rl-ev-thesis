"""Task-1 round 2, D1: is the safety-cliff direction a learnable property of the state?

Round 1 (output/exp12/task1) found the cliff rank gate at 0.45-0.67 on a holdout of 6-31 pairs.
Before tuning any loss, this script measures what ANY function of (state, mu) could achieve.

For every selected source state (the same replay states as task1/onpolicy_pairs_v1, frozen
critic-only policy, centre mu = mu(s)) it runs the deterministic closed loop to the end of the
episode under three kinds of mu perturbation:

  single  mu(s)+delta on the FIRST step only, then the frozen policy      (what the critic sees)
  hold10  mu(s)+delta for 10 steps (1 s), then the frozen policy          (temporal abstraction)
  sustain mu(s)+delta for the rest of the episode                         (a fixed-mu change)

delta grid for `single`: 0 (twice, determinism), +-1e-4, +-1e-3, +-3e-3, +-1e-2, +-2e-2.
`hold10` and `sustain`: +-1e-2.

Stages (resumable, shardable):
  python t1r2_cliff_diag.py --stage sources
  python t1r2_cliff_diag.py --stage collect --shard 0/4
  python t1r2_cliff_diag.py --stage aggregate
"""
from __future__ import annotations

from pathlib import Path
import argparse
import copy
import glob
import json

import numpy as np
import torch

from common import OUTPUT, configure_run, log_file_for, make_controller, no_shift, save_json
from evaluate import apply_run_switches, load_actor
from probe_critic import restore

HARD_N_MAX = 0.17
SINGLE_DELTAS = (-0.02, -0.01, -0.003, -0.001, -1e-4, 0.0, 1e-4, 1e-3, 3e-3, 1e-2, 2e-2)
HOLD_DELTAS = (-0.01, 0.01)
HOLD_STEPS = 10
SOURCE_DIRS = ("task1/onpolicy_pairs_v1", "task1/onpolicy_pairs_h002_v1")


def variants() -> list[tuple[str, float, int]]:
    """(name, delta, hold) -- hold = number of steps at mu(s)+delta; 0 means to the end."""
    out = [(f"single_{d:+.4f}", d, 1) for d in SINGLE_DELTAS]
    out.append(("single_+0.0000_repeat", 0.0, 1))
    out += [(f"hold{HOLD_STEPS}_{d:+.4f}", d, HOLD_STEPS) for d in HOLD_DELTAS]
    out += [(f"sustain_{d:+.4f}", d, 0) for d in HOLD_DELTAS]
    return out


def safe(row: dict) -> bool:
    return bool(row["end"] == "lap" and row["solver_failures"] == 0
                and row["max_abs_n"] is not None and row["max_abs_n"] <= HARD_N_MAX)


def make_sources(output: Path, n_control: int, seed: int) -> dict:
    if (output / "sources.json").exists():
        raise FileExistsError(output / "sources.json")
    raw = {}
    for d in SOURCE_DIRS:
        for f in sorted(glob.glob(str(OUTPUT / d / "raw" / "shard*of4.jsonl"))):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    raw.setdefault(r["source_id"], {})[r["h"]] = r
    cliff, control = [], []
    for sid, by_h in sorted(raw.items()):
        flags = []
        for r in by_h.values():
            lo, hi = r["cand"]["lo"], r["cand"]["hi"]
            flags.append(bool(lo.get("safe", False)) != bool(hi.get("safe", False)))
        both_safe = all(bool(r["cand"]["lo"].get("safe")) and bool(r["cand"]["hi"].get("safe"))
                        for r in by_h.values())
        if any(flags):
            cliff.append(sid)
        elif both_safe and len(by_h) == 2:
            control.append(sid)
    rng = np.random.default_rng(seed)
    control = sorted(rng.choice(control, size=min(n_control, len(control)), replace=False).tolist())
    summary = {
        "schema": "t1r2_cliff_diag_sources_v1",
        "rule": "cliff = safe(lo) != safe(hi) at h=.01 OR h=.02 in task1 on-policy pairs; "
                "control = both sides safe at both h, random subset",
        "seed": seed, "cliff": cliff, "control": control,
        "n_cliff": len(cliff), "n_control": len(control),
    }
    save_json(output / "sources.json", summary)
    return summary


def rollout(source: dict, delta: float, hold: int, controller, policy, gamma: float) -> dict:
    observation = np.asarray(source["obs"], dtype=np.float32)
    tensor_obs = torch.as_tensor(observation)[None]
    with torch.no_grad():
        centre = float(policy(tensor_obs, deterministic=True, only_param=True).param.reshape(-1)[0])
    mu = centre + delta
    with torch.no_grad(), no_shift(controller):
        context, action = controller(tensor_obs, torch.tensor([[mu]], dtype=torch.float32),
                                     ctx=copy.deepcopy(source["ctx"]))
    status0 = int(np.asarray(context.status).reshape(-1)[0])
    u0 = action.detach().cpu().numpy()[0].astype(float)
    if status0 != 0 or not np.isfinite(u0).all():
        return {"G": None, "steps": 0, "end": "first_solver_failure", "solver_failures": 1,
                "max_abs_n": None, "s_at_max_n": None, "u0": u0.tolist(), "centre": centre}
    env, _ = restore(observation, source["meta"])
    obs, reward, terminated, truncated, info = env.step(u0)
    total, discount, steps, failures = float(reward), 1.0, 1, 0
    max_abs_n = float(info["exp"]["max_abs_n_substep"])
    s_at_max = float(obs[0])
    while not (terminated or truncated):
        tensor_obs = torch.as_tensor(obs, dtype=torch.float32)[None]
        with torch.no_grad():
            if hold == 0 or steps < hold:
                context, action = controller(tensor_obs, torch.tensor([[mu]], dtype=torch.float32),
                                             ctx=context)
            else:
                result = policy(tensor_obs, context, deterministic=True)
                context, action = result.ctx, result.action
        status = int(np.asarray(context.status).reshape(-1)[0])
        control = action.detach().cpu().numpy()[0].astype(float)
        if status != 0 or not np.isfinite(control).all():
            failures += 1
            break
        obs, reward, terminated, truncated, info = env.step(control)
        discount *= gamma
        total += discount * float(reward)
        steps += 1
        step_n = float(info["exp"]["max_abs_n_substep"])
        if step_n > max_abs_n:
            max_abs_n, s_at_max = step_n, float(obs[0])
    if failures:
        end = "continuation_solver_failure"
    elif terminated:
        end = "lap"
    elif info.get("task", {}).get("violation", False):
        end = "off_track"
    else:
        end = "timeout"
    env.close()
    return {"G": total, "steps": steps, "end": end, "solver_failures": failures,
            "max_abs_n": max_abs_n, "s_at_max_n": s_at_max, "u0": u0.tolist(), "centre": centre}


def load_source_payload() -> dict:
    payload = torch.load(OUTPUT / SOURCE_DIRS[0] / "sources.pt", weights_only=False)
    return {s["source_id"]: s for s in payload["sources"]}, payload


def done_keys(output: Path) -> set[tuple[str, str]]:
    keys = set()
    for path in (output / "raw").glob("shard*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["source_id"], r["variant"]))
    return keys


def collect(output: Path, shard: str, gamma: float) -> None:
    sel = json.loads((output / "sources.json").read_text())
    by_id, payload = load_source_payload()
    run, step = Path(payload["run"]), int(payload["step"])
    cfg = json.loads((run / "run_config.json").read_text())
    apply_run_switches(cfg)
    policy, _, kwargs, _ = load_actor(run, step)
    controller = make_controller(**kwargs)
    index, count = (int(x) for x in shard.split("/"))
    todo = [(sid, kind) for kind in ("cliff", "control") for sid in sel[kind]]
    done = done_keys(output)
    (output / "raw").mkdir(parents=True, exist_ok=True)
    dest = output / "raw" / f"shard{index}of{count}.jsonl"
    for k, (sid, kind) in enumerate(todo):
        if k % count != index:
            continue
        for name, delta, hold in variants():
            if (sid, name) in done:
                continue
            res = rollout(by_id[sid], delta, hold, controller, policy, gamma)
            res.update(source_id=sid, kind=kind, variant=name, delta=delta, hold=hold)
            res["safe"] = safe(res)
            with dest.open("a") as fh:
                fh.write(json.dumps(res) + "\n")
        print(f"[{shard}] {k} {sid} {kind}", flush=True)


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - hw), float(c + hw)]


def aggregate(output: Path) -> dict:
    sel = json.loads((output / "sources.json").read_text())
    rows = {}
    for path in sorted((output / "raw").glob("shard*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r["source_id"], r["variant"])] = r
    names = [v[0] for v in variants()]
    states = {kind: [s for s in sel[kind] if all((s, n) in rows for n in names)]
              for kind in ("cliff", "control")}
    out = {"schema": "t1r2_cliff_diag_summary_v1", "complete_states":
           {k: len(v) for k, v in states.items()}, "expected_states":
           {k: len(sel[k]) for k in ("cliff", "control")}}

    def S(sid, name):
        return rows[(sid, name)]["safe"]

    # 1. determinism: delta=0 twice must be bitwise identical in G and max|n|.
    det = [rows[(s, "single_+0.0000")]["G"] == rows[(s, "single_+0.0000_repeat")]["G"]
           and rows[(s, "single_+0.0000")]["max_abs_n"] == rows[(s, "single_+0.0000_repeat")]["max_abs_n"]
           for k in states for s in states[k]]
    out["determinism_identical_fraction"] = float(np.mean(det)) if det else float("nan")

    # 2. per-scale direction labels on the single-step grid.
    scales = (1e-4, 1e-3, 3e-3, 1e-2, 2e-2)

    def label(s, h):
        lo, hi = S(s, f"single_{-h:+.4f}"), S(s, f"single_{h:+.4f}")
        if lo == hi:
            return 0
        return 1 if hi else -1
    per_kind = {}
    for kind, ids in states.items():
        info = {"n": len(ids)}
        for h in scales:
            labs = [label(s, h) for s in ids]
            info[f"cliff_fraction_h{h:g}"] = float(np.mean([l != 0 for l in labs])) if labs else float("nan")
            info[f"raise_safer_h{h:g}"] = int(sum(l > 0 for l in labs))
            info[f"lower_safer_h{h:g}"] = int(sum(l < 0 for l in labs))
        # label agreement between scales, on states where both are cliffs
        agree = {}
        for i, h1 in enumerate(scales):
            for h2 in scales[i + 1:]:
                both = [(label(s, h1), label(s, h2)) for s in ids
                        if label(s, h1) != 0 and label(s, h2) != 0]
                agree[f"{h1:g}_vs_{h2:g}"] = {"n": len(both),
                    "agreement": float(np.mean([a == b for a, b in both])) if both else float("nan")}
        info["label_agreement_between_scales"] = agree
        # number of safety switches along the ordered single-step delta grid
        grid = [f"single_{d:+.4f}" for d in SINGLE_DELTAS]
        switches = [int(sum(S(s, a) != S(s, b) for a, b in zip(grid, grid[1:]))) for s in ids]
        info["switch_count_hist"] = {str(k): switches.count(k) for k in sorted(set(switches))}
        info["monotone_fraction"] = float(np.mean([w <= 1 for w in switches])) if ids else float("nan")
        # chaos floor: does an imperceptible 1e-4 change flip safety relative to delta=0?
        tiny = [S(s, "single_-0.0001") != S(s, "single_+0.0000") or
                S(s, "single_+0.0001") != S(s, "single_+0.0000") for s in ids]
        info["flip_vs_zero_at_1e-4"] = float(np.mean(tiny)) if ids else float("nan")
        # distinct closed-loop outcome families (max|n| rounded to 0.1 mm)
        fam = {}
        for s in ids:
            for n in grid:
                m = rows[(s, n)]["max_abs_n"]
                key = "none" if m is None else f"{m:.4f}"
                fam[key] = fam.get(key, 0) + 1
        info["max_abs_n_families_top"] = dict(sorted(fam.items(), key=lambda kv: -kv[1])[:12])
        per_kind[kind] = info
    out["per_kind"] = per_kind

    # 3. systematic effect of the perturbation on P(unsafe), pooled over all complete states.
    pooled = states["cliff"] + states["control"]
    eff = {}
    for name, delta, hold in variants():
        k = int(sum(not S(s, name) for s in pooled))
        eff[name] = {"unsafe": k, "n": len(pooled), "p_unsafe": k / max(len(pooled), 1),
                     "wilson95": wilson(k, len(pooled))}
    out["p_unsafe_by_variant_pooled"] = eff

    def paired(a, b, ids):
        """McNemar-style discordant counts: a unsafe & b safe vs a safe & b unsafe."""
        ab = int(sum((not S(s, a)) and S(s, b) for s in ids))
        ba = int(sum(S(s, a) and (not S(s, b)) for s in ids))
        return {"plus_unsafe_minus_safe": ab, "plus_safe_minus_unsafe": ba,
                "discordant": ab + ba,
                "fraction_plus_worse": ab / (ab + ba) if ab + ba else float("nan"),
                "binom_ci95_plus_worse": wilson(ab, ab + ba)}
    out["direction_tests_pooled"] = {
        "single_0.01": paired("single_+0.0100", "single_-0.0100", pooled),
        "single_0.02": paired("single_+0.0200", "single_-0.0200", pooled),
        f"hold{HOLD_STEPS}_0.01": paired(f"hold{HOLD_STEPS}_+0.0100", f"hold{HOLD_STEPS}_-0.0100", pooled),
        "sustain_0.01": paired("sustain_+0.0100", "sustain_-0.0100", pooled),
    }
    # 4. does the single-step label predict the hold/sustain label (same state)?
    def lab2(s, plus, minus):
        a, b = S(s, plus), S(s, minus)
        return 0 if a == b else (1 if a else -1)
    pred = {}
    for tgt in (f"hold{HOLD_STEPS}", "sustain"):
        both = [(lab2(s, "single_+0.0100", "single_-0.0100"), lab2(s, f"{tgt}_+0.0100", f"{tgt}_-0.0100"))
                for s in pooled]
        both = [(a, b) for a, b in both if a != 0 and b != 0]
        pred[f"single_vs_{tgt}"] = {"n": len(both), "agreement":
                                    float(np.mean([a == b for a, b in both])) if both else float("nan")}
    out["single_label_predicts_longer_label"] = pred
    # 5. lap-time-like return effect on pairs where both sides are safe (smooth direction).
    smooth = {}
    for tag, plus, minus in (("single_0.01", "single_+0.0100", "single_-0.0100"),
                             (f"hold{HOLD_STEPS}_0.01", f"hold{HOLD_STEPS}_+0.0100", f"hold{HOLD_STEPS}_-0.0100"),
                             ("sustain_0.01", "sustain_+0.0100", "sustain_-0.0100")):
        d = [rows[(s, plus)]["G"] - rows[(s, minus)]["G"] for s in pooled if S(s, plus) and S(s, minus)]
        smooth[tag] = {"n": len(d), "fraction_raise_better": float(np.mean(np.array(d) > 0)) if d else float("nan"),
                       "median_dG": float(np.median(d)) if d else float("nan")}
    out["smooth_return_direction"] = smooth
    save_json(output / "summary.json", out)
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("sources", "collect", "aggregate"), required=True)
    p.add_argument("--output", default="task1_r2/d1_cliff_diag")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--n-control", type=int, default=60)
    p.add_argument("--seed", type=int, default=2201)
    p.add_argument("--gamma", type=float, default=.995)
    a = p.parse_args()
    output = OUTPUT / a.output
    output.mkdir(parents=True, exist_ok=True)
    configure_run(log_file=log_file_for(a.output))
    if a.stage == "sources":
        print(json.dumps(make_sources(output, a.n_control, a.seed), indent=1)[:2000])
    elif a.stage == "collect":
        collect(output, a.shard, a.gamma)
    else:
        aggregate(output)


if __name__ == "__main__":
    main()
