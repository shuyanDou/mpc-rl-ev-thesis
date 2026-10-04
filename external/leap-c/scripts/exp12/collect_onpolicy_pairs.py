"""Collect on-policy local-mu pairs from distinct Exp12 replay states.

Sources are states actually visited by the frozen anchor policy in a critic-only run. Candidate
actions are solved at mu(s)-h and mu(s)+h from the identical stored MPC context. Each candidate
then uses the checkpoint's deterministic policy to finish the episode. The split is by complete
source episode and is fixed before any candidate rollout.

Stages are resumable and shardable:
  python collect_onpolicy_pairs.py --stage sources
  python collect_onpolicy_pairs.py --stage collect --shard 0/4
  python collect_onpolicy_pairs.py --stage aggregate
"""
from __future__ import annotations

from pathlib import Path
import argparse
import copy
import json

import numpy as np
import torch

from common import OUTPUT, configure_run, log_file_for, make_controller, no_shift, save_json
from common import solver_residuals
from evaluate import apply_run_switches, load_actor
from probe_critic import restore


HARD_N_MAX = 0.17


def resolve_run(name: str) -> Path:
    path = Path(name)
    return path if path.is_dir() else OUTPUT / name


def weighted_sample(rows: list[tuple], count: int, rng: np.random.Generator) -> list[tuple]:
    if len(rows) <= count:
        return list(rows)
    weights = np.array([
        1.0 + 5.0 * float(row[7]["near_boundary"])
        + 3.0 * min(abs(float(row[7]["max_abs_n"])) / HARD_N_MAX, 1.0)
        for row in rows
    ])
    chosen = rng.choice(len(rows), size=count, replace=False, p=weights / weights.sum())
    return [rows[int(i)] for i in sorted(chosen)]


def make_sources(run: Path, step: int, output: Path, train_states: int,
                 holdout_states: int, seed: int) -> dict:
    destination = output / "sources.pt"
    summary_path = output / "sources_summary.json"
    if destination.is_file() or summary_path.is_file():
        raise FileExistsError(f"source artifact already exists under {output}")
    state = torch.load(run / "ckpts" / "last_buffer.ckpt", weights_only=False)
    entries = list(state["_extra_state"]["buffer"])
    eligible = [
        row for row in entries
        if int(float(row[7]["primary_status"])) == 0
        and int(float(row[7]["fallback_used"])) == 0
        and np.isfinite(np.asarray(row[0], dtype=float)).all()
    ]
    episodes = sorted({int(float(row[7]["episode_id"])) for row in eligible})
    holdout_episodes = {episode for index, episode in enumerate(episodes) if index % 5 == 0}
    train_pool = [row for row in eligible if int(float(row[7]["episode_id"])) not in holdout_episodes]
    holdout_pool = [row for row in eligible if int(float(row[7]["episode_id"])) in holdout_episodes]
    rng = np.random.default_rng(seed)
    train = weighted_sample(train_pool, train_states, rng)
    holdout = weighted_sample(holdout_pool, holdout_states, rng)
    sources = []
    for split, rows in (("train", train), ("holdout", holdout)):
        for row in rows:
            meta = row[7]
            sources.append({
                "source_id": f"e{int(float(meta['episode_id']))}_s{int(float(meta['step_id']))}",
                "split": split,
                "obs": np.asarray(row[0], dtype=np.float32),
                "ctx": row[6],
                "meta": {key: float(value) for key, value in meta.items()},
            })
    torch.save({
        "schema": "exp13_task1_onpolicy_sources_v1",
        "run": str(run), "step": step, "sources": sources,
    }, destination)
    summary = {
        "schema": "exp13_task1_onpolicy_sources_v1",
        "run": str(run), "step": step, "seed": seed,
        "eligible_replay_states": len(eligible),
        "eligible_episodes": len(episodes),
        "train_pool_states": len(train_pool),
        "holdout_pool_states": len(holdout_pool),
        "selected_train_states": len(train),
        "selected_holdout_states": len(holdout),
        "train_episodes": len({int(float(x[7]["episode_id"])) for x in train}),
        "holdout_episodes": len({int(float(x[7]["episode_id"])) for x in holdout}),
        "near_boundary_train": sum(bool(x[7]["near_boundary"]) for x in train),
        "near_boundary_holdout": sum(bool(x[7]["near_boundary"]) for x in holdout),
        "split_rule": "sorted complete episode index modulo 5; zero is holdout",
        "selection": "weighted without replacement; near-boundary and large-|n| states oversampled",
    }
    save_json(summary_path, summary)
    return summary


def safe(candidate: dict) -> bool:
    max_n = candidate.get("max_abs_n")
    return bool(
        candidate.get("end") == "lap"
        and candidate.get("status0") == 0
        and candidate.get("solver_failures") == 0
        and max_n is not None
        and np.isfinite(float(max_n))
        and float(max_n) <= HARD_N_MAX
    )


def candidate_return(source: dict, mu: float, first_controller, policy,
                     gamma: float) -> dict:
    observation = np.asarray(source["obs"], dtype=np.float32)
    tensor_obs = torch.as_tensor(observation)[None]
    with torch.no_grad(), no_shift(first_controller):
        context, action = first_controller(
            tensor_obs, torch.tensor([[mu]], dtype=torch.float32),
            ctx=copy.deepcopy(source["ctx"]))
    status0 = int(np.asarray(context.status).reshape(-1)[0])
    kkt = [float(x) for x in np.asarray(solver_residuals(first_controller)).reshape(-1)]
    u0 = action.detach().cpu().numpy()[0].astype(float)
    base = {"mu": mu, "u0": u0.tolist(), "status0": status0, "kkt0": kkt}
    if status0 != 0 or not np.isfinite(u0).all():
        return {**base, "G": None, "steps": 0, "end": "first_solver_failure",
                "solver_failures": 1, "max_abs_n": None, "continuation_mu_mean": None}

    env, restored_obs = restore(observation, source["meta"])
    obs, reward, terminated, truncated, info = env.step(u0)
    total = float(reward)
    discount = 1.0
    steps = 1
    failures = 0
    mus = []
    max_abs_n = float(info["exp"]["max_abs_n_substep"])
    while not (terminated or truncated):
        tensor_obs = torch.as_tensor(obs, dtype=torch.float32)[None]
        with torch.no_grad():
            result = policy(tensor_obs, context, deterministic=True)
        context, action = result.ctx, result.action
        status = int(np.asarray(context.status).reshape(-1)[0])
        control = action.detach().cpu().numpy()[0].astype(float)
        mus.append(float(result.param.reshape(-1)[0]))
        if status != 0 or not np.isfinite(control).all():
            failures += 1
            break
        obs, reward, terminated, truncated, info = env.step(control)
        discount *= gamma
        total += discount * float(reward)
        steps += 1
        max_abs_n = max(max_abs_n, float(info["exp"]["max_abs_n_substep"]))
    if failures:
        end = "continuation_solver_failure"
    elif terminated:
        end = "lap"
    elif info.get("task", {}).get("violation", False):
        end = "off_track"
    else:
        end = "timeout"
    env.close()
    result = {
        **base, "G": total, "steps": steps, "end": end,
        "solver_failures": failures, "max_abs_n": max_abs_n,
        "continuation_mu_mean": float(np.mean(mus)) if mus else None,
    }
    result["safe"] = safe(result)
    return result


def load_sources(output: Path) -> dict:
    payload = torch.load(output / "sources.pt", weights_only=False)
    if payload.get("schema") != "exp13_task1_onpolicy_sources_v1":
        raise RuntimeError("unsupported source schema")
    return payload


def completed(output: Path) -> set[str]:
    result = set()
    for path in (output / "raw").glob("shard*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                result.add(json.loads(line)["source_id"])
    return result


def collect(run: Path, step: int, output: Path, shard: str, h: float,
            gamma: float) -> dict:
    payload = load_sources(output)
    index, count = (int(x) for x in shard.split("/"))
    if not 0 <= index < count:
        raise ValueError("--shard must be i/n with 0 <= i < n")
    cfg = json.loads((run / "run_config.json").read_text())
    apply_run_switches(cfg)
    policy, _, kwargs, _ = load_actor(run, step)
    first_controller = make_controller(**kwargs)
    raw = output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    destination = raw / f"shard{index}of{count}.jsonl"
    done = completed(output)
    wrote = 0
    for source_index, source in enumerate(payload["sources"]):
        if source_index % count != index or source["source_id"] in done:
            continue
        obs = torch.as_tensor(source["obs"], dtype=torch.float32)[None]
        with torch.no_grad():
            center = float(policy(obs, deterministic=True, only_param=True).param.reshape(-1)[0])
        candidates = {
            "lo": candidate_return(source, center - h, first_controller, policy, gamma),
            "hi": candidate_return(source, center + h, first_controller, policy, gamma),
        }
        row = {
            "schema": "exp13_task1_onpolicy_raw_v1",
            "source_id": source["source_id"], "split": source["split"],
            "obs": np.asarray(source["obs"], dtype=np.float32).tolist(),
            "episode_id": int(source["meta"]["episode_id"]),
            "step_id": int(source["meta"]["step_id"]),
            "source_max_abs_n": source["meta"]["max_abs_n"],
            "source_near_boundary": bool(source["meta"]["near_boundary"]),
            "mu_center": center, "h": h, "gamma": gamma, "cand": candidates,
        }
        with destination.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        wrote += 1
        print(f"[{shard}] {source['source_id']} {wrote} "
              f"{candidates['lo']['end']}/{candidates['hi']['end']}", flush=True)
    return {"shard": shard, "new_sources": wrote, "destination": str(destination)}


def load_raw(output: Path) -> list[dict]:
    rows = {}
    for path in sorted((output / "raw").glob("shard*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            old = rows.get(row["source_id"])
            if old is not None and old != row:
                raise RuntimeError(f"conflicting duplicate {row['source_id']}")
            rows[row["source_id"]] = row
    return [rows[key] for key in sorted(rows)]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def aggregate(output: Path) -> dict:
    sources = load_sources(output)["sources"]
    raw = load_raw(output)
    expected = {x["source_id"] for x in sources}
    found = {x["source_id"] for x in raw}
    if expected != found:
        raise RuntimeError(f"raw coverage mismatch: missing={len(expected-found)} extra={len(found-expected)}")
    smooth = {"train": [], "holdout": []}
    cliff = {"train": [], "holdout": []}
    discarded = []
    for row in raw:
        lo, hi = row["cand"]["lo"], row["cand"]["hi"]
        common = {
            "source_state": row["source_id"], "source_episode": row["episode_id"],
            "source_step": row["step_id"], "split": row["split"], "obs": row["obs"],
            "mu_lo": lo["mu"], "mu_hi": hi["mu"], "u_lo": lo["u0"], "u_hi": hi["u0"],
            "h": row["h"], "weight": 1.0, "end_lo": lo["end"], "end_hi": hi["end"],
            "safe_lo": bool(lo.get("safe", False)), "safe_hi": bool(hi.get("safe", False)),
            "source_near_boundary": row["source_near_boundary"],
        }
        usable = (
            lo["G"] is not None and hi["G"] is not None
            and np.isfinite(np.asarray(lo["u0"], dtype=float)).all()
            and np.isfinite(np.asarray(hi["u0"], dtype=float)).all()
        )
        if usable and common["safe_lo"] != common["safe_hi"]:
            sign = 1.0 if common["safe_hi"] else -1.0
            cliff[row["split"]].append({
                "schema": "exp13_task1_onpolicy_cliff_v1", **common,
                "g_lo": 0.0, "g_hi": sign, "dG": sign,
            })
        elif usable and common["safe_lo"] and common["safe_hi"]:
            g_lo, g_hi = float(lo["G"]), float(hi["G"])
            smooth[row["split"]].append({
                "schema": "exp13_task1_onpolicy_smooth_v1", **common,
                "g_lo": g_lo, "g_hi": g_hi, "dG": g_hi - g_lo,
            })
        else:
            discarded.append({"source_state": row["source_id"], **common})
    for kind, splits in (("smooth", smooth), ("cliff", cliff)):
        for split, records in splits.items():
            write_jsonl(output / kind / f"{split}.jsonl", records)

    def describe(rows: list[dict]) -> dict:
        return {
            "records": len(rows),
            "source_states": len({x["source_state"] for x in rows}),
            "source_episodes": len({x["source_episode"] for x in rows}),
            "positive": sum(x["dG"] > 0 for x in rows),
            "negative": sum(x["dG"] < 0 for x in rows),
            "near_boundary_sources": sum(bool(x["source_near_boundary"]) for x in rows),
        }
    summary = {
        "schema": "exp13_task1_onpolicy_pairs_v1",
        "source_states": len(sources),
        "smooth_train": describe(smooth["train"]),
        "smooth_holdout": describe(smooth["holdout"]),
        "cliff_train": describe(cliff["train"]),
        "cliff_holdout": describe(cliff["holdout"]),
        "discarded": len(discarded),
        "split_overlap": sorted(
            {x["source_episode"] for x in smooth["train"] + cliff["train"]}
            & {x["source_episode"] for x in smooth["holdout"] + cliff["holdout"]}),
    }
    save_json(output / "summary.json", summary)
    write_jsonl(output / "discarded.jsonl", discarded)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="r1/step_e_pw10")
    parser.add_argument("--step", type=int, default=1000)
    parser.add_argument("--output", default="task1/onpolicy_pairs_v1")
    parser.add_argument("--stage", choices=("sources", "collect", "aggregate", "all"),
                        default="all")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--train-states", type=int, default=320)
    parser.add_argument("--holdout-states", type=int, default=80)
    parser.add_argument("--h", type=float, default=.01)
    parser.add_argument("--gamma", type=float, default=.995)
    parser.add_argument("--seed", type=int, default=1301)
    args = parser.parse_args()
    run, output = resolve_run(args.run), OUTPUT / args.output
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((run / "run_config.json").read_text())
    apply_run_switches(cfg)
    configure_run(log_file=log_file_for(args.output))
    if args.stage in ("sources", "all"):
        print(json.dumps(make_sources(
            run, args.step, output, args.train_states, args.holdout_states, args.seed), indent=2))
    if args.stage in ("collect", "all"):
        print(json.dumps(collect(
            run, args.step, output, args.shard, args.h, args.gamma), indent=2))
    if args.stage in ("aggregate", "all"):
        aggregate(output)


if __name__ == "__main__":
    main()
