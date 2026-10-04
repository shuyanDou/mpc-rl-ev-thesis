"""Summarise Exp12 Step E's controlled critic-only pair-weight ablation.

The three branches start from the same stage-A checkpoint, keep actor/alpha frozen, and
change only the weight on the same static pair dataset.  This script records checkpoint
hashes, semantic replay equality, held-out directional metrics, and late-window Bellman
statistics in one machine-readable artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output" / "exp12"
DEFAULT_RUNS = {"0": "r1/step_e_pw0", "3": "r1/step_e_pw3", "10": "r1/step_e_pw10"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_float(value: str | float | int | None) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def checkpoint_files(run: Path, step: int) -> dict[str, str]:
    out = {}
    for key in ("pi", "q", "q_target", "log_alpha", "optimizers", "trainer_state"):
        p = run / "ckpts" / f"{step}_{key}.ckpt"
        if p.is_file():
            out[key] = sha256(p)
    p = run / "ckpts" / "last_buffer.ckpt"
    if p.is_file():
        out["buffer_file"] = sha256(p)
    return out


def update_digest(h: Any, value: Any) -> None:
    """Stable digest for executed-transition fields (the opaque acados ctx is excluded)."""
    if torch.is_tensor(value):
        a = value.detach().cpu().numpy()
        h.update(b"tensor:" + str(a.dtype).encode() + repr(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    elif isinstance(value, np.ndarray):
        h.update(b"array:" + str(value.dtype).encode() + repr(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, dict):
        h.update(b"dict{")
        for key in sorted(value):
            h.update(str(key).encode())
            update_digest(h, value[key])
        h.update(b"}")
    elif isinstance(value, (tuple, list)):
        h.update(("tuple" if isinstance(value, tuple) else "list").encode())
        for item in value:
            update_digest(h, item)
    elif isinstance(value, float):
        h.update(np.asarray([value], dtype=np.float64).tobytes())
    else:
        h.update(repr(value).encode())


def replay_semantic(run: Path) -> dict[str, Any]:
    state = torch.load(run / "ckpts" / "last_buffer.ckpt", weights_only=False)
    extra = state["_extra_state"]
    buffer = list(extra["buffer"])
    digest = hashlib.sha256()
    episode_steps: list[tuple[int, int]] = []
    for transition in buffer:
        # (obs, executed_action, reward, obs_prime, done, kind, opaque_ctx, meta)
        for index in (0, 1, 2, 3, 4, 5, 7):
            update_digest(digest, transition[index])
        meta = transition[7]
        episode_steps.append((int(meta["episode_id"]), int(meta["step_id"])))
    return {
        "transitions": len(buffer),
        "executed_transition_sha256": digest.hexdigest(),
        "first_episode_step": list(episode_steps[0]) if episode_steps else None,
        "last_episode_step": list(episode_steps[-1]) if episode_steps else None,
    }


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def loss_window(run: Path, checkpoint: int, width: int = 100) -> dict[str, Any]:
    rows = read_rows(run / "loss_log.csv")
    selected = [r for r in rows if checkpoint - width <= float(r["timestamp"]) <= checkpoint]
    fields = ("td_loss", "q", "q_target", "pair_loss", "pair_sign_agreement",
              "critic_kept_fraction", "next_solver_failure_fraction", "actor_updates",
              "alpha_updates")
    means: dict[str, float | None] = {}
    for field in fields:
        values = [x for r in selected if (x := finite_float(r.get(field))) is not None]
        means[field] = float(np.mean(values)) if values else None
    means["rows"] = len(selected)
    means["timestamp_min"] = min((float(r["timestamp"]) for r in selected), default=None)
    means["timestamp_max"] = max((float(r["timestamp"]) for r in selected), default=None)
    return means


def validation(run: Path, step: int) -> dict[str, Any]:
    data = json.loads((run / f"validation_{step}.json").read_text())
    pair = data["pair_holdout"]
    return {
        "lap_time_s": data["lap_time_interp_s"],
        "hard_safe": bool(data["is_acceptable_hard_max"]),
        "completion": bool(data["completion"]),
        "max_abs_n": data["max_abs_n"],
        "solver_failures": data["solver_failures"],
        "fallback_count": data["fallback_count"],
        "pair_holdout": pair,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="step_e/critic_only_summary.json")
    parser.add_argument("--checkpoint", type=int, default=1000)
    args = parser.parse_args()

    runs = {weight: OUTPUT / name for weight, name in DEFAULT_RUNS.items()}
    summary: dict[str, Any] = {
        "purpose": "critic-only ablation of same-state directional pair supervision",
        "controlled_stop": {
            "planned_steps": 3000,
            "retained_checkpoint": args.checkpoint,
            "reason": "all three branches reached the predeclared critic release checkpoint; stopped before actor release",
            "timing_json_expected": False,
        },
        "release_gate": {
            "minimum": {"sign_agreement_min": 0.70, "each_head_sign_agreement": 0.65,
                        "pred_min_mean_positive": True},
            "preferred": {"sign_agreement_min": 0.80},
        },
        "runs": {},
    }
    semantic_hashes = []
    actor_hashes = []
    alpha_hashes = []
    pair_hashes = []
    init_paths = []
    for weight, run in runs.items():
        cfg = json.loads((run / "run_config.json").read_text())
        ckpt = checkpoint_files(run, args.checkpoint)
        replay = replay_semantic(run)
        vals = {str(step): validation(run, step) for step in (0, 500, args.checkpoint)}
        pair = vals[str(args.checkpoint)]["pair_holdout"]
        minimum = (
            pair["sign_agreement_min"] >= 0.70
            and pair["sign_agreement_q1"] >= 0.65
            and pair["sign_agreement_q2"] >= 0.65
            and pair["pred_min_mean"] > 0
            and vals[str(args.checkpoint)]["hard_safe"]
            and vals[str(args.checkpoint)]["solver_failures"] == 0
            and vals[str(args.checkpoint)]["fallback_count"] == 0
        )
        preferred = minimum and pair["sign_agreement_min"] >= 0.80
        run_item = {
            "path": str(run),
            "pair_weight": cfg["pair_supervision"]["weight"],
            "pair_train": cfg["pair_supervision"]["train"],
            "pair_holdout_config": cfg["pair_supervision"]["holdout"],
            "init_from": cfg["init_from"],
            "freeze_actor": cfg["freeze_actor"],
            "actor_start_step": cfg["actor_start_step"],
            "checkpoint_sha256": ckpt,
            "replay_semantic": replay,
            "validations": vals,
            "loss_window_last_100": loss_window(run, args.checkpoint),
            "passes_minimum_gate": bool(minimum),
            "passes_preferred_gate": bool(preferred),
        }
        summary["runs"][weight] = run_item
        semantic_hashes.append(replay["executed_transition_sha256"])
        actor_hashes.append(ckpt["pi"])
        alpha_hashes.append(ckpt["log_alpha"])
        if cfg["pair_supervision"]["train"]:
            pair_hashes.append(cfg["pair_supervision"]["train"]["sha256"])
        init_paths.append(cfg["init_from"]["path"])

    summary["controls"] = {
        "same_init_path": len(set(init_paths)) == 1,
        "same_actor_checkpoint": len(set(actor_hashes)) == 1,
        "same_alpha_checkpoint": len(set(alpha_hashes)) == 1,
        "same_executed_replay_semantics": len(set(semantic_hashes)) == 1,
        "same_pair_training_file_where_enabled": len(set(pair_hashes)) <= 1,
        "note": "Raw buffer checkpoint hashes may differ because opaque MPC contexts are pickled; the semantic digest covers obs/action/reward/next_obs/done/kind/meta for every transition.",
    }
    eligible = [w for w, item in summary["runs"].items() if item["passes_minimum_gate"]]
    preferred = [w for w, item in summary["runs"].items() if item["passes_preferred_gate"]]
    summary["decision"] = {
        "minimum_gate_passes": eligible,
        "preferred_gate_passes": preferred,
        "selected_pair_weight": "10" if "10" in preferred else (eligible[-1] if eligible else None),
        "actor_must_remain_frozen_until_full_chain_fd_gate": True,
    }
    dest = OUTPUT / args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["controls"], indent=2))
    print(json.dumps(summary["decision"], indent=2))
    print("->", dest)


if __name__ == "__main__":
    main()
