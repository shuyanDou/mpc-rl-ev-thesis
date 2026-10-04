"""Export discontinuous safety-cliff pairs from Exp12's audited raw candidate rollouts.

The original smooth-pair export correctly removed completion, boundary and solver-status
changes before fitting a slope. Those removed comparisons still contain ordinal information:
when exactly one candidate safely completes, the critic should rank its first action above the
unsafe candidate. This script exports that information with a unit-sign target for rank loss.

Train/holdout membership follows the source-episode split fixed before the raw rollouts. No
rollout is repeated and no holdout source state enters the training file.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np


HARD_N_MAX = 0.17


def load_raw(source: Path) -> list[dict]:
    rows: dict[str, dict] = {}
    for path in sorted((source / "raw").glob("raw_shard*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            old = rows.get(row["source_id"])
            if old is not None and old != row:
                raise RuntimeError(f"conflicting duplicate source {row['source_id']}")
            rows[row["source_id"]] = row
    return [rows[key] for key in sorted(rows)]


def first_action_usable(candidate: dict) -> bool:
    action = np.asarray(candidate.get("u0"), dtype=float)
    return action.size > 0 and bool(np.isfinite(action).all())


def safely_completed(candidate: dict) -> bool:
    max_n = candidate.get("max_abs_n")
    return bool(
        candidate.get("end") == "lap"
        and int(candidate.get("status0", 1)) == 0
        and int(candidate.get("solver_failures", 1)) == 0
        and max_n is not None
        and np.isfinite(float(max_n))
        and float(max_n) <= HARD_N_MAX
    )


def candidate_pairs(row: dict, adjacent_only: bool) -> list[dict]:
    candidates = sorted((float(mu), cand) for mu, cand in row["cand"].items())
    indices = ((i, i + 1) for i in range(len(candidates) - 1)) if adjacent_only else (
        (i, j) for i in range(len(candidates)) for j in range(i + 1, len(candidates)))
    records = []
    for i, j in indices:
        (mu_lo, lo), (mu_hi, hi) = candidates[i], candidates[j]
        safe_lo, safe_hi = safely_completed(lo), safely_completed(hi)
        if safe_lo == safe_hi or not first_action_usable(lo) or not first_action_usable(hi):
            continue
        sign = 1.0 if safe_hi else -1.0
        records.append({
            "schema": "exp13_task1_cliff_pair_v1",
            "source_state": row["source_id"],
            "source_episode": row["source_episode"],
            "split": row["split"],
            "phase": row["phase"],
            "selection": row["selection"],
            "obs": row["obs"],
            "mu_lo": mu_lo,
            "mu_hi": mu_hi,
            "u_lo": lo["u0"],
            "u_hi": hi["u0"],
            "g_lo": 0.0,
            "g_hi": sign,
            "dG": sign,
            "weight": 1.0,
            "safe_lo": safe_lo,
            "safe_hi": safe_hi,
            "end_lo": lo.get("end"),
            "end_hi": hi.get("end"),
            "status0_lo": int(lo.get("status0", -1)),
            "status0_hi": int(hi.get("status0", -1)),
            "solver_failures_lo": int(lo.get("solver_failures", -1)),
            "solver_failures_hi": int(hi.get("solver_failures", -1)),
            "max_abs_n_lo": lo.get("max_abs_n"),
            "max_abs_n_hi": hi.get("max_abs_n"),
            "adjacent": j == i + 1,
        })
    return records


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(rows: list[dict]) -> dict:
    return {
        "records": len(rows),
        "source_states": len({x["source_state"] for x in rows}),
        "source_episodes": len({x["source_episode"] for x in rows}),
        "safe_higher": sum(bool(x["safe_hi"]) for x in rows),
        "safe_lower": sum(bool(x["safe_lo"]) for x in rows),
        "adjacent": sum(bool(x["adjacent"]) for x in rows),
        "off_track_involved": sum("off_track" in (x["end_lo"], x["end_hi"]) for x in rows),
        "solver_failure_involved": sum(
            x["solver_failures_lo"] > 0 or x["solver_failures_hi"] > 0
            or x["status0_lo"] != 0 or x["status0_hi"] != 0 for x in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="output/exp12/r1/pair_formal_v2")
    parser.add_argument("--output", default="output/exp12/task1/cliff_pairs_v1")
    parser.add_argument("--adjacent-only", action="store_true")
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    records = [record for row in load_raw(source)
               for record in candidate_pairs(row, args.adjacent_only)]
    train = [x for x in records if x["split"] == "train"]
    holdout = [x for x in records if x["split"] == "holdout"]
    if {x["source_episode"] for x in train} & {x["source_episode"] for x in holdout}:
        raise RuntimeError("source-episode leakage between train and holdout")
    write_jsonl(output / "train.jsonl", train)
    write_jsonl(output / "holdout.jsonl", holdout)
    summary = {
        "schema": "exp13_task1_cliff_pair_v1",
        "source": str(source),
        "selection": "exactly one candidate safely completes under the 0.17 m hard bound",
        "target": "+1 iff the higher-mu candidate is safe; -1 iff the lower-mu candidate is safe",
        "magnitude_semantics": "ordinal only; use rank loss, never slope regression",
        "adjacent_only": bool(args.adjacent_only),
        "split": "inherited source-episode split",
        "train": describe(train),
        "holdout": describe(holdout),
    }
    for name in ("train.jsonl", "holdout.jsonl"):
        summary[f"{name}_sha256"] = sha256(output / name)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
