"""Merge the legacy audited pairs with the new on-policy task-1 pairs.

Every provenance identifier is namespaced before merging. The legacy smooth holdout is restricted
to h=0.01, and the legacy cliff input is the adjacent-only export, so repeated combinations from
one source state cannot dominate the cliff metric.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json


def read(path: Path, namespace: str, h: float | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if h is not None:
        rows = [row for row in rows if abs(float(row.get("h", -1)) - h) < 1e-12]
    for row in rows:
        row["source_state"] = f"{namespace}:{row['source_state']}"
        episode = row.get("source_episode", row["source_state"])
        row["source_episode"] = f"{namespace}:{episode}"
        row["merge_source"] = namespace
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def describe(rows: list[dict]) -> dict:
    return {
        "records": len(rows),
        "source_states": len({row["source_state"] for row in rows}),
        "source_episodes": len({row["source_episode"] for row in rows}),
        "positive": sum(float(row["dG"]) > 0 for row in rows),
        "negative": sum(float(row["dG"]) < 0 for row in rows),
        "sha256": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output/exp12/task1/combined_pairs_v1")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    legacy_smooth = Path("output/exp12/r1/pair_formal_v2")
    onpolicy = Path("output/exp12/task1/onpolicy_pairs_v1")
    onpolicy_h2 = Path("output/exp12/task1/onpolicy_pairs_h002_v1")
    legacy_cliff = Path("output/exp12/task1/cliff_pairs_adjacent_v1")
    data = {
        "smooth_train": (
            read(legacy_smooth / "train.jsonl", "legacy_smooth")
            + read(onpolicy / "smooth/train.jsonl", "onpolicy_smooth")
            + read(onpolicy_h2 / "smooth/train.jsonl", "onpolicy_smooth")
        ),
        "smooth_holdout": (
            read(legacy_smooth / "holdout.jsonl", "legacy_smooth", h=.01)
            + read(onpolicy / "smooth/holdout.jsonl", "onpolicy_smooth")
            + read(onpolicy_h2 / "smooth/holdout.jsonl", "onpolicy_smooth")
        ),
        "cliff_train": (
            read(legacy_cliff / "train.jsonl", "legacy_cliff")
            + read(onpolicy / "cliff/train.jsonl", "onpolicy_cliff")
            + read(onpolicy_h2 / "cliff/train.jsonl", "onpolicy_cliff")
        ),
        "cliff_holdout": (
            read(legacy_cliff / "holdout.jsonl", "legacy_cliff")
            + read(onpolicy / "cliff/holdout.jsonl", "onpolicy_cliff")
            + read(onpolicy_h2 / "cliff/holdout.jsonl", "onpolicy_cliff")
        ),
    }
    paths = {}
    for name, rows in data.items():
        kind, split = name.split("_")
        path = output / kind / f"{split}.jsonl"
        write(path, rows)
        paths[name] = path

    train_episodes = {
        row["source_episode"] for row in data["smooth_train"] + data["cliff_train"]}
    holdout_episodes = {
        row["source_episode"] for row in data["smooth_holdout"] + data["cliff_holdout"]}
    overlap = sorted(train_episodes & holdout_episodes)
    if overlap:
        raise RuntimeError(f"train/holdout source episode overlap: {overlap}")
    summary = {
        "schema": "exp13_task1_combined_pairs_v1",
        "rules": {
            "legacy_smooth_holdout_h": .01,
            "legacy_cliff": "adjacent-only",
            "identifiers": "namespaced by source dataset",
        },
        "split_overlap": overlap,
    }
    for name, rows in data.items():
        item = describe(rows)
        item["sha256"] = hashlib.sha256(paths[name].read_bytes()).hexdigest()
        summary[name] = item
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
