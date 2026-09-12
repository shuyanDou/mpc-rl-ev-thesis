"""Aggregate the formal EV-DLC matrix, bootstrap paired effects, and plot core figures."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ev_tv_matplotlib")

import matplotlib.pyplot as plt
import numpy as np

from ev_tv.reference.dlc import DLCReference


NUMERIC_COLUMNS = {
    "timestamp",
    "score",
    "length",
    "inference_time",
    "evaluation_seed",
    "training_seed",
    "target_speed_mps",
    "steps",
    "completion_time_s",
    "return_sum",
    "lateral_rms_m",
    "lateral_max_m",
    "heading_rms_rad",
    "beta_max_rad",
    "beta_violation_fraction",
    "yaw_violation_fraction",
    "footprint_violation_fraction",
    "tyre_utilization_max",
    "tyre_utilization_mean",
    "requested_mz_rms_nm",
    "achieved_mz_rms_nm",
    "vehicle_yaw_moment_rms_nm",
    "allocation_saturation_fraction",
    "controller_time_mean_ms",
    "controller_time_p95_ms",
    "solver_failures",
}
BOOL_COLUMNS = {"tv_enabled", "success", "terminated", "truncated"}
REPORT_METRICS = (
    "success",
    "lateral_rms_m",
    "lateral_max_m",
    "beta_max_rad",
    "yaw_violation_fraction",
    "tyre_utilization_max",
    "controller_time_p95_ms",
)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in NUMERIC_COLUMNS:
            if key in row:
                row[key] = float(row[key])
        for key in BOOL_COLUMNS:
            if key in row:
                row[key] = row[key].lower() == "true"
    return rows


def bootstrap_mean(values, rng: np.random.Generator, samples: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    draws = rng.choice(values, size=(samples, values.size), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict], samples: int) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["tv_enabled"], row["plant_condition"])].append(row)
    output = []
    for index, (key, group) in enumerate(sorted(groups.items(), key=str)):
        result = {
            "method": key[0],
            "tv_enabled": key[1],
            "plant_condition": key[2],
            "episodes": len(group),
        }
        rng = np.random.default_rng(20260903 + index)
        for metric in REPORT_METRICS:
            values = [float(row[metric]) for row in group]
            mean, low, high = bootstrap_mean(values, rng, samples)
            label = "success_rate" if metric == "success" else metric
            result[f"{label}_mean"] = mean
            result[f"{label}_ci_low"] = low
            result[f"{label}_ci_high"] = high
        output.append(result)
    return output


def paired_effects(rows: list[dict], factor: str, samples: int) -> list[dict]:
    """Pair either TV-on/off or each mismatch condition against nominal."""
    if factor == "tv":
        identity = lambda r: (
            r["method"], r["plant_condition"], r["training_seed"], r["evaluation_seed"]
        )
        baseline = lambda r: not r["tv_enabled"]
        comparison_name = lambda r: "tv_on_minus_off"
        group_name = lambda r: (r["method"], r["plant_condition"])
    else:
        identity = lambda r: (
            r["method"], r["tv_enabled"], r["training_seed"], r["evaluation_seed"]
        )
        baseline = lambda r: r["plant_condition"] == "nominal"
        comparison_name = lambda r: r["plant_condition"]
        group_name = lambda r: (r["method"], r["tv_enabled"], r["plant_condition"])

    base_rows = {identity(row): row for row in rows if baseline(row)}
    differences = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if baseline(row):
            continue
        base = base_rows.get(identity(row))
        if base is None:
            continue
        group = group_name(row)
        for metric in REPORT_METRICS:
            differences[group][metric].append(float(row[metric]) - float(base[metric]))

    output = []
    for index, (group, metric_values) in enumerate(sorted(differences.items(), key=str)):
        if factor == "tv":
            result = {
                "method": group[0],
                "plant_condition": group[1],
                "comparison": "tv_on_minus_off",
            }
        else:
            result = {
                "method": group[0],
                "tv_enabled": group[1],
                "comparison": f"{group[2]}_minus_nominal",
            }
        rng = np.random.default_rng(20261000 + index)
        result["pairs"] = len(next(iter(metric_values.values())))
        for metric, values in metric_values.items():
            mean, low, high = bootstrap_mean(values, rng, samples)
            result[f"{metric}_mean_difference"] = mean
            result[f"{metric}_ci_low"] = low
            result[f"{metric}_ci_high"] = high
        output.append(result)
    return output


def plot_main(aggregates: list[dict], output: Path) -> None:
    nominal = [row for row in aggregates if row["plant_condition"] == "nominal"]
    if not nominal:
        return
    nominal.sort(key=lambda row: (row["method"], row["tv_enabled"]))
    labels = [f"{row['method']}\nTV {'on' if row['tv_enabled'] else 'off'}" for row in nominal]
    x = np.arange(len(labels))
    metrics = [
        ("success_rate_mean", "success rate"),
        ("lateral_rms_m_mean", "lateral RMS [m]"),
        ("beta_max_rad_mean", "max |sideslip| [rad]"),
        ("controller_time_p95_ms_mean", "controller p95 [ms]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, ylabel) in zip(axes.flat, metrics):
        values = [row[key] for row in nominal]
        ax.bar(x, values, color=["#7aa6c2" if row["tv_enabled"] else "#b8b8b8" for row in nominal])
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Nominal double-lane-change comparison")
    fig.tight_layout()
    fig.savefig(output / "main_comparison.png", dpi=200)
    plt.close(fig)


def plot_mismatch(effects: list[dict], output: Path) -> None:
    if not effects:
        return
    effects.sort(key=lambda row: (row["method"], row["tv_enabled"], row["comparison"]))
    labels = [
        f"{row['method']} TV {'on' if row['tv_enabled'] else 'off'}\n{row['comparison'].split('_minus')[0]}"
        for row in effects
    ]
    values = [row["lateral_rms_m_mean_difference"] for row in effects]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(9, 1.25 * len(labels)), 4.8))
    ax.axhline(0.0, color="k", lw=0.8)
    ax.bar(x, values, color="#c98f65")
    ax.set(ylabel=r"$\Delta$ lateral RMS [m]", title="Zero-shot mismatch degradation")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "mismatch_degradation.png", dpi=200)
    plt.close(fig)


def plot_trajectories(rows: list[dict], evaluation_root: Path, output: Path) -> None:
    candidates = [
        row
        for row in rows
        if row["plant_condition"] == "nominal" and int(row["evaluation_seed"]) == 0
    ]
    # One training seed per learned method; MPC already has a single fixed controller.
    chosen = {}
    for row in candidates:
        key = (row["method"], row["tv_enabled"])
        if key not in chosen or row["training_seed"] < chosen[key]["training_seed"]:
            chosen[key] = row
    if not chosen:
        return
    reference = DLCReference(target_speed=float(candidates[0]["target_speed_mps"]))
    x_ref = np.linspace(0.0, reference.length, 1000)
    y_ref = reference.sample(x_ref).y
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(
        x_ref,
        y_ref - reference.corridor_half_width,
        y_ref + reference.corridor_half_width,
        color="0.92",
        label="allowed corridor",
    )
    ax.plot(x_ref, y_ref, "k--", lw=1.2, label="reference")
    for (method, tv_enabled), row in sorted(chosen.items(), key=str):
        tv = "on" if tv_enabled else "off"
        uid = (
            f"{method}_tv_{tv}_nominal_train_{int(row['training_seed'])}_"
            f"eval_{int(row['evaluation_seed'])}.npz"
        )
        path = evaluation_root / "trajectories" / uid
        if not path.exists():
            continue
        states = np.load(path)["states"]
        ax.plot(states[:, 0], states[:, 1], label=f"{method}, TV {tv}")
    ax.set(xlabel="X [m]", ylabel="Y [m]", title="Representative nominal DLC trajectories")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "dlc_trajectories.png", dpi=200)
    plt.close(fig)


def plot_training_curves(training_root: Path, output: Path) -> None:
    curves = []
    for path in training_root.glob("*/tv_*/seed_*/stage_*/val_log.csv"):
        rows = read_rows(path)
        if not rows:
            continue
        parts = path.parts
        method = parts[-5]
        tv = parts[-4].removeprefix("tv_")
        seed = parts[-3].removeprefix("seed_")
        stage = parts[-2]
        curves.append((method, tv, seed, stage, rows))
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method, tv, seed, stage, rows in curves:
        label = f"{method} TV {tv}, seed {seed}, {stage}"
        axes[0].plot([row["timestamp"] for row in rows], [row["score"] for row in rows], label=label)
        axes[1].plot([row["timestamp"] for row in rows], [row["success"] for row in rows], label=label)
    axes[0].set(xlabel="stage step", ylabel="validation return")
    axes[1].set(xlabel="stage step", ylabel="validation success rate", ylim=(-0.05, 1.05))
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-root", type=Path, default=Path("output/exp12_ev_dlc_evaluate")
    )
    parser.add_argument(
        "--training-root", type=Path, default=Path("output/exp11_ev_dlc_sac")
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("output/exp13_ev_dlc_analyze"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("use at least 100 bootstrap samples")
    output = args.output or args.evaluation_root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.evaluation_root / "episodes.csv")
    aggregates = aggregate(rows, args.bootstrap_samples)
    tv_effects = paired_effects(rows, "tv", args.bootstrap_samples)
    mismatch_effects = paired_effects(rows, "mismatch", args.bootstrap_samples)
    write_csv(output / "main_results.csv", aggregates)
    write_csv(output / "paired_tv_effects.csv", tv_effects)
    write_csv(output / "mismatch_degradation.csv", mismatch_effects)
    plot_main(aggregates, output)
    plot_mismatch(mismatch_effects, output)
    plot_trajectories(rows, args.evaluation_root, output)
    plot_training_curves(args.training_root, output)
    print(f"analysis written to {output}")


if __name__ == "__main__":
    main()
