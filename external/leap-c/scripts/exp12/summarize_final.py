"""Build the authoritative Exp12 D--G result summary from recorded artifacts only."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "exp12"


def load(rel: str):
    return json.loads((OUT / rel).read_text())


def rows(rel: str):
    with (OUT / rel).open(newline="") as f:
        return list(csv.DictReader(f))


def sha256(rel: str) -> str:
    h = hashlib.sha256()
    with (OUT / rel).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_bool(x: str) -> bool:
    return x == "True"


def nominal(csv_rows):
    return sorted((r for r in csv_rows if r["scales"] == "[1.0, 1.0, 1.0]"),
                  key=lambda r: int(r["seed"]))


def compact_lap(r):
    lap = r["lap_time_interp_s"]
    return dict(seed=int(r["seed"]), lap_time_s=float(lap) if lap else None,
                hard_safe=as_bool(r["is_acceptable_hard_max"]),
                completion=as_bool(r["completion"]), solver_failures=int(r["solver_failures"]),
                fallbacks=int(r["fallback_count"]), max_abs_n=float(r["max_abs_n"]),
                mu=float(r["mu"]), mu_std=float(r["mu_std"]))


def main():
    dataset = load("r1/pair_formal_v2/summary.json")
    critic = load("step_e/critic_only_summary.json")
    scalar = load("r1/phase1/scalar_qp_benchmark.json")
    pre_fd = load("r1/step_e_pw10/audit_actor_chain_1000_muactor/verdict.json")
    post_fd = load("r1/step_f_qonly_lr3e4/audit_actor_chain_300_muactor/verdict.json")
    selected = load("r1/step_f_qonly_lr3e4/validation_300.json")
    rejected = load("r1/step_f_qonly_lr3e4/validation_400.json")
    low_lr = load("r1/step_f_qonly_lr1e5/validation_500.json")
    scan_summary = load("r1/baseline_fixed_mu_extended/summary.json")
    scan_rows = load("r1/baseline_fixed_mu_extended/results.json")
    learned_eval = load("r1/step_f_qonly_lr3e4/eval_300/summary.json")
    fixed_eval = load("r1/eval_fixed_mu1169_heldout/summary.json")
    same_eval = load("r1/eval_fixed_mu141094_same_mean/summary.json")
    probe = load("r1/step_f_qonly_lr3e4/probe_critic_300_online_posttrain_return.json")

    actor_nom = nominal(rows("r1/step_f_qonly_lr3e4/eval_300/laps.csv"))
    fixed_nom = nominal(rows("r1/eval_fixed_mu1169_heldout/laps.csv"))
    same_nom = nominal(rows("r1/eval_fixed_mu141094_same_mean/laps.csv"))
    assert [r["seed"] for r in actor_nom] == [r["seed"] for r in fixed_nom] == [r["seed"] for r in same_nom]
    paired = []
    for learned, fixed, same in zip(actor_nom, fixed_nom, same_nom):
        a, b, c = compact_lap(learned), compact_lap(fixed), compact_lap(same)
        paired.append(dict(seed=a["seed"], learned=a, fixed_baseline=b, fixed_same_mean=c,
                           baseline_minus_learned_s=(b["lap_time_s"] - a["lap_time_s"])
                           if b["lap_time_s"] and a["lap_time_s"] else None))
    deltas = np.array([p["baseline_minus_learned_s"] for p in paired], dtype=float)

    best_fixed = min((r for r in scan_rows if r["is_acceptable_hard_max"]),
                     key=lambda r: r["lap_time_interp_s"])
    assert abs(best_fixed["mu"] - scan_summary["best_safe_fixed_mu"]) < 1e-12
    assert abs(best_fixed["lap_time_interp_s"] - scan_summary["best_safe_lap_time_s"]) < 1e-12
    gain = float(best_fixed["lap_time_interp_s"] - selected["lap_time_interp_s"])

    mc_rows = probe["monte_carlo"]["rows"]
    resolved = [r for r in mc_rows if not r["flat_local"]]
    # Diagnostic only: the return distribution has a clean gap (continuous |dG| <= .0223,
    # branch/termination jumps |dG| >= 5.5).  This post-hoc split is not a release gate.
    continuous = [r for r in resolved if abs(r["dG_local"]) <= 1.0]
    jumps = [r for r in resolved if abs(r["dG_local"]) > 1.0]

    grad_rows = rows("r1/step_f_qonly_lr3e4/gradient_log.csv")
    before_300 = [r for r in grad_rows if float(r["timestamp"]) <= 300]
    actor_updates = max(float(r["actor_updates"]) for r in before_300)
    q_grad = [float(r["actor_q_grad_norm"]) for r in before_300
              if math.isfinite(float(r["actor_q_grad_norm"]))]

    # Release assertions: this script is also the final, artifact-only audit. A
    # stale or partially overwritten run must fail instead of producing a
    # plausible-looking summary.
    assert all(v["passed"] for v in scalar.values())
    assert pre_fd["release_gate_passed"] and post_fd["release_gate_passed"]
    assert critic["controls"]["same_init_path"]
    assert critic["controls"]["same_actor_checkpoint"]
    assert critic["controls"]["same_alpha_checkpoint"]
    assert critic["controls"]["same_executed_replay_semantics"]
    assert critic["decision"]["selected_pair_weight"] == "10"
    assert selected["is_acceptable_hard_max"] and selected["completion"]
    assert not selected["timeout"] and not selected["violation"]
    assert selected["solver_failures"] == selected["fallback_count"] == 0
    assert selected["max_abs_n"] <= 0.17
    assert selected["pair_holdout"]["sign_agreement_min"] >= 0.8
    assert rejected["solver_failures"] > 0 or rejected["fallback_count"] > 0
    assert gain > 0.0
    assert len(paired) == 3 and np.all(deltas > 0.0)
    assert all(p["learned"]["hard_safe"] and p["fixed_baseline"]["hard_safe"]
               for p in paired)

    summary = {
        "status": "exp12_nominal_objective_met_robustness_not_met",
        "acceptance_semantics": {
            "primary": "all plant substeps max|n| <= 0.17 m, completion, no timeout, no solver failure, no fallback",
            "report_only": ["0.12 m nominal-band usage", "plant lateral acceleration |a_lat| > 4 m/s^2"],
        },
        "step_d_pair_dataset": dataset,
        "step_e_critic_only": critic,
        "gradient_validation": {
            "scalar_qp_all_passed": all(v["passed"] for v in scalar.values()),
            "pre_actor": pre_fd,
            "post_actor": post_fd,
            "interpretation": "factor_product_matches_chain is relative max error for -dQ/du dot du/dmu versus autograd dL_Q/dmu",
        },
        "step_f_training": {
            "selected_run": "r1/step_f_qonly_lr3e4",
            "selected_step": 300,
            "selected_pi_sha256": sha256("r1/step_f_qonly_lr3e4/ckpts/300_pi.ckpt"),
            "actor_updates_by_selection": actor_updates,
            "mean_logged_actor_q_grad_norm": float(np.mean(q_grad)),
            "selected_validation": selected,
            "rejected_step_400": rejected,
            "low_lr_negative_control_step_500": low_lr,
            "selection_rule": "fastest hard-max acceptable saved checkpoint; step 400 rejected for solver failure/fallback",
            "controlled_stop": "run stopped after validation/checkpoint 400 when actor saturated near upper bound",
        },
        "step_g_static_baseline": {
            "scan_points": len(scan_rows),
            "mu_range": [min(r["mu"] for r in scan_rows), max(r["mu"] for r in scan_rows)],
            "best_safe_fixed": best_fixed,
            "scan_summary": scan_summary,
            "learned_gain_s": gain,
            "learned_gain_percent": 100.0 * gain / best_fixed["lap_time_interp_s"],
        },
        "nominal_paired_initial_conditions": {
            "pairs": paired,
            "learned_faster_count": int((deltas > 0).sum()),
            "both_hard_safe_count": sum(p["learned"]["hard_safe"] and p["fixed_baseline"]["hard_safe"] for p in paired),
            "mean_baseline_minus_learned_s": float(deltas.mean()),
            "sample_std_s": float(deltas.std(ddof=1)),
            "inferential_claim": "none; n=3 is reported as paired deterministic evidence, not a confidence claim",
        },
        "same_mean_fixed_counterfactual": {
            "fixed_mu": selected["mu"],
            "nominal_pairs": [compact_lap(r) for r in same_nom],
            "learned_hard_safe_count": sum(as_bool(r["is_acceptable_hard_max"]) for r in actor_nom),
            "fixed_same_mean_hard_safe_count": sum(as_bool(r["is_acceptable_hard_max"]) for r in same_nom),
            "meaning": "state dependence, not merely the mean mu increase, is required for repeatable nominal safety",
        },
        "posttrain_true_return_probe": {
            "raw_local": probe["monte_carlo"]["local"],
            "resolved_states": len(resolved),
            "posthoc_continuous_threshold_abs_dG": 1.0,
            "continuous_resolved_states": len(continuous),
            "continuous_sign_agreement": float(np.mean([r["agree_local"] for r in continuous])) if continuous else None,
            "jump_states": len(jumps),
            "warning": "exploratory only: termination/completion branch jumps are not local derivatives and dominate raw correlation",
        },
        "heldout_perturbation_test": {
            "learned": learned_eval,
            "fixed_baseline": fixed_eval,
            "fixed_same_mean": same_eval,
            "conclusion": "nominal speed objective met; learned policy is less robust than fixed baseline on this 15-lap perturbation set",
        },
        "claim_limits": [
            "a_lat is report-only in Exp12 and is violated by the selected policy; no grip-safe claim",
            "the current plant is the simplified six-state model, not a high-fidelity Pacejka truth plant",
            "robustness superiority over fixed MPCC or model-free RL is not demonstrated and remains planned work",
        ],
    }
    dest = OUT / "step_g" / "final_summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps({
        "status": summary["status"],
        "fixed_lap_s": best_fixed["lap_time_interp_s"],
        "learned_lap_s": selected["lap_time_interp_s"],
        "gain_ms": 1000 * gain,
        "gain_percent": summary["step_g_static_baseline"]["learned_gain_percent"],
        "nominal_pairs_faster": summary["nominal_paired_initial_conditions"]["learned_faster_count"],
        "post_fd_pass": post_fd["release_gate_passed"],
        "artifact_release_assertions_passed": True,
        "perturbation_acceptable_rate_learned": learned_eval["acceptable_rate"],
        "perturbation_acceptable_rate_fixed": fixed_eval["acceptable_rate"],
    }, indent=2))
    print("->", dest)


if __name__ == "__main__":
    main()
