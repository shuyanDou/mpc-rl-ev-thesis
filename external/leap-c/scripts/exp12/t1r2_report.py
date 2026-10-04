"""Task-1 round 2: fixed-mu Pareto frontier vs state-dependent oracles and learned policies.

A point is (acceptable rate, mean acceptable lap time). Fixed mu q dominates candidate c if
rate_q >= rate_c and lap_q <= lap_c with at least one strict. A candidate is "outside the
frontier" when no fixed mu dominates it. Laps of a point with zero acceptable laps are None
and such a point can only dominate nothing.

  python t1r2_report.py [--eval task1_r2/runA,task1_r2/runC] [--d2 ...] [--d3 ...]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import OUTPUT, save_json


def dominated_by(c, fixed):
    out = []
    for q in fixed:
        if q["lap"] is None or c["lap"] is None:
            if c["lap"] is None and q["rate"] > c["rate"]:
                out.append(q["name"])
            continue
        if q["rate"] >= c["rate"] and q["lap"] <= c["lap"] and (q["rate"] > c["rate"] or q["lap"] < c["lap"]):
            out.append(q["name"])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--d2", default="task1_r2/d2_fixed_landscape")
    p.add_argument("--d3", default="task1_r2/d3_oracle_landscape")
    p.add_argument("--eval", default="")
    p.add_argument("--out", default="task1_r2/report")
    a = p.parse_args()
    out = OUTPUT / a.out
    out.mkdir(parents=True, exist_ok=True)
    d2 = json.loads((OUTPUT / a.d2 / "summary.json").read_text())
    fixed = [dict(name=f"fixed_{t['mu']:.4f}", mu=t["mu"], rate=t["acceptable_rate"],
                  lap=t["lap_mean_acceptable"], n=t["n"], ci=t["acceptable_wilson95"])
             for t in d2["table"] if t["scales"] == [1.0, 1.0, 1.0]]
    cands = []
    d3p = OUTPUT / a.d3 / "summary.json"
    if d3p.is_file():
        for t in json.loads(d3p.read_text())["table"]:
            cands.append(dict(name=t["candidate"], kind="oracle", rate=t["acceptable_rate"],
                              lap=t["lap_mean_acceptable"], n=t["n"], mu_mean=t["mu_lap_mean"],
                              ci=t["acceptable_wilson95"]))
    for run in [x for x in a.eval.split(",") if x]:
        sp = OUTPUT / run / "t1r2_eval" / "summary.json"
        if not sp.is_file():
            continue
        for t in json.loads(sp.read_text())["table"]:
            cands.append(dict(name=f"{run.split('/')[-1]}@{t['step']}", kind="policy",
                              rate=t["acceptable_rate"], lap=t["lap_mean_acceptable"], n=t["n"],
                              mu_mean=t["mu_lap_mean"], ci=t["acceptable_wilson95"],
                              ceiling_fraction=t["ceiling_fraction"],
                              p90_p10=t["mu_p90_minus_p10"]))
    for c in cands:
        c["dominated_by"] = dominated_by(c, fixed)
        c["outside_fixed_frontier"] = not c["dominated_by"]
    frontier = [q for q in fixed if not dominated_by(q, [f for f in fixed if f is not q])]
    res = dict(schema="t1r2_report_v1", fixed=fixed, fixed_frontier=[q["name"] for q in frontier],
               candidates=cands)
    save_json(out / "pareto.json", res)
    print("fixed frontier:", [(q["name"], round(q["rate"], 3), q["lap"]) for q in frontier])
    for c in cands:
        print(f"{c['name']:40s} rate={c['rate']:.3f} lap={c['lap']} outside={c['outside_fixed_frontier']} "
              f"dominated_by={c['dominated_by'][:4]}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 5))
        fx = [q for q in fixed if q["lap"] is not None]
        ax.plot([q["lap"] for q in fx], [q["rate"] for q in fx], "o", color="0.45", label="fixed mu")
        for q in fx:
            ax.annotate(f"{q['mu']:.4g}", (q["lap"], q["rate"]), fontsize=7, color="0.35",
                        xytext=(3, 3), textcoords="offset points")
        fr = sorted([q for q in frontier if q["lap"] is not None], key=lambda q: q["lap"])
        ax.step([q["lap"] for q in fr], [q["rate"] for q in fr], where="post", color="0.2", lw=1)
        for kind, marker, color in (("oracle", "s", "#1f77b4"), ("policy", "^", "#d62728")):
            pts = [c for c in cands if c["kind"] == kind and c["lap"] is not None]
            ax.plot([c["lap"] for c in pts], [c["rate"] for c in pts], marker, color=color,
                    label=kind, alpha=0.8)
        ax.set_xlabel("mean lap time of acceptable laps [s]")
        ax.set_ylabel("acceptable rate (30 starts)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "pareto.png", dpi=150)
    except Exception as exc:  # plotting is a convenience, never a blocker
        print("plot failed:", exc)


if __name__ == "__main__":
    main()
