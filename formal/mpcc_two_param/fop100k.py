"""PROTOCOL.md, supplement of 2026-10-26: the two SAC-FOP runs to 100 000 steps. No figures.

    python -m formal.mpcc_two_param.fop100k --stage compare --root gce_results/thesis-vm/formal/mpcc_two_param
    python -m formal.mpcc_two_param.fop100k --stage summary --root gce_results/thesis-vm/formal/mpcc_two_param

compare  the first 50 000 steps of fop_state_seed0_100k against fop_state_seed0 (same seed, code and
         machine type; train_steps only ends the loop, leap_c/trainer.py): every lap of every common
         checkpoint, and every training episode in train_episode_log.csv (wall-clock column aside)
summary  one row per checkpoint for both runs, and at the last checkpoint the statistics of LEDGER
         12.3b: box-edge fractions, correlation with the curvature, the high-mu low-q_c corner, exits
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from formal.mpcc_two_param import ctrl2 as C

RULE = "track_012"
OLD, STATE, GLOBAL = "fop_state_seed0", "fop_state_seed0_100k", "fop_global_seed0_100k"
TRACK = (Path(__file__).resolve().parents[2] / "external" / "leap-c" / "leap_c" / "examples" / "race_car"
         / "assets" / "LMS_Track.txt")
EDGE = 0.05                                # "near a bound": within 5 % of it (LEDGER 12.3b)
LAP_FIELDS = ("lap_time_interp_s", "s_end", "exit_s", "steps", "fallback_count", "max_abs_n",
              "ln_mu_mean", "ln_qc_mean", "track_012")


def validations(run: Path) -> dict[int, dict]:
    out = {}
    for p in run.glob("validation_*.json"):
        v = json.loads(p.read_text())
        out[int(v["step"])] = v
    return dict(sorted(out.items()))


def episode_rows(run: Path) -> list[dict]:
    with open(run / "train_episode_log.csv") as f:
        return [{k: v for k, v in r.items() if k != "elapsed_s"} for r in csv.DictReader(f)]


# ------------------------------------------------------------------------ compare

def compare(root: Path) -> dict:
    old, new = validations(root / OLD), validations(root / STATE)
    steps = sorted(set(old) & set(new))
    per_step, first_diff = [], None
    for st in steps:
        a, b = old[st]["laps"], new[st]["laps"]
        same = 0
        for x, y in zip(a, b):
            ok = x["seed"] == y["seed"] and all(x[k] == y[k] for k in LAP_FIELDS) and x["profile"] == y["profile"]
            same += ok
        per_step.append(dict(step=st, laps=len(a), bitwise=same))
        if same < len(a) and first_diff is None:
            first_diff = st
    eo, en = episode_rows(root / OLD), episode_rows(root / STATE)
    n = min(len(eo), len(en))
    ep_same = sum(eo[i] == en[i] for i in range(n))
    first_ep = next((i for i in range(n) if eo[i] != en[i]), None)
    res = dict(common_checkpoints=steps, per_checkpoint=per_step, first_differing_checkpoint=first_diff,
               episodes_old=len(eo), episodes_new=len(en), episodes_compared=n, episodes_bitwise=ep_same,
               first_differing_episode=first_ep)
    for r in per_step:
        print(f"step {r['step']:>6}: {r['bitwise']}/{r['laps']} laps bitwise")
    print(f"training episodes: {ep_same}/{n} bitwise (old {len(eo)}, new {len(en)}); "
          f"first differing checkpoint {first_diff}, first differing episode {first_ep}")
    return res


# ------------------------------------------------------------------------ summary

def checkpoint_row(v: dict) -> dict:
    s = v["summary"][RULE]
    prof = v["profile"]
    laps = v["laps"]
    return dict(step=v["step"], inside=s["pass_count"], mean_lap=s["mean_lap_passed"],
                exits=s["exit_laps"], fallback_laps=s["solver_fail_laps"],
                mu=float(np.exp(s["ln_mu_mean"])), q_c=float(np.exp(s["ln_qc_mean"])),
                spread_ln_mu=prof["ln_mu"]["spread_median"], corr_ln_mu=prof["ln_mu"]["repeat_corr_median"],
                spread_ln_qc=prof["ln_q_c"]["spread_median"], corr_ln_qc=prof["ln_q_c"]["repeat_corr_median"],
                position_dependent=[k for k in ("ln_mu", "ln_q_c") if prof[k]["position_dependent"]],
                exit_s=sorted(round(float(r["exit_s"]), 2) for r in laps if r["exit_012"]))


def schedule_stats(v: dict) -> dict:
    """LEDGER 12.3b's numbers at one checkpoint, defined as there (and in Results 6.4): fractions over
    every control step of the 20 laps, run-up from s = -2 included, "near a bound" = within 5 % of the
    box in ln; curvature correlation of the mean profile (s > 0, 0.05 m grid) with |kappa|."""
    tr = np.loadtxt(TRACK)
    mu_lo, mu_hi = np.log(C.MU_RANGE[0]), np.log(C.MU_RANGE[1])
    qc_lo, qc_hi = np.log(C.QC_RANGE[0]), np.log(C.QC_RANGE[1])
    grid = np.arange(0.0, 8.70, 0.05)
    s_all, lm, lq, gm, gq = [], [], [], [], []
    for r in v["laps"]:
        s = np.asarray(r["profile"]["s"])
        a, b = np.asarray(r["profile"]["ln_mu"]), np.asarray(r["profile"]["ln_q_c"])
        s_all.append(s)
        lm.append(a)
        lq.append(b)
        m = s > 0
        gm.append(np.interp(grid, s[m], a[m]))
        gq.append(np.interp(grid, s[m], b[m]))
    s_all, lm, lq = map(np.concatenate, (s_all, lm, lq))
    kap = np.abs(np.interp(grid, tr[:, 0], tr[:, 4]))
    mean_m, mean_q = np.mean(gm, axis=0), np.mean(gq, axis=0)
    mu, qc = np.exp(lm), np.exp(lq)
    band = (s_all >= 4.0) & (s_all <= 4.5)
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 else float("nan")  # noqa: E731
    return dict(control_steps=int(s_all.size),
                mu_near_lower=float(np.mean(lm <= mu_lo + EDGE * (mu_hi - mu_lo))),
                mu_near_upper=float(np.mean(lm >= mu_hi - EDGE * (mu_hi - mu_lo))),
                qc_near_lower=float(np.mean(lq <= qc_lo + EDGE * (qc_hi - qc_lo))),
                qc_near_upper=float(np.mean(lq >= qc_hi - EDGE * (qc_hi - qc_lo))),
                mu_below_0p12=float(np.mean(mu < 0.12)), qc_below_1p2=float(np.mean(qc < 1.2)),
                qc_above_25=float(np.mean(qc > 25)),
                high_mu_low_qc=float(np.mean((mu > 1) & (qc < 2))),
                corr_kappa_ln_mu=corr(mean_m, kap), corr_kappa_ln_qc=corr(mean_q, kap),
                band_4p0_4p5=dict(steps=int(band.sum()),
                                  mu_median=float(np.median(mu[band])) if band.any() else float("nan"),
                                  qc_median=float(np.median(qc[band])) if band.any() else float("nan")),
                per_lap_constant=[dict(seed=r["seed"], mu=float(np.exp(r["ln_mu_mean"])),
                                       q_c=float(np.exp(r["ln_qc_mean"])), inside=bool(r[RULE]),
                                       lap=r["lap_time_interp_s"]) for r in v["laps"]])


def summary(root: Path) -> dict:
    out = {}
    for run in (STATE, GLOBAL, OLD):
        d = root / run
        if not d.exists():
            continue
        vs = validations(d)
        rows = [checkpoint_row(v) for v in vs.values()]
        last = max(vs)
        timing = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else None
        eps = episode_rows(d)
        out[run] = dict(checkpoints=rows, last_step=last, last=schedule_stats(vs[last]), timing=timing,
                        training_episodes=len(eps),
                        training_exits=int(sum(float(r["violation"]) > 0 for r in eps)))
        print(f"\n{run}  (last checkpoint {last}, {len(eps)} training episodes, "
              f"{out[run]['training_exits']} exits)")
        print(" step  in  lap[s]  mu     q_c    spr_mu corr  spr_qc corr  fb  exit_s")
        for r in rows:
            print(f"{r['step']:>6} {r['inside']:>2}  {r['mean_lap']:6.3f}  {r['mu']:.3f}  {r['q_c']:6.2f}  "
                  f"{r['spread_ln_mu']:.2f}  {r['corr_ln_mu']:5.2f}  {r['spread_ln_qc']:.2f}  {r['corr_ln_qc']:5.2f}  "
                  f"{r['fallback_laps']:>2}  {r['exit_s']}")
    path = root / "summary" / "fop100k_summary.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"\nwritten {path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", required=True, choices=("compare", "summary"))
    parser.add_argument("--root", type=Path, required=True, help="folder holding the run directories")
    args = parser.parse_args()
    if args.stage == "compare":
        res = compare(args.root)
        path = args.root / "summary" / "fop100k_compare.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(res, indent=1))
    else:
        summary(args.root)


if __name__ == "__main__":
    main()
