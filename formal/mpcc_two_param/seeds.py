"""PROTOCOL.md, supplement of 2026-11-20: seeds 0-2 of the four learners side by side. No figures.

    python formal/mpcc_two_param/seeds.py --root gce_results/thesis-vm/formal

ROOT holds mpcc_two_param/ (the twelve runs) and mpcc_mu_qc_map_two_z/ (per-start laps of the best
constant pair). Numpy only, so it runs without acados. The statistics are those of fop100k.py (and
of Results 6.3-6.4): checkpoint rows, LEDGER 12.3b schedule statistics, plus per-start pairing with
the best constant pair (1.85, 25.12) and with the initial pair, learning-curve milestones, the dips
of the mean q_c profile, and the median and range over seeds per arm. Writes
mpcc_two_param/summary/seeds_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

RULE = "track_012"
SEEDS = (0, 1, 2)
ARMS = {  # arm -> (run name of seed k, reported checkpoints)
    "zop_state": (lambda k: f"zop_state_seed{k}", (50_000,)),
    "zop_global": (lambda k: f"zop_global_seed{k}", (50_000,)),
    "fop_state": (lambda k: f"fop_state_seed{k}_100k", (50_000, 100_000)),
    "fop_global": (lambda k: f"fop_global_seed{k}_100k", (50_000, 100_000)),
}
MU_RANGE, QC_RANGE = (0.08, 2.0), (1.0, 30.0)
BEST = (1.85, 25.1189)
EDGE = 0.05
GRID = np.arange(0.0, 8.70, 0.05)
TRACK = (Path(__file__).resolve().parents[2] / "external" / "leap-c" / "leap_c" / "examples" / "race_car"
         / "assets" / "LMS_Track.txt")


def validations(run: Path) -> dict[int, dict]:
    out = {}
    for p in run.glob("validation_*.json"):
        v = json.loads(p.read_text())
        out[int(v["step"])] = v
    return dict(sorted(out.items()))


def checkpoint_row(v: dict) -> dict:  # = fop100k.checkpoint_row
    s, prof, laps = v["summary"][RULE], v["profile"], v["laps"]
    return dict(step=v["step"], inside=s["pass_count"], mean_lap=s["mean_lap_passed"],
                exits=s["exit_laps"], fallback_laps=s["solver_fail_laps"],
                mu=float(np.exp(s["ln_mu_mean"])), q_c=float(np.exp(s["ln_qc_mean"])),
                spread_ln_mu=prof["ln_mu"]["spread_median"], corr_ln_mu=prof["ln_mu"]["repeat_corr_median"],
                spread_ln_qc=prof["ln_q_c"]["spread_median"], corr_ln_qc=prof["ln_q_c"]["repeat_corr_median"],
                position_dependent=[k for k in ("ln_mu", "ln_q_c") if prof[k]["position_dependent"]],
                exit_s=sorted(round(float(r["exit_s"]), 2) for r in laps if r["exit_012"]))


def mean_profiles(v: dict):
    gm, gq = [], []
    for r in v["laps"]:
        s = np.asarray(r["profile"]["s"])
        a, b = np.asarray(r["profile"]["ln_mu"]), np.asarray(r["profile"]["ln_q_c"])
        m = s > 0
        gm.append(np.interp(GRID, s[m], a[m]))
        gq.append(np.interp(GRID, s[m], b[m]))
    return np.mean(gm, axis=0), np.mean(gq, axis=0)


def schedule_stats(v: dict) -> dict:  # = fop100k.schedule_stats (same definitions)
    tr = np.loadtxt(TRACK)
    mu_lo, mu_hi = np.log(MU_RANGE[0]), np.log(MU_RANGE[1])
    qc_lo, qc_hi = np.log(QC_RANGE[0]), np.log(QC_RANGE[1])
    s_all = np.concatenate([np.asarray(r["profile"]["s"]) for r in v["laps"]])
    lm = np.concatenate([np.asarray(r["profile"]["ln_mu"]) for r in v["laps"]])
    lq = np.concatenate([np.asarray(r["profile"]["ln_q_c"]) for r in v["laps"]])
    mean_m, mean_q = mean_profiles(v)
    kap = np.abs(np.interp(GRID, tr[:, 0], tr[:, 4]))
    mu, qc = np.exp(lm), np.exp(lq)
    band = (s_all >= 4.0) & (s_all <= 4.5)
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 else float("nan")  # noqa: E731
    corner = kap > 0.5
    return dict(
        mu_near_lower=float(np.mean(lm <= mu_lo + EDGE * (mu_hi - mu_lo))),
        mu_near_upper=float(np.mean(lm >= mu_hi - EDGE * (mu_hi - mu_lo))),
        qc_near_lower=float(np.mean(lq <= qc_lo + EDGE * (qc_hi - qc_lo))),
        qc_near_upper=float(np.mean(lq >= qc_hi - EDGE * (qc_hi - qc_lo))),
        qc_near_either=float(np.mean((lq <= qc_lo + EDGE * (qc_hi - qc_lo)) | (lq >= qc_hi - EDGE * (qc_hi - qc_lo)))),
        high_mu_low_qc=float(np.mean((mu > 1) & (qc < 2))),
        corr_kappa_ln_mu=corr(mean_m, kap), corr_kappa_ln_qc=corr(mean_q, kap),
        corner_mu_qc=[float(np.exp(mean_m[corner].mean())), float(np.exp(mean_q[corner].mean()))],
        straight_mu_qc=[float(np.exp(mean_m[~corner].mean())), float(np.exp(mean_q[~corner].mean()))],
        band_4p0_4p5=dict(mu_median=float(np.median(mu[band])) if band.any() else float("nan"),
                          qc_median=float(np.median(qc[band])) if band.any() else float("nan")))


def qc_dips(v: dict, window: float = 0.25, depth: float = 0.5) -> list[dict]:
    """Local minima of the mean ln q_c profile at least DEPTH below the window maximum."""
    mean_m, mean_q = mean_profiles(v)
    w = int(round(window / 0.05))
    out = []
    for i in range(len(GRID)):
        lo, hi = max(0, i - w), min(len(GRID), i + w + 1)
        seg = mean_q[lo:hi]
        if mean_q[i] == seg.min() and seg.max() - mean_q[i] >= depth:
            out.append(dict(s=round(float(GRID[i]), 2), q_c=round(float(np.exp(mean_q[i])), 2),
                            mu=round(float(np.exp(mean_m[i])), 3)))
    return out


def per_start(v: dict) -> dict:
    return {r["seed"]: (r["lap_time_interp_s"], bool(r[RULE]), r["steps"]) for r in v["laps"]}


def paired(a: dict, b: dict) -> dict:
    """a minus b over starts where both are inside (ms)."""
    d = [1e3 * (a[k][0] - b[k][0]) for k in a if k in b and a[k][1] and b[k][1]]
    if not d:
        return dict(n=0)
    return dict(n=len(d), mean_ms=float(np.mean(d)), min_ms=float(np.min(d)), max_ms=float(np.max(d)),
                faster=int(sum(x < 0 for x in d)), slower=int(sum(x > 0 for x in d)))


def best_constant_laps(root: Path) -> dict:
    out = {}
    for f in glob.glob(str(root / "mpcc_mu_qc_map_two_z" / "run_shard*" / "laps.jsonl")):
        for line in open(f):
            r = json.loads(line)
            j = r["job"]
            if j["z"] == 100 and abs(j["mu"] - BEST[0]) < 1e-6 and abs(j["q_c"] - BEST[1]) < 1e-2 and j["seed"] >= 7000:
                out[j["seed"]] = (r["lap_time_interp_s"], bool(r[RULE]), r["steps"])
    assert len(out) == 20, len(out)
    return out


def milestones(rows: list[dict], best: float) -> dict:
    first = lambda f: next((r["step"] for r in rows if f(r)), None)  # noqa: E731
    return dict(first_20_le_5p32=first(lambda r: r["inside"] == 20 and r["mean_lap"] <= 5.32),
                first_20_le_5p34=first(lambda r: r["inside"] == 20 and r["mean_lap"] <= 5.34),
                first_20_within_20ms_of_best=first(lambda r: r["inside"] == 20 and r["mean_lap"] <= best + 0.020),
                min_inside_from_10k=min((r["inside"] for r in rows if r["step"] >= 10_000), default=None),
                lap_range_from_10k=[min((r["mean_lap"] for r in rows if r["step"] >= 10_000 and r["inside"] == 20), default=None),
                                    max((r["mean_lap"] for r in rows if r["step"] >= 10_000 and r["inside"] == 20), default=None)])


def episodes(run: Path) -> dict:
    p = run / "train_episode_log.csv"
    if not p.exists():
        return {}
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return dict(episodes=len(rows), exits=int(sum(float(r["violation"]) > 0 for r in rows)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    two = args.root / "mpcc_two_param"
    best = best_constant_laps(args.root)
    best_mean = float(np.mean([x[0] for x in best.values()]))
    out = dict(best_constant=dict(pair=BEST, mean_lap=best_mean), arms={})
    zop_global_last = {}
    for arm, (name, steps) in ARMS.items():
        out["arms"][arm] = {}
        for k in SEEDS:
            d = two / name(k)
            if not d.exists():
                continue
            vs = validations(d)
            rows = [checkpoint_row(v) for v in vs.values()]
            man = json.loads((d / "manifest.json").read_text())
            timing = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else {}
            init = per_start(vs[0])
            rec = dict(run=name(k), status=man.get("status"), last_step=max(vs), wall_s=timing.get("wall_time_s"),
                       s_per_step=timing.get("seconds_per_step"), **episodes(d), checkpoints=rows,
                       milestones=milestones(rows, best_mean), reported={})
            for st in steps:
                if st not in vs:
                    continue
                v = vs[st]
                ps = per_start(v)
                rep = dict(row=checkpoint_row(v), schedule=schedule_stats(v),
                           vs_best=paired(ps, best), vs_initial=paired(ps, init))
                if arm == "zop_state":
                    rep["qc_dips"] = qc_dips(v)
                if arm == "zop_global":
                    zop_global_last[k] = ps
                    rep["per_lap_pairs"] = sorted({(round(float(np.exp(r["ln_mu_mean"])), 3),
                                                    round(float(np.exp(r["ln_qc_mean"])), 2)) for r in v["laps"]})
                rec["reported"][str(st)] = rep
            out["arms"][arm][str(k)] = rec
    for k, rec in out["arms"].get("zop_state", {}).items():  # state vs per-lap ZOP, same seed
        if int(k) in zop_global_last and "50000" in rec["reported"]:
            ps = per_start(validations(two / ARMS["zop_state"][0](int(k)))[50_000])
            rec["reported"]["50000"]["vs_zop_global_same_seed"] = paired(ps, zop_global_last[int(k)])

    # print
    print(f"best constant {BEST}: {best_mean:.4f} s")
    for arm, (name, steps) in ARMS.items():
        print(f"\n=== {arm}")
        for k, rec in out["arms"][arm].items():
            print(f" seed {k}: {rec['status']}, last {rec['last_step']}, {rec.get('episodes')} episodes / "
                  f"{rec.get('exits')} exits, wall {rec['wall_s'] and round(rec['wall_s'])} s; milestones {rec['milestones']}")
            print("   step  in  lap[s]   mu    q_c   spr_mu corr  spr_qc corr  fb")
            for r in rec["checkpoints"]:
                print(f"  {r['step']:>6} {r['inside']:>2}  {r['mean_lap']:6.3f}  {r['mu']:.3f} {r['q_c']:6.2f}  "
                      f"{r['spread_ln_mu']:.2f}  {r['corr_ln_mu']:5.2f}  {r['spread_ln_qc']:.2f}  {r['corr_ln_qc']:5.2f}  {r['fallback_laps']:>2}")
            for st, rep in rec["reported"].items():
                sch = rep["schedule"]
                print(f"   @{st}: exits at {rep['row']['exit_s']}; pos.dep {rep['row']['position_dependent']}; "
                      f"corr kappa mu {sch['corr_kappa_ln_mu']:+.2f} qc {sch['corr_kappa_ln_qc']:+.2f}; "
                      f"corner {np.round(sch['corner_mu_qc'], 2).tolist()} straight {np.round(sch['straight_mu_qc'], 2).tolist()}; "
                      f"qc near bound {sch['qc_near_either']:.2f} (lo {sch['qc_near_lower']:.2f} hi {sch['qc_near_upper']:.2f}); "
                      f"mu near lo/hi {sch['mu_near_lower']:.2f}/{sch['mu_near_upper']:.2f}; hi-mu-lo-qc {sch['high_mu_low_qc']:.3f}; "
                      f"band4-4.5 {sch['band_4p0_4p5']}")
                print(f"     vs best {rep['vs_best']}; vs initial {rep['vs_initial']}")
                for key in ("qc_dips", "vs_zop_global_same_seed", "per_lap_pairs"):
                    if key in rep:
                        print(f"     {key}: {rep[key]}")
    path = two / "summary" / "seeds_summary.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=lambda x: float(x) if isinstance(x, np.floating) else str(x)))
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
