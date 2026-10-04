"""Read the three Q[0] sweeps and write the tables and figures the protocol asks for.

    python -m formal.nmpc_q0_sweeps.analyze --root output/formal/nmpc_q0_sweeps
    python -m formal.nmpc_q0_sweeps.analyze --root gce_results/thesis-vm/formal/nmpc_q0_sweeps

--root holds the run directories fixed/, schedule/, per_vehicle/ (and optionally
fixed_above_box/). Output: <root>/analysis/summary.md, summary.json and PNG figures.

Everything is computed under every admissibility rule in formal.common.nmpc.RULES; the
selection inside the sweeps used RULE_SELECT. Selection is always on validation starts,
reporting on test starts; a number "on test" for a policy chosen on test is labelled so.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from formal.common import nmpc

BOOL = {"True": True, "False": False}
TEXT = {"sweep", "stage", "split", "vehicle_id", "policy", "start"}
BOOTSTRAP = 10_000
RNG_SEED = 0


# ------------------------------------------------------------------- loading

def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            out = {}
            for k, v in r.items():
                if k in TEXT:
                    out[k] = v
                elif v in BOOL:
                    out[k] = BOOL[v]
                elif v == "":
                    out[k] = None
                else:
                    out[k] = float(v)
            rows.append(out)
    return rows


def name(r: dict) -> str:
    if r["policy"] == "const":
        return f"const {r['q0']:.3f}"
    return f"sched {r['q_straight']:.3f}/{r['q_corner']:.3f} lead {r['lead']:.1f}"


def by_policy(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(name(r), []).append(r)
    return out


# ------------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def stats(laps: list[dict], rule: str = nmpc.RULE_SELECT) -> dict:
    ok = [r for r in laps if r[rule]]
    t = np.array([r["lap_time"] for r in ok])
    lo, hi = wilson(len(ok), len(laps))
    return dict(
        n=len(laps), passed=len(ok), pass_rate=len(ok) / len(laps) if laps else float("nan"),
        pass_ci=(lo, hi),
        mean_lap=float(t.mean()) if len(t) else float("nan"),
        sd_lap=float(t.std(ddof=1)) if len(t) > 1 else float("nan"),
        worst_lap=float(t.max()) if len(t) else float("nan"),
        mean_score=float(np.mean([r["score"] for r in laps])) if laps else float("nan"),
        mean_fail_steps=float(np.mean([r["n_status_nonzero"] for r in laps])),
        mean_qp_fail_steps=float(np.mean([r["n_status_qp"] for r in laps])),
        fail_step_share=float(np.sum([r["n_status_nonzero"] for r in laps])
                              / np.sum([r["steps"] for r in laps])),
        max_abs_n=float(np.max([r["max_abs_n"] for r in laps])),
        offtrack=sum(r["violation"] for r in laps),
        timeouts=sum(r["timeout"] for r in laps),
        reverse=sum(r["completed"] and r["reverse_fraction"] > 0 for r in laps),
        q0_mean=float(np.mean([r["q0_mean"] for r in laps])),
    )


def key(laps: list[dict], rule: str) -> tuple:
    return (*nmpc.rank_key(laps, rule), float(np.mean([r["q0_mean"] for r in laps])))


def select(groups: dict[str, list[dict]], rule: str) -> str:
    return min(groups, key=lambda k: key(groups[k], rule))


def paired(a: list[dict], b: list[dict], rule: str) -> dict:
    """Lap time of a minus lap time of b on the starts where both pass (negative = a faster)."""
    tb = {(r["vehicle_id"], r["start"]): r for r in b}
    d = np.array([ra["lap_time"] - tb[k]["lap_time"]
                  for ra in a if (k := (ra["vehicle_id"], ra["start"])) in tb
                  and ra[rule] and tb[k][rule]])
    out = dict(n_pairs=len(d), mean_diff=float(d.mean()) if len(d) else float("nan"),
               ci=(float("nan"), float("nan")), a_faster=int((d < 0).sum()),
               b_faster=int((d > 0).sum()))
    if len(d) > 1:
        rng = np.random.default_rng(RNG_SEED)
        boot = d[rng.integers(0, len(d), size=(BOOTSTRAP, len(d)))].mean(axis=1)
        out["ci"] = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    return out


def fmt_pass(s: dict) -> str:
    return f"{s['passed']}/{s['n']}"


def fmt_t(x: float) -> str:
    return "–" if not np.isfinite(x) else f"{x:.3f}"


# ------------------------------------------------------------------- the three sweeps

def analyse_fixed(fixed: list[dict], above: list[dict], md: list[str], js: dict, out: Path):
    rows = fixed + above
    if not rows:
        return None
    val = by_policy([r for r in rows if r["split"] == "val"])
    test = by_policy([r for r in rows if r["split"] == "test"])
    nom = by_policy([r for r in rows if r["split"] == nmpc.NOMINAL_START])
    grid_in = sorted({r["q0"] for r in fixed})
    order = sorted(val, key=lambda k: val[k][0]["q0"])

    md += ["## 1. Fixed Q[0], nominal vehicle", ""]
    md += ["Rule = " + nmpc.RULE_SELECT + " unless stated. Lap time = interpolated time from the "
           "standing start to the finish line, mean over passing laps.", ""]
    md += ["| Q[0] | val pass | val lap [s] | test pass | test lap [s] | test worst [s] | "
           "nominal start [s] | val pass, no QP fail | val pass, strict | failed solves per lap | max abs n |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for k in order:
        q = val[k][0]["q0"]
        sv, st = stats(val[k]), stats(test.get(k, []))
        sn = stats(nom[k]) if k in nom else None
        nominal = (fmt_t(nom[k][0]["lap_time"]) if sn and sn["passed"] else
                   ("off track" if sn and nom[k][0]["violation"] else "fail")) if sn else "–"
        tag = "" if q in grid_in else " (above box)"
        md.append(
            f"| {q:.3f}{tag} | {fmt_pass(sv)} | {fmt_t(sv['mean_lap'])} | {fmt_pass(st)} | "
            f"{fmt_t(st['mean_lap'])} | {fmt_t(st['worst_lap'])} | {nominal} | "
            f"{fmt_pass(stats(val[k], 'pass_no_qp_fail'))} | {fmt_pass(stats(val[k], 'pass_strict'))} | "
            f"{sv['mean_fail_steps']:.1f} ({sv['mean_qp_fail_steps']:.1f} QP) | {max(sv['max_abs_n'], st['max_abs_n']):.4f} |")
        table.append(dict(q0=q, in_box=q in grid_in, val=sv, test=st,
                          nominal_lap=nom[k][0]["lap_time"] if k in nom else None,
                          nominal_pass=bool(nom[k][0][nmpc.RULE_SELECT]) if k in nom else None))
    md.append("")

    sel = {}
    md += ["### Selected constant (validation starts) and its test result", "",
           "| rule | grid | selected Q[0] | val pass | val lap | test pass (95% CI) | test lap |",
           "|---|---|---|---|---|---|---|"]
    for rule in nmpc.RULES:
        for label, keys in (("box", [k for k in order if val[k][0]["q0"] in grid_in]),
                            ("box + above", order)):
            if label == "box + above" and not above:
                continue
            k = select({x: val[x] for x in keys}, rule)
            sv, st = stats(val[k], rule), stats(test[k], rule)
            sel[(rule, label)] = k
            md.append(f"| {rule} | {label} | {val[k][0]['q0']:.3f} | {fmt_pass(sv)} | "
                      f"{fmt_t(sv['mean_lap'])} | {fmt_pass(st)} ({st['pass_ci'][0]:.2f}–"
                      f"{st['pass_ci'][1]:.2f}) | {fmt_t(st['mean_lap'])} |")
    md.append("")

    # constant frontier on the test starts (in the box): no other constant has both a higher
    # pass rate and a lower mean lap time
    pts = [(stats(test[k])["pass_rate"], stats(test[k])["mean_lap"], test[k][0]["q0"])
           for k in order if test[k][0]["q0"] in grid_in]
    front = [p for p in pts if not any((o[0] >= p[0] and o[1] < p[1]) or (o[0] > p[0] and o[1] <= p[1])
                                       for o in pts)]
    md += ["Constant frontier on the test starts (box only): " + ", ".join(
        f"Q[0]={q:.3f} ({r:.2f}, {fmt_t(t)} s)" for r, t, q in sorted(front, key=lambda x: x[2])), ""]

    js["fixed"] = dict(table=table, selected={f"{r}|{g}": val[k][0]["q0"] for (r, g), k in sel.items()},
                       test_frontier=[dict(q0=q, pass_rate=r, mean_lap=t) for r, t, q in front])
    q_val = val[sel[(nmpc.RULE_SELECT, "box")]][0]["q0"]
    _plot_fixed(table, q_val, out / "fixed_q0")
    return {r: test[sel[(r, "box")]] for r in nmpc.RULES}, sel, val, test


def analyse_schedule(sched: list[dict], const_test: dict | None, md: list[str], js: dict):
    if not sched:
        return
    val = by_policy([r for r in sched if r["split"] == "val"])
    test = by_policy([r for r in sched if r["split"] == "test"])
    md += ["## 2. Straight / corner schedule, nominal vehicle", ""]
    for stage in ("round1", "round2"):
        g = by_policy([r for r in sched if r["stage"] == stage])
        top = sorted(g, key=lambda k: key(g[k], nmpc.RULE_SELECT))[:8]
        md += [f"Best schedules of {stage} on the validation starts ({len(g)} schedules):", "",
               "| schedule | val pass | val lap [s] | mean Q[0] |", "|---|---|---|---|"]
        md += [f"| {k} | {fmt_pass(stats(g[k]))} | {fmt_t(stats(g[k])['mean_lap'])} | "
               f"{stats(g[k])['q0_mean']:.3f} |" for k in top]
        md.append("")
    winner = select(val, nmpc.RULE_SELECT)
    md += [f"Selected on validation ({nmpc.RULE_SELECT}): **{winner}**.", "",
           "| policy | test pass (95% CI) | test lap [s] | test worst [s] | failed solves per lap |",
           "|---|---|---|---|---|"]
    res = {}
    for k in sorted(test):
        s = stats(test[k])
        md.append(f"| {k}{' (selected)' if k == winner else ''} | {fmt_pass(s)} ({s['pass_ci'][0]:.2f}–"
                  f"{s['pass_ci'][1]:.2f}) | {fmt_t(s['mean_lap'])} | {fmt_t(s['worst_lap'])} | "
                  f"{s['mean_fail_steps']:.1f} |")
        res[k] = s
    if const_test is not None and winner in test:
        c = const_test[nmpc.RULE_SELECT]
        s = stats(c)
        md.append(f"| {name(c[0])} (validation constant) | {fmt_pass(s)} ({s['pass_ci'][0]:.2f}–"
                  f"{s['pass_ci'][1]:.2f}) | {fmt_t(s['mean_lap'])} | {fmt_t(s['worst_lap'])} | "
                  f"{s['mean_fail_steps']:.1f} |")
        pd = paired(test[winner], c, nmpc.RULE_SELECT)
        md += ["", f"Paired on the test starts where both pass: schedule minus validation constant "
               f"= {pd['mean_diff']:+.4f} s (bootstrap 95% CI {pd['ci'][0]:+.4f} to {pd['ci'][1]:+.4f}, "
               f"{pd['n_pairs']} pairs; schedule faster on {pd['a_faster']}, constant faster on "
               f"{pd['b_faster']}).", ""]
        js["schedule"] = dict(selected=winner, test=res, paired_vs_val_constant=pd)
    md.append("")


def analyse_vehicles(pv: list[dict], sel_q0: float | None, md: list[str], js: dict, out: Path):
    if not pv:
        return
    cars = sorted({r["vehicle_id"] for r in pv})
    starts = sorted({r["start"] for r in pv}, key=float)
    half_a, half_b = set(starts[: len(starts) // 2]), set(starts[len(starts) // 2:])
    md += ["## 3. Per-vehicle constant", "",
           f"{len(cars)} vehicles x {len(starts)} starts. The per-vehicle constant is chosen on "
           "the same starts it is reported on (an optimistic ceiling); the out-of-sample column "
           + (f"selects on starts {min(half_a)}–{max(half_a)} and reports on {min(half_b)}–{max(half_b)}."
              if half_a else "needs at least 2 starts (empty here)."),
           ""]
    fleet_groups = by_policy(pv)
    fleet_best = select(fleet_groups, nmpc.RULE_SELECT)
    fleet_q0 = fleet_groups[fleet_best][0]["q0"]
    md += [f"Best single constant over the whole fleet (in-sample): Q[0] = {fleet_q0:.3f}.", ""]
    head = ("| car | Cm1, Cr0, Cr2 | best Q[0] | pass | lap [s] | Q[0]_val pass | Q[0]_val lap | "
            "car best minus Q[0]_val [s] | car best minus fleet best [s] | out-of-sample: Q[0] | minus Q[0]_val [s] |")
    md += [head, "|" + "---|" * (head.count("|") - 1)]
    rows = []
    for c in cars:
        g = by_policy([r for r in pv if r["vehicle_id"] == c])
        b = select(g, nmpc.RULE_SELECT)
        v = g[b][0]
        ref = next((k for k in g if abs(g[k][0]["q0"] - sel_q0) < 1e-9), None) if sel_q0 else None
        fb = g[next(k for k in g if abs(g[k][0]["q0"] - fleet_q0) < 1e-9)]
        d_val = paired(g[b], g[ref], nmpc.RULE_SELECT) if ref else None
        d_fleet = paired(g[b], fb, nmpc.RULE_SELECT)
        ga = {k: [r for r in x if r["start"] in half_a] for k, x in g.items()}
        gb = {k: [r for r in x if r["start"] in half_b] for k, x in g.items()}
        ob = select(ga, nmpc.RULE_SELECT) if half_a else b
        d_oos = paired(gb[ob], gb[ref], nmpc.RULE_SELECT) if ref and half_a else None
        sb = stats(g[b])
        sr = stats(g[ref]) if ref else None
        md.append(
            f"| {c} | {v['cm1']:.3f}, {v['cr0']:.3f}, {v['cr2']:.3f} | {v['q0']:.3f} | {fmt_pass(sb)} | "
            f"{fmt_t(sb['mean_lap'])} | {fmt_pass(sr) if sr else '–'} | {fmt_t(sr['mean_lap']) if sr else '–'} | "
            f"{d_val['mean_diff']:+.4f} ({d_val['n_pairs']}) | {d_fleet['mean_diff']:+.4f} | "
            f"{g[ob][0]['q0']:.3f} | "
            f"{(format(d_oos['mean_diff'], '+.4f') + ' (' + str(d_oos['n_pairs']) + ')') if d_oos else '–'} |" if d_val else
            f"| {c} | … | {v['q0']:.3f} | {fmt_pass(sb)} | {fmt_t(sb['mean_lap'])} | – | – | – | "
            f"{d_fleet['mean_diff']:+.4f} | – | – |")
        rows.append(dict(car=c, cm1=v["cm1"], cr0=v["cr0"], cr2=v["cr2"], best_q0=v["q0"], best=sb,
                         val_const=sr, minus_val=d_val, minus_fleet=d_fleet,
                         oos_q0=g[ob][0]["q0"], oos_minus_val=d_oos))
    ok = [r["minus_val"]["mean_diff"] for r in rows if r["minus_val"] and r["minus_val"]["n_pairs"]]
    oos = [r["oos_minus_val"]["mean_diff"] for r in rows if r["oos_minus_val"] and r["oos_minus_val"]["n_pairs"]]
    md += ["", f"Mean over cars, car best minus validation constant: in-sample {np.mean(ok):+.4f} s, "
           f"out-of-sample {np.mean(oos):+.4f} s (negative = knowing the car is faster)." if ok else "", ""]
    js["per_vehicle"] = dict(fleet_best_q0=fleet_q0, cars=rows,
                             mean_minus_val_in_sample=float(np.mean(ok)) if ok else None,
                             mean_minus_val_out_of_sample=float(np.mean(oos)) if oos else None)
    _plot_vehicles(pv, cars, out / "per_vehicle_q0.png")


# ------------------------------------------------------------------- figures

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"


def _axes_style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _plot_fixed(table: list[dict], q_val: float, path: Path):
    """Pass rate and mean lap time against Q[0]; saved as path.png and path.pdf."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = np.array([t["q0"] for t in table])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    for ax, field, ylabel in ((a1, "pass_rate", "pass rate"), (a2, "mean_lap", "mean lap time [s]")):
        for split, color in (("val", BLUE), ("test", ORANGE)):
            y = np.array([t[split][field] for t in table])
            ax.plot(q, y, "-o", color=color, lw=2, ms=4, label=f"{split} starts")
        ax.axvline(nmpc.Q0_BOX[1], color=MUTED, lw=1, ls="--")
        ax.axvline(q_val, color=AQUA, lw=1.5, ls=":")
        ax.set_ylabel(ylabel, color=INK, fontsize=9)
        _axes_style(ax)
    a1.legend(frameon=False, fontsize=8)
    a1.set_title(f"Fixed Q[0], nominal vehicle (dashed: top of the learnable box; "
                 f"dotted: validation constant {q_val:.3f})", fontsize=9, color=INK, loc="left")
    a2.set_xlabel("Q[0]", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_vehicles(pv: list[dict], cars: list[str], path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qs = sorted({r["q0"] for r in pv})
    m = np.full((len(cars), len(qs)), np.nan)
    for i, c in enumerate(cars):
        for j, q in enumerate(qs):
            laps = [r for r in pv if r["vehicle_id"] == c and abs(r["q0"] - q) < 1e-9]
            s = stats(laps)
            m[i, j] = s["mean_lap"] if s["pass_rate"] == 1.0 else np.nan
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(m, aspect="auto", cmap="Blues_r", origin="lower",
                   extent=(qs[0] - 0.0025, qs[-1] + 0.0025, -0.5, len(cars) - 0.5))
    ax.set_yticks(range(len(cars)), cars, fontsize=8)
    ax.set_xlabel("Q[0]", fontsize=9)
    ax.set_title("Mean lap time per vehicle (blank: at least one start fails)",
                 fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, label="s")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = a.out or a.root / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    fixed = load(a.root / "fixed" / "laps.csv")
    above = load(a.root / "fixed_above_box" / "laps.csv")
    sched = load(a.root / "schedule" / "laps.csv")
    pv = load(a.root / "per_vehicle" / "laps.csv")

    md = ["# Q[0] sweeps on the tracking NMPC", "",
          f"Laps: fixed {len(fixed)}, above box {len(above)}, schedule {len(sched)}, "
          f"per vehicle {len(pv)}.", ""]
    allrows = fixed + above + sched + pv
    if allrows:
        steps = sum(r["steps"] for r in allrows)
        md += [f"Solver: {sum(r['n_status_nonzero'] for r in allrows) / steps:.1%} of all steps "
               f"returned a non-zero status ({sum(r['n_status_maxiter'] for r in allrows) / steps:.1%} "
               f"iteration limit, {sum(r['n_status_qp'] for r in allrows) / steps:.2%} QP failure, "
               f"{sum(r['n_status_other'] for r in allrows) / steps:.2%} other); "
               f"{sum(r['n_status_nonzero'] > 0 for r in allrows)}/{len(allrows)} laps have at least one.",
               ""]
    js: dict = {}
    res = analyse_fixed(fixed, above, md, js, out)
    const_test, sel_q0 = None, None
    if res is not None:
        const_test, sel, val, _ = res
        sel_q0 = val[sel[(nmpc.RULE_SELECT, "box")]][0]["q0"]
    analyse_schedule(sched, const_test, md, js)
    analyse_vehicles(pv, sel_q0, md, js, out)

    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(js, indent=1, default=str) + "\n")
    print("\n".join(md))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
