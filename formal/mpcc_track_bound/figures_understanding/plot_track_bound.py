"""Figures for understanding the MPCC track-bound study (formal/mpcc_track_bound, LEDGER §6).

Reads only formal lap records pulled from thesis-vm (every shard's manifest must say 'finished')
and substeps.json (four formal laps re-driven on the laptop by replay_substeps.py, each bitwise
equal to its VM record). Primary rule everywhere: track_012 (path only; solver failures allowed).

    .venv/bin/python formal/mpcc_track_bound/figures_understanding/plot_track_bound.py
"""
import collections
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle              # noqa: E402
from matplotlib import font_manager                   # noqa: E402

font_manager.fontManager.addfont("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")  # CJK glyphs

GCE = Path("/home/shuyan/thesis/gce_results/thesis-vm/formal/mpcc_track_bound")
HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ style (dataviz reference palette)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SEQ = ["#f0efec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "Droid Sans Fallback"], "font.size": 10,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.unicode_minus": False,
})


def load(pattern):
    recs = []
    for d in sorted(glob.glob(str(GCE / pattern))):
        d = Path(d)
        if not d.is_dir():
            continue
        m = json.loads((d / "manifest.json").read_text())
        assert m["status"] == "finished", d
        recs += [json.loads(x) for x in (d / "laps.jsonl").read_text().splitlines() if x.strip()]
    return recs


def r3(x):
    return round(float(x), 3)


def clean_run(counts, mus, full=20):
    """Largest mu such that every mu from the first one up to it has all laps inside."""
    top = None
    for m in mus:
        if counts[m] != full:
            break
        top = m
    return top


def save(fig, name):
    fig.savefig(HERE / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", HERE / name)


# =========================================================== figure 1: round 1, z x tau_min x mu
def fig1():
    recs = load("tune_z*_shard*of*")
    assert len(recs) == 8200
    inside = collections.Counter()
    stepend = collections.Counter()
    for r in recs:
        k = (r["job"]["config"], r3(r["job"]["mu"]))
        inside[k] += r["track_012"]
        stepend[k] += r["exit_012"] and r["max_abs_n_step_end"] > 0.12
    mus = sorted({k[1] for k in inside})
    rows = [("z0p1_smooth", "1e-3", "0.1"), ("z10_smooth", "1e-3", "10"), ("z30_smooth", "1e-3", "30"),
            ("z100_smooth", "1e-3", "100"), ("z1000_smooth", "1e-3", "1000"),
            ("z0p1_tight", "0", "0.1"), ("z10_tight", "0", "10"), ("z30_tight", "0", "30"),
            ("z100_tight", "0", "100"), ("z1000_tight", "0", "1000")]
    A = np.array([[inside[(c, m)] for m in mus] for c, _, _ in rows], float)
    S = np.array([[stepend[(c, m)] for m in mus] for c, _, _ in rows])

    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    mesh = ax.pcolormesh(np.arange(len(mus) + 1), np.arange(len(rows) + 1), A, cmap=CMAP, vmin=0, vmax=20,
                         edgecolors=SURFACE, linewidth=1.0)
    ax.invert_yaxis()
    # contiguous all-inside stretch from mu 0.100
    for i, (c, _, _) in enumerate(rows):
        top = clean_run({m: inside[(c, m)] for m in mus}, mus)
        if top is not None:
            j = mus.index(top)
            ax.add_patch(Rectangle((0.06, i + 0.06), j + 0.88, 0.88, fill=False, ec=ORANGE, lw=2.2, zorder=3))
            txt = f"0.100–{top:.3f}"
        else:
            txt = "无"
        ax.text(len(mus) + 0.6, i + 0.5, txt, va="center", ha="left", color=INK, fontsize=9.5)
    ax.text(len(mus) + 0.6, -0.45, "从 μ=0.100 起\n连续 20/20 到", va="bottom", ha="left", color=INK2,
            fontsize=8.5, linespacing=1.1)
    # cells where at least one lap had already left 0.12 m at a control instant (the plan itself went out)
    yy, xx = np.nonzero(S)
    ax.scatter(xx + 0.5, yy + 0.5, s=16, c=INK, edgecolors="white", linewidths=0.7, zorder=4)
    ax.axhline(5, color=INK, lw=1.4)
    ax.set_xticks(np.arange(len(mus)) + 0.5)
    ax.set_xticklabels([f"{m:.3f}" if i % 2 == 0 else "" for i, m in enumerate(mus)], rotation=90, fontsize=8)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ylab = []
    for c, tau, z in rows:
        lab = f"τ_min = {tau}   z = {z}"
        if c == "z0p1_smooth":
            lab += "  (原平台)"
        ylab.append(lab)
    ax.set_yticklabels(ylab, fontsize=9.5)
    ax.tick_params(length=0)
    ax.set_xlabel("常数 μ（进度权重）", color=INK2)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.085, ticks=[0, 5, 10, 15, 20])
    cb.set_label("20 圈里全程 |n| ≤ 0.12 m 的圈数", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("第一轮平台选择：|n| 线性罚款 z × 障碍下限 τ_min × 常数 μ（MPC 内部边界仍是 0.12 m；20 个调参起点 5000–5019，共 8200 圈）",
                 loc="left", pad=30)
    fig.text(0.125, -0.04, "橙框 = 从 μ=0.100 起连续每格 20/20 的一段。黑点 = 这一格里至少有一圈在“控制时刻”就已越过 0.12 m"
                           "（MPC 自己的计划就出界）；没有黑点的出界格，越界只发生在两个控制时刻之间。",
             color=INK2, fontsize=9.5, va="top")
    save(fig, "fig1_round1_heatmap.png")
    return dict(mus=mus, rows=[r[0] for r in rows],
                clean_top={c: clean_run({m: inside[(c, m)] for m in mus}, mus) for c, _, _ in rows},
                stepend_laps={c: int(S[i].sum()) for i, (c, _, _) in enumerate(rows)})


# =========================================================== figure 2: round 2, MPC-side bound
BOUNDS = [("z100_smooth", "0.12", BLUE), ("z100_smooth_b0p11", "0.11", ORANGE),
          ("z100_smooth_b0p10", "0.10", AQUA), ("z100_smooth_b0p09", "0.09", YELLOW)]


def fig2():
    recs = load("tune2_z100_smooth*_shard*of*")
    assert len(recs) == 4080
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["job"]["config"], r3(r["job"]["mu"]))].append(r)
    mus = sorted({k[1] for k in by})
    cnt = {(c, m): sum(x["track_012"] for x in by[(c, m)]) for c, _, _ in BOUNDS for m in mus}
    lap = {(c, m): float(np.mean([x["lap_time_interp_s"] for x in by[(c, m)]]))
           for c, _, _ in BOUNDS for m in mus if cnt[(c, m)] == 20}

    fig = plt.figure(figsize=(15, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 2.1], width_ratios=[1.75, 1], hspace=0.42, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    A = np.array([[cnt[(c, m)] for m in mus] for c, _, _ in BOUNDS], float)
    mesh = ax.pcolormesh(np.arange(len(mus) + 1), np.arange(len(BOUNDS) + 1), A, cmap=CMAP, vmin=0, vmax=20,
                         edgecolors=SURFACE, linewidth=1.0)
    ax.invert_yaxis()
    summary = {}
    for i, (c, nb, _) in enumerate(BOUNDS):
        top = clean_run({m: cnt[(c, m)] for m in mus}, mus)
        j = mus.index(top)
        ax.add_patch(Rectangle((0.06, i + 0.06), j + 0.88, 0.88, fill=False, ec=ORANGE, lw=2.2, zorder=3))
        best = min((m for m in mus if m <= top), key=lambda m: lap[(c, m)])
        summary[nb] = dict(ceiling=top, best_mu=best, best_lap=lap[(c, best)],
                           stepend_exits=int(sum(x["max_abs_n_step_end"] > 0.12 for k, v in by.items()
                                                 if k[0] == c for x in v)),
                           exits=int(sum(x["exit_012"] for k, v in by.items() if k[0] == c for x in v)))
        ax.text(len(mus) + 0.6, i + 0.5, f"到 {top:.3f}", va="center", ha="left", color=INK, fontsize=9.5)
    ax.set_xticks(np.arange(len(mus)) + 0.5)
    ax.set_xticklabels([f"{m:.3f}" if i % 2 == 0 else "" for i, m in enumerate(mus)], rotation=90, fontsize=8)
    ax.set_yticks(np.arange(len(BOUNDS)) + 0.5)
    ax.set_yticklabels([f"MPC 边界 n̄ = {nb}" + ("  (对照)" if nb == "0.12" else "") for _, nb, _ in BOUNDS])
    ax.tick_params(length=0)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.02, pad=0.06, ticks=[0, 10, 20])
    cb.set_label("界内圈数 / 20", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("(a) 第二轮：z = 100、τ_min = 1e-3，只改 MPC 内部的 |n| 边界 n̄；每格 = 20 个调参起点里全程 |n| ≤ 0.12 m 的圈数"
                 "（橙框 = 从 0.100 起连续 20/20）", loc="left")

    # (b) lap time of the 20/20 points
    bx = fig.add_subplot(gs[1, 0])
    for c, nb, col in BOUNDS:
        top = summary[nb]["ceiling"]
        seg = [m for m in mus if m <= top]
        bx.plot(seg, [lap[(c, m)] for m in seg], color=col, lw=2, marker="o", ms=4.5, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=0.8)
        isl = [m for m in mus if m > top and cnt[(c, m)] == 20]
        bx.scatter(isl, [lap[(c, m)] for m in isl], s=42, facecolors="none", edgecolors=col, linewidths=1.8,
                   zorder=3)
        off, ha = {"0.12": ((-6, -16), "right"), "0.11": ((6, -16), "left"),
                   "0.10": ((6, -4), "left"), "0.09": ((6, -4), "left")}[nb]
        if nb == "0.11":
            bx.annotate(f"n̄={nb}", (top, lap[(c, top)]), xytext=(0.178, 6.06), ha="left", textcoords="data",
                        color=INK, fontsize=9.5, fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=3))
        else:
            bx.annotate(f"n̄={nb}", (top, lap[(c, top)]), xytext=off, ha=ha,
                        textcoords="offset points", color=INK, fontsize=9.5, fontweight="bold")
        bx.plot([], [], color=col, lw=2, marker="o", ms=4.5, label=f"MPC 边界 n̄ = {nb}")
    bx.set_xlabel("常数 μ")
    bx.set_ylabel("平均圈时 [s]（只画 20/20 都在界内的 μ）")
    bx.set_title("(b) 圈时：实线 = 连续界内段；空心圈 = 上限以上偶尔又 20/20 的“孤岛” μ", loc="left")
    bx.set_xlim(0.095, 0.355)
    bx.legend(loc="upper right", fontsize=9)

    # (c) the trade-off in one scatter
    cx = fig.add_subplot(gs[1, 1])
    for _, nb, col in BOUNDS:
        s = summary[nb]
        cx.scatter([s["ceiling"]], [s["best_lap"]], s=110, color=col, edgecolors=SURFACE, linewidths=2, zorder=3)
        off = {"0.12": (-10, 8), "0.11": (-10, 8), "0.10": (-118, 6), "0.09": (-78, 8)}[nb]
        cx.annotate(f"n̄={nb}\nμ {s['best_mu']:.3f}, {s['best_lap']:.3f} s", (s["ceiling"], s["best_lap"]),
                    xytext=off, textcoords="offset points", color=INK, fontsize=9, va="bottom")
    cx.set_xlabel("连续界内的 μ 上限（0.005 网格）")
    cx.set_ylabel("连续段内最快的圈时 [s]")
    cx.set_xlim(0.175, 0.285)
    cx.set_ylim(5.72, 6.6)
    cx.text(0.98, 0.97, "越往右下越好：\n能用的 μ 更大、圈更快", transform=cx.transAxes, ha="right", va="top",
            color=MUTED, fontsize=9)
    cx.text(0.02, 0.03, "注：这里的上限是 0.005 网格、20 个调参起点上量的。\n阶段 2 在 n̄=0.10 上用 0.001 细扫（验证+测试 80 圈）\n"
            "发现 0.243 就 0/80，真正的连续上限是 0.242（见图 4）。",
            transform=cx.transAxes, ha="left", va="bottom", color=INK2, fontsize=8.5)
    cx.set_title("(c) 取舍：上限 vs 最快圈时", loc="left")
    save(fig, "fig2_round2_bound_tradeoff.png")
    return summary


# =========================================================== figure 3: inter-sample excursion
def fig3():
    d = json.loads((HERE / "substeps.json").read_text())
    for v in d.values():
        assert all(v["bitwise"].values()), v["bitwise"]
    panels = [("final_in", "final_out", "最终平台（MPC 边界 n̄ = 0.10），验证起点 7000", "0.10 m 最终 MPC 的内部边界"),
              ("b012_in", "b012_out", "对照：MPC 边界 n̄ = 0.12（第二轮对照组），调参起点 5000",
               "0.10 m（这一行的 MPC 不管它，只作参照）")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4), sharey=True)
    fig.subplots_adjust(hspace=0.55, wspace=0.06)
    for row, (kin, kout, rowtitle, lab10) in enumerate(panels):
        for col, key in enumerate((kin, kout)):
            ax = axes[row, col]
            v = d[key]
            a = np.array(v["substeps"])                   # steps x 6 x (s, n)
            ctrl_s = np.r_[a[:, 0, 0], a[-1, -1, 0]]
            ctrl_n = np.abs(np.r_[a[:, 0, 1], a[-1, -1, 1]])
            sub_s = np.r_[a[0, 0, 0], a[:, 1:, 0].ravel()]
            sub_n = np.abs(np.r_[a[0, 0, 1], a[:, 1:, 1].ravel()])
            ax.axvspan(7.75, 8.15, color="#f0efec", zorder=0, lw=0)
            ax.text(7.95, 0.153, "弯 D（κ = −4，半径 0.25 m）\nn < 0 = 弯道内侧", ha="center", va="top",
                    color=MUTED, fontsize=8.5)
            ax.axhline(0.12, color=INK, lw=1.1, zorder=1)
            ax.axhline(0.10, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.text(7.01, 0.1215, "0.12 m 赛道边界（判定线）", color=INK, fontsize=8.5, va="bottom")
            ax.text(7.01, 0.1015, lab10, color=INK2, fontsize=8.5, va="bottom")
            ax.plot(sub_s, sub_n, color=BLUE, lw=2, zorder=2, marker="o", ms=3.2,
                    label="子步（每 0.02 s 一个点；判定看这里）")
            out = sub_n > 0.12
            ax.scatter(sub_s[out], sub_n[out], s=40, color=ORANGE, edgecolors=SURFACE, linewidths=1, zorder=5,
                       label="越过 0.12 m 的子步")
            ax.scatter(ctrl_s, ctrl_n, s=58, color=INK, edgecolors=SURFACE, linewidths=1.5, zorder=4,
                       label="控制时刻（每 0.1 s；MPC 只在这些点上约束 n）")
            # the step that holds the peak
            win = (sub_s > 7.0) & (sub_s < 8.5)
            ipk = np.flatnonzero(win)[np.argmax(sub_n[win])]
            k = (ipk - 1) // 5                              # step index of that substep
            s0, s1 = a[k, 0, 0], a[k, -1, 0]
            ax.annotate(f"峰值 {sub_n[ipk]:.4f} m", (sub_s[ipk], sub_n[ipk]), xytext=(40, 9),
                        textcoords="offset points", color=INK, fontsize=9, fontweight="bold", va="center",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=4))
            ax.annotate("", (s1, 0.026), (s0, 0.026), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
            ax.text((s0 + s1) / 2, 0.022, f"峰值所在这一步：0.1 s 走了 {s1 - s0:.2f} m 弧长\n两端控制时刻 |n| = "
                    f"{abs(a[k, 0, 1]):.4f} / {abs(a[k, -1, 1]):.4f}", ha="center", va="top", color=INK2,
                    fontsize=8.5, zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none", alpha=0.9))
            inside = v["max_abs_n"] <= 0.12
            ax.set_title(f"μ = {v['mu']:.3f}：{'全程在界内' if inside else '出界'}，圈时 {v['lap_time']:.3f} s\n"
                         f"全圈最大 |n|：子步 {v['max_abs_n']:.4f}，控制时刻 {v['max_abs_n_step_end']:.4f}",
                         loc="left", fontsize=10, color=INK)
            ax.set_xlim(7.0, 8.5)
            ax.set_ylim(0, 0.155)
            ax.set_xlabel("弧长 s [m]")
            if col == 0:
                ax.set_ylabel("|n| 横向偏离中心线 [m]")
        axes[row, 0].text(0, 1.25, rowtitle, transform=axes[row, 0].transAxes, fontsize=11.5, fontweight="bold",
                          color=INK)
    h, lab = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005), fontsize=9.5)
    save(fig, "fig3_intersample_excursion.png")


# =========================================================== figure 4: final platform mu sweep
def fig4():
    recs = load("const_shard*of*") + load("const_ext_shard*of*")
    assert len(recs) == 6960
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        by[r3(r["job"]["mu"])][r["job"]["split"]].append(r)
    mus = sorted(by)
    allv = {m: by[m]["val"] + by[m]["test"] for m in mus}
    nin = {m: sum(x["track_012"] for x in allv[m]) for m in mus}
    nlap = {m: len(allv[m]) for m in mus}
    assert set(nlap.values()) == {80}
    safe_top = clean_run(nin, mus, full=80)
    first_bad = min(m for m in mus if m > safe_top)
    test_in = {m: [x["lap_time_interp_s"] for x in by[m]["test"] if x["track_012"]] for m in mus}
    test_out = {m: [x["lap_time_interp_s"] for x in by[m]["test"] if not x["track_012"] and x["completion"]]
                for m in mus}
    val_in = {m: [x["lap_time_interp_s"] for x in by[m]["val"] if x["track_012"]] for m in mus}
    safe = [m for m in mus if m <= safe_top]
    best_safe = min(safe, key=lambda m: (np.mean(val_in[m]), m))        # selection on validation
    islands = [m for m in mus if m > safe_top and nin[m] == 80]
    maxn = {m: max(x["max_abs_n"] for x in allv[m]) for m in mus}
    maxn_ctrl = {m: max(x["max_abs_n_step_end"] for x in allv[m]) for m in mus}
    val_sel = min(mus, key=lambda m: (-sum(x["track_012"] for x in by[m]["val"]),
                                      np.mean(val_in[m]) if val_in[m] else np.inf, m))

    fig, axes = plt.subplots(3, 2, figsize=(15, 11.5), sharex="col",
                             gridspec_kw=dict(width_ratios=[2.1, 1], hspace=0.16, wspace=0.12))
    zoom = (0.2375, 0.2615)
    axes[0, 0].set_ylim(-0.05, 1.1)
    for col in range(2):
        a0, a1, a2 = axes[:, col]
        for ax in (a0, a1, a2):
            ax.axvspan(0.0995, safe_top + 0.0004, color="#e6f0fc", zorder=0, lw=0)
        xs = [m for m in mus if (col == 0 or zoom[0] <= m <= zoom[1])]
        # row 1: inside fraction over 80 laps
        f = np.array([nin[m] / 80 for m in xs])
        a0.scatter(xs, f, s=30 if col else 18, color=[BLUE if v == 1 else ORANGE for v in f], zorder=3,
                   edgecolors=SURFACE, linewidths=0.6)
        a0.set_ylim(-0.04, 1.08)
        # row 2: max |n|
        a1.axhline(0.12, color=INK, lw=1.1)
        a1.axhline(0.10, color=INK2, lw=1.0, ls=(0, (4, 3)))
        a1.scatter(xs, [maxn_ctrl[m] for m in xs], s=14, marker="s", color=MUTED, zorder=2,
                   label="控制时刻的最大 |n|")
        a1.scatter(xs, [maxn[m] for m in xs], s=24 if col else 16,
                   color=[BLUE if maxn[m] <= 0.12 else ORANGE for m in xs], zorder=3, label="子步的最大 |n|（判定用）")
        a1.set_ylim(0.06, 0.16)
        # row 3: lap time on test
        full = [m for m in xs if len(test_in[m]) == 60]
        part = [m for m in xs if 0 < len(test_in[m]) < 60]
        outs = [m for m in xs if test_out[m]]
        a2.scatter(full, [np.mean(test_in[m]) for m in full], s=26 if col else 18, color=BLUE, zorder=3,
                   label="60/60 都在界内：平均圈时")
        a2.scatter(part, [np.mean(test_in[m]) for m in part], s=30 if col else 22, facecolors="none",
                   edgecolors=BLUE, linewidths=1.4, zorder=3, label="部分在界内：界内圈的平均圈时")
        a2.scatter(outs, [np.mean(test_out[m]) for m in outs], s=26 if col else 18, marker="x", color=ORANGE,
                   linewidths=1.5, zorder=3, label="出界圈的平均圈时（这些圈不合格）")
        a2.set_ylim(4.7, 7.45)
        for ax in (a0, a1, a2):
            if col == 1:
                ax.set_xlim(*zoom)
            else:
                ax.set_xlim(0.095, 0.455)
        a2.set_xlabel("常数 μ" + ("（放大 0.238–0.261，此段间隔 0.001）" if col else "（0.240–0.260 间隔 0.001，其余 0.005）"))
    a0, a1, a2 = axes[:, 0]
    a0.set_ylabel("界内比例\n（验证 20 + 测试 60 = 80 圈）")
    a1.set_ylabel("80 圈里最大的 |n| [m]")
    a2.set_ylabel("测试集平均圈时 [s]")
    a1.text(0.1, 0.1205, "0.12 赛道边界", fontsize=8.5, color=INK, va="bottom")
    a1.text(0.1, 0.1005, "0.10 MPC 内部边界", fontsize=8.5, color=INK2, va="bottom")
    a1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.98), fontsize=8.5, ncol=2)
    a2.legend(loc="upper right", fontsize=8.5)
    a0.text(0.105, 0.5, f"浅蓝底 = 安全区间 μ ∈ [0.100, {safe_top:.3f}]\n{len(safe)} 个常数 × 80 圈 = {len(safe) * 80} 圈全部在界内",
            fontsize=9.5, color=INK, va="center")
    a0.annotate(f"第一个出界的 μ = {first_bad:.3f}（0/80）", (first_bad, 0), xytext=(0.258, 0.64),
                textcoords="data", fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    hi = [x for x in islands if x >= 0.29]
    for grp in ([x for x in hi if x < 0.35], [x for x in hi if x >= 0.35]):
        if grp:
            a0.annotate(" / ".join(f"{m:.3f}" for m in grp), (np.mean(grp), 1.0), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    a0.text(0.452, 0.66, "0.243 以上是“筛子”：相邻 μ 在 0/80 和 80/80\n之间跳；蓝点（80/80）是孤立的“孤岛”",
            ha="right", fontsize=9, color=INK2)
    for m in islands:
        if m < 0.29:
            axes[0, 1].annotate(f"{m:.3f}", (m, 1.0), xytext=(0, 7), textcoords="offset points", ha="center",
                                fontsize=7.5, color=INK2, rotation=90)
    # best safe mu and the validation-selected constant
    bs_t = np.mean(test_in[best_safe])
    for ax in (axes[2, 0], axes[2, 1]):
        ax.scatter([best_safe], [bs_t], s=150, marker="*", color=INK, zorder=5, edgecolors=SURFACE, linewidths=1)
    axes[2, 0].annotate(f"安全区间里最快：μ = {best_safe:.3f}\n验证 {np.mean(val_in[best_safe]):.3f} s，测试 {bs_t:.3f} s（60/60）",
                        (best_safe, bs_t), xytext=(0.12, 5.45), textcoords="data", fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    vs = val_sel
    axes[2, 0].annotate(f"按验证集规则在全部 87 个里选出 μ = {vs:.3f}\n验证 20/20 {np.mean(val_in[vs]):.3f} s，"
                        f"测试只有 {len(test_in[vs])}/60", (vs, np.mean(test_in[vs])), xytext=(0.272, 6.38),
                        textcoords="data", fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    axes[0, 1].set_title("放大：安全区间的上端", loc="left", pad=34)
    axes[0, 0].set_title("全范围", loc="left", pad=34)
    fig.suptitle("最终平台（z = 100，τ_min = 1e-3，MPC 边界 0.10）上的常数 μ 扫描：87 个 μ × 80 圈"
                 "（验证 7000–7019 + 测试 8100–8159）= 6960 个正式圈", x=0.075, y=0.965, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    save(fig, "fig4_final_platform_mu_sweep.png")
    return dict(safe_top=safe_top, first_bad=first_bad, n_safe=len(safe), best_safe=best_safe,
                best_safe_val=float(np.mean(val_in[best_safe])), best_safe_test=float(bs_t),
                best_safe_maxn=maxn[best_safe], islands=islands, val_selected=vs,
                val_selected_test_in=len(test_in[vs]), maxn_safe=max(maxn[m] for m in safe),
                maxn_ctrl_all=max(maxn_ctrl.values()),
                fastest_80of80=min((m for m in mus if nin[m] == 80), key=lambda m: np.mean(test_in[m])))


# =========================================================== figure 5: why the sieve (node placement)
def fig5():
    """node_phase.json: 76 val laps (starts 7000, 7005) re-driven by node_phase_probe.py, each bitwise
    equal to its formal record; x = arc length of the control step that holds the corner-D peak."""
    d = json.loads((HERE / "node_phase.json").read_text())
    assert len(d) == 76 and all(x["bitwise"] for x in d)
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.axvspan(0.395, 0.405, color="#f0efec", lw=0, zorder=0)
    ax.text(0.407, 0.106, "灰带：弯 D 中心线长 0.40 m\n（s 7.75–8.15）", ha="left", va="bottom", color=MUTED, fontsize=8.5)
    ax.axhline(0.12, color=INK, lw=1.1)
    ax.axhline(0.10, color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax.text(0.181, 0.1205, "0.12 m 赛道边界", color=INK, fontsize=8.5, va="bottom")
    ax.text(0.181, 0.1005, "0.10 m MPC 内部边界", color=INK2, fontsize=8.5, va="bottom")
    groups = collections.defaultdict(list)
    for x in d:
        groups[(round(x["peak_step_len"] / 0.005) * 0.005, round(x["window_peak"], 3), x["track"])].append(x)
    for (L, pk, ok), xs in groups.items():
        ax.scatter([np.mean([x["peak_step_len"] for x in xs])], [np.mean([x["window_peak"] for x in xs])],
                   s=24 + 22 * len(xs), color=BLUE if ok else ORANGE, edgecolors=SURFACE, linewidths=1.2, zorder=3)

    def mus_of(sel):
        return sorted({x["mu"] for x in d if sel(x)})

    def compress(ms):
        out, run = [], [ms[0]]
        for m in ms[1:]:
            step = 0.001 if run[-1] >= 0.2405 else 0.005
            if abs(m - run[-1] - step) < 1e-9 and m <= 0.2605:
                run.append(m)
            else:
                out.append(run); run = [m]
        out.append(run)
        return "、".join(f"{r[0]:.3f}" if len(r) == 1 else f"{r[0]:.3f}–{r[-1]:.3f}" for r in out)

    labels = [
        (lambda x: x["peak_step_len"] < 0.3, (0.185, 0.072), "弯里有控制时刻（这一步 0.19–0.25 m）：全部在界内\nμ = "),
        (lambda x: 0.3 < x["peak_step_len"] < 0.37, (0.268, 0.087), "步长 0.32–0.34 m：峰值 0.112，仍在界内\nμ = "),
        (lambda x: 0.37 < x["peak_step_len"] < 0.42, (0.300, 0.142), "一步跨过整个弯（≈0.40 m）：峰值 0.1326–0.1331，出界\nμ = "),
        (lambda x: x["peak_step_len"] > 0.42, (0.345, 0.150), "0.45 m：峰值 0.1451，出界\nμ = "),
    ]
    for sel, xy, head in labels:
        ms = mus_of(sel)
        n = sum(sel(x) for x in d)
        body = compress(ms)
        if len(body) > 60:
            cut = body[:60].rfind("、")
            body = body[:cut] + "、\n      " + body[cut + 1:]
        ax.text(*xy, f"{head}{body}（{n} 圈）", fontsize=8.5, color=INK, va="center")
    ax.set_xlabel("峰值所在的那一个控制步（0.1 s）沿弧长 s 走了多远 [m]")
    ax.set_ylabel("弯 D 附近（s 7.6–8.4）子步 |n| 的峰值 [m]")
    ax.set_xlim(0.18, 0.47)
    ax.set_ylim(0.06, 0.158)
    ax.scatter([], [], s=60, color=BLUE, label="全程在界内（track_012 合格）")
    ax.scatter([], [], s=60, color=ORANGE, label="出界")
    ax.legend(loc="upper left", fontsize=9)
    ax.text(0.465, 0.064, "μ = 0.310 两个起点不同：7000 在界内（0.34 m 一步），7005 出界（0.40 m 一步）",
            ha="right", va="bottom", color=INK2, fontsize=8.5)
    ax.set_title("为什么 0.243 以上是“筛子”：出界与否几乎只取决于控制时刻落在弯 D 的哪里\n"
                 "最终平台，验证起点 7000、7005 × 38 个 μ = 76 圈（笔记本重放，每圈与正式记录逐位一致）；点越大 = 重合的圈越多",
                 loc="left")
    save(fig, "fig5_why_sieve_node_placement.png")


if __name__ == "__main__":
    out = dict(fig1=fig1(), fig2=fig2(), fig4=fig4())
    fig3()
    fig5()
    (HERE / "numbers.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
