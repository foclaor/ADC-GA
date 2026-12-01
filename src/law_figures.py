"""Paper 4 - experiments & results chapter figures (matplotlib >=300 dpi, SVG+PNG)
Data sources: archive_law_data/*.csv (historical archive) + results/higfa_raw.csv + results/ablate_recipe_raw.csv.

Fig.2 threshold-effect scatter | Fig.3 dose-accuracy single peak | Fig.4 pool-capacity cap (dual axis)
Fig.5 budget-dominance scatter + rho | Fig.6 main comparison table (incl. HiGFA) | Fig.7 generation viz
Fig.8 recipe ablation bars | Fig.9 causal counterfactual
(Fig.1 pipeline flow chart is delivered separately as draw.io XML)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = os.path.join(HERE, "archive_law_data")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
DPI = 320
CB = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3"]


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("[fig]", name)


def fig2():
    d = pd.read_csv(os.path.join(ARCH, "ed1_threshold.csv"))
    fig, ax = plt.subplots(figsize=(6, 4.2))
    lo = d[d.base < 0.19]; hi = d[d.base >= 0.19]
    ax.scatter(lo.base, lo.best_gain, s=70, c=CB[3], label="base < 0.19", zorder=3)
    ax.scatter(hi.base, hi.best_gain, s=70, c=CB[0], label="base ≥ 0.19", zorder=3)
    ax.axvline(0.19, ls="--", c="grey", lw=1, label="threshold 0.19")
    ax.axhline(0, ls=":", c="k", lw=1)
    if len(d) >= 3:
        z = np.polyfit(d.base, d.best_gain, 1)
        xs = np.linspace(d.base.min(), d.base.max(), 50)
        ax.plot(xs, np.polyval(z, xs), c="grey", lw=1, alpha=.7)
    for _, r in d.iterrows():
        ax.annotate(r.cell.split(":")[0][:6], (r.base, r.best_gain), fontsize=6,
                    xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("base accuracy (real-only)"); ax.set_ylabel("best augmentation gain")
    ax.set_title("Fig.2 Threshold effect: gain vs base")
    ax.legend(fontsize=8); fig.tight_layout(); save(fig, "fig2_threshold")


def fig3():
    d = pd.read_csv(os.path.join(ARCH, "ed2_dose_curve.csv")).set_index("cell")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, c in enumerate(d.index):
        y = d.loc[c].astype(float)
        ax.plot(y.index, y.values, marker="o", ms=3, lw=1.2, color=CB[i % len(CB)], label=c)
    ax.axvspan(1.1, 1.4, color="#55A868", alpha=.12, label="peak band 1.1–1.4")
    # new HiGFA as the method reference at this dose band (6-cell mean)
    h = os.path.join(HERE, "results", "higfa_report.md")
    if os.path.exists(h):
        for ln in open(h, encoding="utf-8"):
            if ln.startswith("| HiGFA") or "HiGFA (faithful reproduction)" in ln:
                v = ln.strip("|\n").split("|")[-1].strip().strip("*")
                try:
                    ax.axhline(float(v), ls="--", c=CB[3], lw=1.4,
                               label=f"HiGFA 6-cell mean {v}")
                except ValueError:
                    pass
                break
    ax.axvline(1.6, ls=":", c="k", lw=1, label="collapse 1.6")
    ax.set_xlabel("dose (synthetic / real)"); ax.set_ylabel("accuracy")
    ax.set_title("Fig.3 Dose–accuracy single-peak")
    ax.legend(fontsize=6, ncol=2); fig.tight_layout(); save(fig, "fig3_dose_curve")


def fig4():
    cap = pd.read_csv(os.path.join(ARCH, "ed4_capacity.csv")).set_index("cell")
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for i, c in enumerate(cap.index):
        y = cap.loc[c].astype(float)
        ax.plot(y.index, y.values, marker="s", ms=3, lw=1.2, color=CB[i % len(CB)], label=c)
    ax.set_xlabel("frac (relative to POOL capacity)"); ax.set_ylabel("accuracy")
    ax.set_title("Fig.4 Pool-capacity capping (frac semantics)")
    ax2 = ax.twinx()
    fr = np.array([0, .25, .5, .75, 1.0])
    ax2.plot(fr, 0.4 * fr, c="k", ls="--", lw=1.2, label="effective dose ≈ 0.4·frac")
    ax2.set_ylabel("effective dose (×n_train)", color="k")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    ax2.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); save(fig, "fig4_capacity")


def fig5():
    d = pd.read_csv(os.path.join(ARCH, "ed5_budget.csv"))
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(d.n_shots, d.best_dose, s=70, c=CB[0], zorder=3)
    r, p = stats.spearmanr(d.n_shots, d.best_dose)
    for _, r_ in d.iterrows():
        ax.annotate(r_.cell.split(":")[0][:6], (r_.n_shots, r_.best_dose), fontsize=6,
                    xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("n_shots (per class)"); ax.set_ylabel("best dose")
    ax.set_title(f"Fig.5 Budget dominance: best dose vs n_shots\nSpearman ρ={r:+.3f}, p={p:.3f}")
    fig.tight_layout(); save(fig, "fig5_budget")


def fig9():
    d = pd.read_csv(os.path.join(ARCH, "ec2_counterfactual.csv"))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    x = np.arange(len(d))
    ax.bar(x, d.delta, yerr=None, color=[CB[3] if (v > 0 and p < .05) else CB[0]
                                         for v, p in zip(d.delta, d.p)], width=.55)
    for i, r in d.iterrows():
        ax.annotate(f"p={r.p:.1e}\nn={int(r.n)}", (i, r.delta), ha="center", fontsize=7,
                    xytext=(0, 4 if r.delta > 0 else -14), textcoords="offset points")
    ax.axhline(0, c="k", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(["CF-A\n(high dose)", "CF-B\n(default dose)",
                                          "CF-C\n(capped pool)"][:len(d)], fontsize=8)
    ax.set_ylabel("Δ (law-policy − counterfactual)")
    ax.set_title("Fig.9 Causal counterfactuals (violate a law → degrade)")
    ax.set_ylim(min(-0.005, d.delta.min() * 1.6), d.delta.max() * 1.5)
    fig.tight_layout(); save(fig, "fig9_counterfactual")


def _cell_means(d, arm, cells):
    k = "arm" if "arm" in d.columns else "method"
    sub = d[d[k] == arm]
    g = sub.groupby("cell").acc.mean()
    return [float(g.get(c, np.nan)) for c in cells]


def fig6():
    """Main comparison table (fresh 300-319, strictly equal budget 1.4n) - v21 update: includes 2 new entries.
    Data sources: baseline_sota_raw.csv (existing external) + fair_final_raw.csv (ours) +
    cand_baselines_raw.csv (v21 candidates).
    Per protocol: SaSPA / HiGFA / BLIP excluded.
    """
    cells = ["dtd:40x2", "cifar100:100x5", "flowers102:102x2", "pets:37x2",
             "yinpian:65x2:t1", "lc25000:5x5"]
    base = pd.read_csv(os.path.join(HERE, "baseline_sota_raw.csv"))
    fair = pd.read_csv(os.path.join(HERE, "fair_final_raw.csv"))
    candf = os.path.join(HERE, "cand_baselines_raw.csv")
    if not os.path.exists(candf):
        print("[fig6] skip (cand_baselines_raw.csv not generated)"); return
    cand = pd.read_csv(candf)

    ours = _cell_means(fair, "ours", cells)
    ext = [
        ("DisCL (ICCV'25)", _cell_means(base, "discl", cells)),
        ("DiffuseMix (CVPR'24) *new", _cell_means(cand, "diffusemix", cells)),   # v21 faithful reproduction
        ("DA-Fusion (2023)", _cell_means(base, "dafusion", cells)),
        ("RG (2022)", _cell_means(base, "rg", cells)),
        ("DiFF-II (CVPR'25) *new", _cell_means(cand, "diffii", cells)),
        ("Diff-Mix (CVPR'24)", _cell_means(base, "diffmix", cells)),
    ]
    ext.sort(key=lambda e: -np.nanmean(e[1]))
    rows = [("Ours (gen d1.4)", ours)] + ext

    hdr = ["Method"] + [c.split(":")[0] for c in cells] + ["6-cell mean"]
    data = []
    for nm, ms in rows:
        data.append([nm] + ["-" if not np.isfinite(x) else f"{x:.4f}" for x in ms] +
                    [f"{np.nanmean(ms):.4f}"])
    fig, ax = plt.subplots(figsize=(1.25 * len(hdr), 0.42 * (len(data) + 2) + 0.7))
    ax.axis("off")
    tb = ax.table(cellText=data, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.35)
    for j in range(len(hdr)):                       # bold the ours row
        tb[(1, j)].set_text_props(fontweight="bold")
    ax.set_title("Fig.6 Main comparison (fresh 300-319, equal budget 1.4x; *new = v21 selected)\n"
                 "SaSPA / HiGFA excluded per protocol", pad=14, fontsize=10)
    fig.tight_layout(); save(fig, "fig6_main_table")



def fig8():
    p = os.path.join(HERE, "results", "ablate_recipe_raw.csv")
    if not os.path.exists(p):
        print("[fig8] skip (ablate not generated)"); return
    d = pd.read_csv(p)
    m = d.groupby(["arm", "cell"]).acc.mean().groupby("arm").mean()
    order = [a for a in ["full", "nofilter", "steps20", "steps50", "no_interleave"] if a in m.index]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(range(len(order)), [m[a] for a in order], color=[CB[2]] + [CB[0]] * (len(order) - 1))
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=8, rotation=15)
    ax.set_ylabel("6-cell mean accuracy")
    ax.set_title("Fig.8 Recipe component ablation")
    fig.tight_layout(); save(fig, "fig8_ablation")


if __name__ == "__main__":
    fig2(); fig3(); fig4(); fig5(); fig9(); fig6(); fig8()
    print("done ->", FIG)
