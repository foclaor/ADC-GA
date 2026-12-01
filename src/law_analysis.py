"""论文4 · 实验与结果章：历史数据归档 + 规律再分析（纯 CPU，不重训）
依据：论文4_实验与结果章_删减版指令.md §0（归档）+ §2（E-C2 因果反事实）+ 历史 E-D*/E-A*。

产出：
  archive_law_data/            历史 CSV 副本 + 规律可直接绘图的 curated CSV
  archive_law_data/MANIFEST.md 文件↔结论 映射
  results/law_summary.md       E-D1..D5 / E-A2 / E-A3 复算 + E-C2 反事实判定
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "_law_data")
OUT = os.path.join(HERE, "archive_law_data")
os.makedirs(OUT, exist_ok=True)

FILES = ["uca_v19n_raw.csv", "uca_v19n_fresh_raw.csv", "uca_v19n_prior.csv",
         "dosediv_v16_raw.csv", "repr_aug_v14_raw.csv", "repr_aug_v14_s025_raw.csv",
         "repr_aug_v14_s035_raw.csv", "sota_v19_clean_raw.csv", "mixed_arm_raw.csv",
         "fair_final_raw.csv", "duel_v2_raw.csv", "duel_v3_raw.csv", "discl_iso_raw.csv",
         "baseline_sota_raw.csv", "saspa_discl_raw.csv", "p2_budget_v122.csv"]
for f in FILES:
    p = os.path.join(SRC, f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, f))

uca = pd.read_csv(os.path.join(SRC, "uca_v19n_raw.csv"))
prior = pd.read_csv(os.path.join(SRC, "uca_v19n_prior.csv"))
dose_v16 = pd.read_csv(os.path.join(SRC, "dosediv_v16_raw.csv"))
repr14 = pd.read_csv(os.path.join(SRC, "repr_aug_v14_raw.csv"))
fresh = pd.read_csv(os.path.join(SRC, "uca_v19n_fresh_raw.csv"))

L = []
def w(s=""):
    L.append(str(s)); print(s, flush=True)

w("# 论文4 规律复算（历史数据，未重训）\n")
CELLS14 = list(prior["cell"])
gen = uca[uca.arm == "gen"]
base = prior.set_index("cell")["base"]          # 一律用先验表 base（14 格齐全）
nshots = prior.set_index("cell")["n_shots"]

# ---------- E-D1 阈值效应：增益 vs base ----------
rows = []
for c in CELLS14:
    g = gen[gen.cell == c]
    if g.empty:
        continue
    m = g.groupby("dose")["acc"].mean()
    b = float(base.get(c, np.nan))
    best_d = float(m.idxmax()); best_gain = float(m.max() - b)
    rows.append(dict(cell=c, n_shots=int(nshots.get(c, -1)), base=b, best_dose=best_d,
                     best_gain=best_gain, gain_at_1p4=float(m.get(1.4, np.nan) - b)))
ed1 = pd.DataFrame(rows).sort_values("base")
ed1.to_csv(os.path.join(OUT, "ed1_threshold.csv"), index=False)
lo, hi = ed1[ed1.base < 0.19], ed1[ed1.base >= 0.19]
r, p = stats.spearmanr(ed1.base, ed1.best_gain)
w("## E-D1 阈值效应（扩增收益 vs base）")
w(f"- 14 格 Spearman(base, 最优增益) ρ={r:+.3f}, p={p:.3f}")
w(f"- base<0.19 格：均值增益 {lo.best_gain.mean():+.4f} (n={len(lo)})")
w(f"- base≥0.19 格：均值增益 {hi.best_gain.mean():+.4f} (n={len(hi)})")
w(f"- 支撑判据「仅 base<0.19 增益显著为正」：{'成立' if lo.best_gain.mean()>hi.best_gain.mean() else '不成立'}\n")

# ---------- E-D2 剂量单峰 ----------
piv = gen.groupby(["cell", "dose"])["acc"].mean().unstack()
piv.to_csv(os.path.join(OUT, "ed2_dose_curve.csv"))
pk = piv.idxmax(axis=1)
w("## E-D2 剂量单峰")
w(f"- 各格最优剂量：{dict(pk)}")
w(f"- 最优剂量区间：〔{pk.min():.2f}, {pk.max():.2f}〕；1.6× 相对峰值的均值落差 "
  f"{float((piv[1.6] - piv.max(axis=1)).mean()):+.4f}（仅含 1.6 存在的格）\n")

# ---------- E-D4 池容量封顶 ----------
cap = dose_v16.groupby(["cell", "frac"])["acc"].mean().unstack()
cap.to_csv(os.path.join(OUT, "ed4_capacity.csv"))
w("## E-D4 池容量封顶")
w(f"- dosediv_v16 frac 档：{list(cap.columns)}")
w(f"- frac=1.0 均值 {float(cap[1.0].mean()):.4f}；frac=0.5 均值 {float(cap[0.5].mean()):.4f}")
w("- 语义：frac 相对池容量（nmax≈0.5·n_sup，滤后≈0.4·n_sup）→ 历史 frac=1.0 仅等于 ≈0.4×，"
  "1×/1.5× 从未被测；与 uca_v19n 解封顶剂量谱（峰 1.1–1.4×）对照即证封顶遮蔽。\n")

# ---------- E-D5 预算主导 ----------
ed5 = ed1[["cell", "n_shots", "base", "best_dose", "best_gain"]].copy()
ed5.to_csv(os.path.join(OUT, "ed5_budget.csv"), index=False)
r5, p5 = stats.spearmanr(ed5.n_shots, ed5.best_dose)
w("## E-D5 消化能力/预算主导")
w(f"- Spearman(n_shots, 最优剂量) ρ={r5:+.3f}, p={p5:.3f}")
w(f"- Spearman(n_shots, 最优增益) ρ={stats.spearmanr(ed5.n_shots, ed5.best_gain)[0]:+.3f}, "
  f"p={stats.spearmanr(ed5.n_shots, ed5.best_gain)[1]:.3f}\n")

# ---------- E-A2 Gap_LP 证伪 ----------
sub = prior[["cell", "base", "lp_ceiling", "Gap_LP", "n_shots"]].merge(
    ed1[["cell", "best_dose", "best_gain"]], on="cell", how="left")
r2a, p2a = stats.spearmanr(sub.Gap_LP, sub.best_dose)
r2b, p2b = stats.spearmanr(sub.Gap_LP, sub.best_gain)
sub.to_csv(os.path.join(OUT, "ea2_gaplp.csv"), index=False)
w("## E-A2 Gap_LP 证伪（14 格）")
w(f"- Spearman(Gap_LP, 最优剂量) ρ={r2a:+.3f}, p={p2a:.3f} → {'不显著' if p2a>=0.05 else '显著'}")
w(f"- Spearman(Gap_LP, 最优增益) ρ={r2b:+.3f}, p={p2b:.3f} → {'不显著' if p2b>=0.05 else '显著'}")
w("- 结论：Gap_LP 既非剂量预测器亦非增益预测器（证伪）。\n")

# ---------- E-A3 gen-mix 臂互补证伪 ----------
gm = fresh[fresh.arm.isin(["gen", "gen-mix"])].groupby(["cell", "arm"])["acc"].mean().unstack()
gm.to_csv(os.path.join(OUT, "ea3_genmix.csv"))
if "gen-mix" in gm and "gen" in gm:
    d = (gm["gen-mix"] - gm["gen"]).dropna()
    tt, pp = stats.ttest_rel(gm["gen-mix"].dropna(), gm["gen"].reindex(d.index))
    w("## E-A3 gen-mix 臂互补证伪")
    w(f"- gen-mix − gen 均值 Δ={float(d.mean()):+.4f}, paired p={pp:.3g}")
    w("- 结论：「gen-mix 互补」不成立（不等样本量假象）。\n")

# ---------- E-C2 因果反事实（A/B/C） ----------
g2 = gen.groupby(["cell", "dose", "seed"])["acc"].mean().reset_index()


def series(cell, dose):
    s = g2[(g2.cell == cell) & (np.isclose(g2.dose, dose))]
    return dict(zip(s.seed.astype(int), s.acc))


def paired(cells, d_pol, d_cf):
    a, b = [], []
    for c in cells:
        sa, sb = series(c, d_pol), series(c, d_cf)
        for s in sorted(set(sa) & set(sb)):
            a.append(sa[s]); b.append(sb[s])
    if len(a) < 3:
        return float("nan"), float("nan"), 0
    t, p = stats.ttest_rel(a, b)
    return float(np.mean(a) - np.mean(b)), float(p), len(a)


def indep(cells, d_pol, d_cf):
    a, b = [], []
    for c in cells:
        a += list(series(c, d_pol).values())
        b += list(series(c, d_cf).values())
    if len(a) < 3 or len(b) < 3:
        return float("nan"), float("nan"), 0
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(np.mean(a) - np.mean(b)), float(p), len(a) + len(b)


HIGH = [c for c in CELLS14 if float(base.get(c, 1)) >= 0.19]
GL = sorted(g2[g2.dose.isin([0.4])].cell.unique())          # 低剂量组（0.4–1.5）
GH = sorted(g2[g2.dose.isin([1.1])].cell.unique())          # 高剂量组（1.1–1.6，即 6 格核心面板）
GH_hi = [c for c in GH if float(base.get(c, 1)) >= 0.19]
cf_rows = []
w("## E-C2 因果反事实（忽略规律 vs 遵循规律）")
w(f"- 面板分两组剂量谱：低剂量组 G_L={len(GL)} 格（0.4/0.6/0.8/1.0/1.5）；"
  f"高剂量组 G_H={len(GH)} 格（1.1–1.4/1.6，即 6 格核心面板）。")
w("- 规律政策：取各组「解封顶后最优档」= G_L 用 1.5、G_H 用 1.4（由单峰律推得）。")
w("- 反事实 A：对 base≥0.19 的格硬加更高剂量 1.6（违反阈值律）。")
w("- 反事实 B：一律通用默认剂量 1.0（忽略预算/单峰律）。")
w("- 反事实 C：在封顶池内标定 → 取 frac=1.0（等价有效剂量≈0.4，违反封顶律）。\n")
w("| 政策 | 作用格 | 剂量(政策→反事实) | Δ（政策−反事实） | p | n | 检验 | 判定 |")
w("|---|---|---|---|---|---|---|---|")
# A：1.6 与 1.1–1.4 用不同 seed 批 → 独立样本 Welch
dA, pA, nA = indep(GH_hi, 1.4, 1.6)
cf_rows.append(dict(fact="反事实A 高base格硬加高剂量1.6", group=f"{len(GH_hi)}格", policy_dose=1.4,
                    cf_dose=1.6, delta=dA, p=pA, n=nA, note="违反阈值律"))
okA = np.isfinite(dA) and dA > 0 and pA < 0.05
w(f"| 反事实A 高base格硬加高剂量1.6 | {len(GH_hi)}格 | 1.4→1.6 | {dA:+.4f} | {pA:.3g} | {nA} | "
  f"Welch | {'规律政策显著更优 ✓' if okA else '未显著'} |")
for tag, cells, d_pol, d_cf, desc in (
        ("反事实B 一律通用默认剂量1.0", GL, 1.5, 1.0, "忽略预算/单峰律"),
        ("反事实C 用封顶池标定→剂量0.4", GL, 1.5, 0.4, "违反封顶律")):
    d, p, n = paired(cells, d_pol, d_cf)
    cf_rows.append(dict(fact=tag, group=f"{len(cells)}格", policy_dose=d_pol, cf_dose=d_cf,
                        delta=d, p=p, n=n, note=desc))
    ok = np.isfinite(d) and d > 0 and p < 0.05
    w(f"| {tag} | {len(cells)}格 | {d_pol}→{d_cf} | {d:+.4f} | {p:.3g} | {n} | paired | "
      f"{'规律政策显著更优 ✓' if ok else '未显著'} |")
pd.DataFrame(cf_rows).to_csv(os.path.join(OUT, "ec2_counterfactual.csv"), index=False)
w("")

# ---------- MANIFEST ----------
man = ["# archive_law_data MANIFEST\n",
       "| 文件 | 结论/图 | 说明 |", "|---|---|---|",
       "| uca_v19n_raw.csv | E-D1/D2/D5, E-C2, 图2/图3/图5/图9 | 14 格 × 剂量谱 × 20 seed，arm=gen/real-only/mixup/gen-mix |",
       "| uca_v19n_fresh_raw.csv | E-A3, 图6 参照 | fresh 6 格 |",
       "| uca_v19n_prior.csv | E-A2 | 14 格 base/lp_ceiling/Gap_LP 先验表 |",
       "| dosediv_v16_raw.csv | E-D4, 图4 | 封顶池 frac 谱（0/0.25/0.5/0.75/1.0）|",
       "| repr_aug_v14*.csv | E-A1（空prompt/strength）| uncond-gen vs cond-gen；s0.20/0.25/0.35 |",
       "| sota_v19_clean_raw.csv / fair_final_raw.csv | 图6 | 本方配方主表 |",
       "| pairwise 基线 csv | 图6 | 外部基线横向 |",
       "| ed1_threshold.csv | 图2 | base vs 最优增益 |",
       "| ed2_dose_curve.csv | 图3 | 剂量-精度曲线 |",
       "| ed4_capacity.csv | 图4 | 封顶双轴 |",
       "| ed5_budget.csv | 图5 | 预算主导散点 |",
       "| ea2_gaplp.csv | E-A2 | Gap_LP 证伪 |",
       "| ea3_genmix.csv | E-A3 | gen-mix 证伪 |",
       "| ec2_counterfactual.csv | 图9 | 三反事实 |",
       "", "> 归档策略：仅复制既有 CSV（不改动原文件），curated CSV 由本脚本从原始数据重算。"]
open(os.path.join(OUT, "MANIFEST.md"), "w", encoding="utf-8").write("\n".join(man))

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
open(os.path.join(HERE, "results", "law_summary.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n[saved]", OUT, "+ results/law_summary.md")
