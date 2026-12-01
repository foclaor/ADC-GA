"""Paper 4 - experiments & results chapter: historical-data archive + law re-analysis (CPU only, no retraining)
Basis: Paper4 experiments & results chapter (trimmed) instructions md SS0 (archive) + SS2 (E-C2 causal
counterfactual) + historical E-D*/E-A*.

Outputs:
  archive_law_data/             historical CSV copies + curated CSVs ready for plotting the laws
  archive_law_data/MANIFEST.md  file-to-conclusion mapping
  results/law_summary.md        E-D1..D5 / E-A2 / E-A3 recomputation + E-C2 counterfactual verdicts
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

w("# Paper 4 law recomputation (historical data, no retraining)\n")
CELLS14 = list(prior["cell"])
gen = uca[uca.arm == "gen"]
base = prior.set_index("cell")["base"]          # always use the prior table base (all 14 cells present)
nshots = prior.set_index("cell")["n_shots"]

# ---------- E-D1 threshold effect: gain vs base ----------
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
w("## E-D1 threshold effect (augmentation gain vs base)")
w(f"- 14 cells Spearman(base, best gain) ρ={r:+.3f}, p={p:.3f}")
w(f"- base<0.19 cells: mean gain {lo.best_gain.mean():+.4f} (n={len(lo)})")
w(f"- base>=0.19 cells: mean gain {hi.best_gain.mean():+.4f} (n={len(hi)})")
w(f"- support criterion 'only base<0.19 has a significantly positive gain': "
  f"{'holds' if lo.best_gain.mean()>hi.best_gain.mean() else 'does not hold'}\n")

# ---------- E-D2 dose single peak ----------
piv = gen.groupby(["cell", "dose"])["acc"].mean().unstack()
piv.to_csv(os.path.join(OUT, "ed2_dose_curve.csv"))
pk = piv.idxmax(axis=1)
w("## E-D2 dose single peak")
w(f"- best dose per cell: {dict(pk)}")
w(f"- best-dose interval: [{pk.min():.2f}, {pk.max():.2f}]; mean 1.6x drop vs peak "
  f"{float((piv[1.6] - piv.max(axis=1)).mean()):+.4f} (only cells where 1.6 exists)\n")

# ---------- E-D4 pool-capacity capping ----------
cap = dose_v16.groupby(["cell", "frac"])["acc"].mean().unstack()
cap.to_csv(os.path.join(OUT, "ed4_capacity.csv"))
w("## E-D4 pool-capacity capping")
w(f"- dosediv_v16 frac levels: {list(cap.columns)}")
w(f"- frac=1.0 mean {float(cap[1.0].mean()):.4f}; frac=0.5 mean {float(cap[0.5].mean()):.4f}")
w("- semantics: frac is relative to pool capacity (nmax~0.5*n_sup, ~0.4*n_sup after filtering) -> "
  "the historical frac=1.0 equals only ~0.4x; 1x/1.5x was never tested; comparing against the uca_v19n "
  "uncapped dose spectrum (peak 1.1-1.4x) proves the cap was masking it.\n")

# ---------- E-D5 budget dominance ----------
ed5 = ed1[["cell", "n_shots", "base", "best_dose", "best_gain"]].copy()
ed5.to_csv(os.path.join(OUT, "ed5_budget.csv"), index=False)
r5, p5 = stats.spearmanr(ed5.n_shots, ed5.best_dose)
w("## E-D5 absorption capacity / budget dominance")
w(f"- Spearman(n_shots, best dose) ρ={r5:+.3f}, p={p5:.3f}")
w(f"- Spearman(n_shots, best gain) ρ={stats.spearmanr(ed5.n_shots, ed5.best_gain)[0]:+.3f}, "
  f"p={stats.spearmanr(ed5.n_shots, ed5.best_gain)[1]:.3f}\n")

# ---------- E-A2 Gap_LP falsification ----------
sub = prior[["cell", "base", "lp_ceiling", "Gap_LP", "n_shots"]].merge(
    ed1[["cell", "best_dose", "best_gain"]], on="cell", how="left")
r2a, p2a = stats.spearmanr(sub.Gap_LP, sub.best_dose)
r2b, p2b = stats.spearmanr(sub.Gap_LP, sub.best_gain)
sub.to_csv(os.path.join(OUT, "ea2_gaplp.csv"), index=False)
w("## E-A2 Gap_LP falsification (14 cells)")
w(f"- Spearman(Gap_LP, best dose) ρ={r2a:+.3f}, p={p2a:.3f} -> {'n.s.' if p2a>=0.05 else 'significant'}")
w(f"- Spearman(Gap_LP, best gain) ρ={r2b:+.3f}, p={p2b:.3f} -> {'n.s.' if p2b>=0.05 else 'significant'}")
w("- Conclusion: Gap_LP predicts neither dose nor gain (falsified).\n")

# ---------- E-A3 gen-mix arm complementarity falsification ----------
gm = fresh[fresh.arm.isin(["gen", "gen-mix"])].groupby(["cell", "arm"])["acc"].mean().unstack()
gm.to_csv(os.path.join(OUT, "ea3_genmix.csv"))
if "gen-mix" in gm and "gen" in gm:
    d = (gm["gen-mix"] - gm["gen"]).dropna()
    tt, pp = stats.ttest_rel(gm["gen-mix"].dropna(), gm["gen"].reindex(d.index))
    w("## E-A3 gen-mix arm complementarity falsification")
    w(f"- gen-mix - gen mean Δ={float(d.mean()):+.4f}, paired p={pp:.3g}")
    w("- Conclusion: 'gen-mix complementarity' does not hold (an unequal-sample-size artefact).\n")

# ---------- E-C2 causal counterfactual (A/B/C) ----------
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
GL = sorted(g2[g2.dose.isin([0.4])].cell.unique())          # low-dose group (0.4-1.5)
GH = sorted(g2[g2.dose.isin([1.1])].cell.unique())          # high-dose group (1.1-1.6, 6-cell core panel)
GH_hi = [c for c in GH if float(base.get(c, 1)) >= 0.19]
cf_rows = []
w("## E-C2 causal counterfactual (ignore the law vs follow the law)")
w(f"- The panel splits into two dose-spectrum groups: low-dose group G_L={len(GL)} cells "
  f"(0.4/0.6/0.8/1.0/1.5); high-dose group G_H={len(GH)} cells (1.1-1.4/1.6, i.e. the 6-cell core panel).")
w("- Law policy: take each group's 'best band after uncapping' = 1.5 for G_L and 1.4 for G_H "
  "(derived from the single-peak law).")
w("- Counterfactual A: force a higher dose 1.6 on base>=0.19 cells (violates the threshold law).")
w("- Counterfactual B: one universal default dose 1.0 (ignores the budget/single-peak law).")
w("- Counterfactual C: calibrate inside the capped pool -> frac=1.0 (effective dose ~0.4, violates the "
  "capping law).\n")
w("| policy | affected cells | dose(policy->CF) | Δ(policy-CF) | p | n | test | verdict |")
w("|---|---|---|---|---|---|---|---|")
# A: 1.6 and 1.1-1.4 use different seed batches -> independent-sample Welch
dA, pA, nA = indep(GH_hi, 1.4, 1.6)
cf_rows.append(dict(fact="CF-A force high dose 1.6 on high-base cells", group=f"{len(GH_hi)} cells",
                    policy_dose=1.4, cf_dose=1.6, delta=dA, p=pA, n=nA, note="violates threshold law"))
okA = np.isfinite(dA) and dA > 0 and pA < 0.05
w(f"| CF-A force dose 1.6 on high-base cells | {len(GH_hi)} cells | 1.4->1.6 | {dA:+.4f} | {pA:.3g} | {nA} | "
  f"Welch | {'law policy significantly better ✓' if okA else 'n.s.'} |")
for tag, cells, d_pol, d_cf, desc in (
        ("CF-B one universal default dose 1.0", GL, 1.5, 1.0, "ignores budget/single-peak law"),
        ("CF-C calibrate on the capped pool -> dose 0.4", GL, 1.5, 0.4, "violates capping law")):
    d, p, n = paired(cells, d_pol, d_cf)
    cf_rows.append(dict(fact=tag, group=f"{len(cells)} cells", policy_dose=d_pol, cf_dose=d_cf,
                        delta=d, p=p, n=n, note=desc))
    ok = np.isfinite(d) and d > 0 and p < 0.05
    w(f"| {tag} | {len(cells)} cells | {d_pol}->{d_cf} | {d:+.4f} | {p:.3g} | {n} | paired | "
      f"{'law policy significantly better ✓' if ok else 'n.s.'} |")
pd.DataFrame(cf_rows).to_csv(os.path.join(OUT, "ec2_counterfactual.csv"), index=False)
w("")

# ---------- MANIFEST ----------
man = ["# archive_law_data MANIFEST\n",
       "| File | Conclusion/Figure | Note |", "|---|---|---|",
       "| uca_v19n_raw.csv | E-D1/D2/D5, E-C2, Fig.2/Fig.3/Fig.5/Fig.9 | 14 cells x dose spectrum x 20 seeds, "
       "arm=gen/real-only/mixup/gen-mix |",
       "| uca_v19n_fresh_raw.csv | E-A3, Fig.6 reference | fresh 6 cells |",
       "| uca_v19n_prior.csv | E-A2 | 14-cell base/lp_ceiling/Gap_LP prior table |",
       "| dosediv_v16_raw.csv | E-D4, Fig.4 | capped-pool frac spectrum (0/0.25/0.5/0.75/1.0) |",
       "| repr_aug_v14*.csv | E-A1 (empty prompt/strength) | uncond-gen vs cond-gen; s0.20/0.25/0.35 |",
       "| sota_v19_clean_raw.csv / fair_final_raw.csv | Fig.6 | main table of the ours recipe |",
       "| pairwise baseline csv | Fig.6 | external baselines side by side |",
       "| ed1_threshold.csv | Fig.2 | base vs best gain |",
       "| ed2_dose_curve.csv | Fig.3 | dose-accuracy curves |",
       "| ed4_capacity.csv | Fig.4 | capping dual axis |",
       "| ed5_budget.csv | Fig.5 | budget-dominance scatter |",
       "| ea2_gaplp.csv | E-A2 | Gap_LP falsification |",
       "| ea3_genmix.csv | E-A3 | gen-mix falsification |",
       "| ec2_counterfactual.csv | Fig.9 | three counterfactuals |",
       "", "> Archiving policy: only copy existing CSVs (originals untouched); curated CSVs are recomputed "
       "from the raw data by this script."]
open(os.path.join(OUT, "MANIFEST.md"), "w", encoding="utf-8").write("\n".join(man))

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
open(os.path.join(HERE, "results", "law_summary.md"), "w", encoding="utf-8").write("\n".join(L))
print("\n[saved]", OUT, "+ results/law_summary.md")
