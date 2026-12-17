"""Combine the Task 5 scores of all methods, compare them on the same buildings and draw the figures.

Usage: python analyse_task5.py <out_dir> <fig_dir>
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

out_dir, fig_dir = sys.argv[1:3]

NAMES = {
    "Persistence": "Persistence (same hour last week)",
    "MLR A": "Regression, weather and calendar (1984 style)",
    "MLR B": "Regression + load 24 h and 168 h earlier",
    "NN A": "MacKay-style network, weather and calendar (1993 setting)",
    "NN B": "MacKay-style network + load lags",
    "N-HiTS (no inputs)": "N-HiTS, load history only",
    "N-HiTS": "N-HiTS + weather and calendar",
    "N-HiTS (trained on Austin)": "N-HiTS trained on Austin only",
    "Chronos-2 (no inputs)": "Chronos-2 zero-shot, load history only",
    "Chronos-2": "Chronos-2 zero-shot + weather and calendar",
    "Chronos-3 (small) (no inputs)": "Chronos-3 small, load history only",
    "Chronos-3 (small)": "Chronos-3 small zero-shot + weather and calendar",
}
ORDER = list(NAMES)
ERA = {"Persistence": "baseline", "MLR A": "historic", "MLR B": "historic", "NN A": "historic", "NN B": "historic"}

os.makedirs(fig_dir, exist_ok=True)
hist_file = next((f for f in (f"{out_dir}/scores_historic.csv", f"{out_dir}/scores_per_building.csv")
                  if os.path.exists(f)), None)
if hist_file is None:
    sys.exit(f"No historic scores in {out_dir}/: run run_historical_methods.py with the same out folder first.")
frames = [pd.read_csv(hist_file)]
frames += [pd.read_csv(f) for f in sorted(glob.glob(f"{out_dir}/scores_nhits_*_seed1.csv"))]
frames += [pd.read_csv(f) for f in sorted(glob.glob(f"{out_dir}/scores_chronos*.csv"))]
s = pd.concat(frames, ignore_index=True)
s = s[s.model.isin(ORDER)]
models = [m for m in ORDER if m in set(s.model)]


def g14(d):
    return 100 * ((d.cv_rmse <= 30) & (d.nmbe.abs() <= 10)).mean()


rows = []
for site in ["Bull", "Fox", "All"]:
    d0 = s if site == "All" else s[s.site_id == site]
    for m in models:
        d = d0[d0.model == m]
        if d.empty:
            continue
        rows.append(dict(site=site, model=m, label=NAMES[m], buildings=d.building_id.nunique(),
                         cv_median=d.cv_rmse.median(), cv_q1=d.cv_rmse.quantile(.25), cv_q3=d.cv_rmse.quantile(.75),
                         nmbe_median=d.nmbe.median(), pass_g14=g14(d),
                         mase_median=d.mase.median() if "mase" in d and d.mase.notna().any() else np.nan))
summary = pd.DataFrame(rows).round(2)
summary.to_csv(f"{out_dir}/summary_task5.csv", index=False)
print(summary.to_string(index=False))

# paired comparisons on the same buildings
wide = s.pivot_table(index=["building_id", "site_id"], columns="model", values="cv_rmse").reset_index()
pairs = []
for ref in ["NN B", "MLR B", "Persistence"]:
    for m in models:
        if m == ref or m not in wide or ref not in wide:
            continue
        for site in ["Bull", "Fox", "All"]:
            w = wide if site == "All" else wide[wide.site_id == site]
            w = w[[m, ref]].dropna()
            if len(w) < 5:
                continue
            diff = w[m] - w[ref]
            p = wilcoxon(w[m], w[ref]).pvalue if (diff != 0).any() else 1.0
            pairs.append(dict(model=m, reference=ref, site=site, buildings=len(w),
                              median_diff_points=diff.median(), pct_buildings_better=100 * (diff < 0).mean(),
                              median_rel_change_pct=100 * (diff / w[ref]).median(), wilcoxon_p=p))
pairs = pd.DataFrame(pairs, columns=["model", "reference", "site", "buildings", "median_diff_points",
                                     "pct_buildings_better", "median_rel_change_pct", "wilcoxon_p"])
pairs.to_csv(f"{out_dir}/paired_task5.csv", index=False)
print(pairs.round(3).to_string(index=False))

# figure: CV(RMSE) by method and site
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
show = [m for m in models if m not in ("MLR A", "NN A", "N-HiTS (trained on Austin)")]
colours = {"baseline": "#9a9992", "historic": "#eb6834", "recent": "#2a78d6"}
fig, axes = plt.subplots(1, 2, figsize=(6.7, 0.32 * len(show) + 0.75), sharey=True, dpi=300)
for ax, site, title in zip(axes, ["Bull", "Fox"], ["Austin, Texas (60 buildings)", "Tempe, Arizona (43 buildings)"]):
    data, cols, labels = [], [], []
    for m in show[::-1]:
        d = s[(s.site_id == site) & (s.model == m)].cv_rmse
        data.append(d.clip(upper=80).values)
        cols.append(colours[ERA.get(m, "recent")])
        labels.append(NAMES[m])
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=1.2), whiskerprops=dict(lw=0.7, color="#5f5e58"),
                    capprops=dict(lw=0.7, color="#5f5e58"))
    for patch, c in zip(bp["boxes"], cols):
        patch.set(facecolor=c, edgecolor=c, alpha=0.9)
    for i, d in enumerate(data, start=1):
        if len(d):
            ax.text(np.median(d), i + 0.36, f"{np.median(d):.1f}", ha="center", va="bottom", fontsize=5.8, color="#1f1f1e")
    ax.axvline(30, color="#c2185b", lw=0.7, ls=(0, (3, 2)))
    ax.set_title(title, fontsize=7.5)
    ax.grid(axis="x", color="#e4e3dd", lw=0.5)
    ax.set_xlim(0, 80)
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[1].text(31, len(show) + 0.42, "ASHRAE Guideline 14 hourly limit (30%)", fontsize=5.8, color="#c2185b", va="bottom")
for ax in axes:
    ax.set_ylim(0.4, len(show) + 0.9)
fig.supxlabel("CV(RMSE) on the 2017 test hours, % (lower is better; median shown)", fontsize=7)
fig.tight_layout(w_pad=0.8)
fig.savefig(f"{fig_dir}/fig5_task5_results.png", dpi=300)
print("saved figure")
