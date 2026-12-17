"""Collect the Task 5 numbers the report quotes into one JSON file (so text and tables match the results).
Usage: python make_values.py <out_dir> <json_path>"""
import glob
import json
import sys

import pandas as pd

out_dir, json_path = sys.argv[1:3]
summ = pd.read_csv(f"{out_dir}/summary_task5.csv")
pairs = pd.read_csv(f"{out_dir}/paired_task5.csv")
v = {"summary": {}, "pairs": {}, "timing": {}}
for r in summ.itertuples():
    v["summary"].setdefault(r.model, {})[r.site] = dict(
        n=int(r.buildings), cv=round(r.cv_median, 1), q1=round(r.cv_q1, 1), q3=round(r.cv_q3, 1),
        nmbe=round(r.nmbe_median, 1), g14=round(r.pass_g14), mase=None if pd.isna(r.mase_median) else round(r.mase_median, 2))
for r in pairs.itertuples():
    v["pairs"][f"{r.model}|{r.reference}|{r.site}"] = dict(
        n=int(r.buildings), diff=round(r.median_diff_points, 1), better=round(r.pct_buildings_better),
        rel=round(r.median_rel_change_pct, 1), p=float(r.wilcoxon_p))
for f in glob.glob(f"{out_dir}/timing_*.txt"):
    tag = f.split("timing_")[1][:-4]
    v["timing"][tag] = open(f).read().split()[0]
import os
if os.path.exists(f"{out_dir}/ard_relevance_1993.csv"):
    r = pd.read_csv(f"{out_dir}/ard_relevance_1993.csv", index_col=0)
    site = r.pop("site_id")
    fam = lambda c: ("air temperature" if c.startswith("airTemperature") else "dew point" if c.startswith("dewTemperature")
                     else "wind" if c.startswith("windSpeed") else "calendar")
    top = r.idxmax(axis=1).map(fam)
    g = r.T.groupby(r.columns.map(fam)).sum().T
    share = g.div(g.sum(axis=1), axis=0)
    v["ard"] = {"top_all": (100 * top.value_counts(normalize=True)).round().to_dict(),
                "top_site": {s_: (100 * top[site == s_].value_counts(normalize=True)).round().to_dict() for s_ in ("Bull", "Fox")},
                "share_all": (100 * share.median()).round().to_dict()}
hist_info = f"{out_dir}/fit_info_per_building.csv"
if os.path.exists(hist_info):
    fi = pd.read_csv(hist_info, index_col=0)
    v["hist_fit_s"] = int(round(fi["NN B fit s"].median()))
json.dump(v, open(json_path, "w"), indent=1)
print(json.dumps(v["summary"], indent=0)[:1500])
