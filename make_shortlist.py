"""Select the Task 5 buildings from BDG2: education and office buildings at the two hot sites
(Bull: Austin, Texas; Fox: Tempe, Arizona) with >= 95% of hourly chilled-water readings present
and < 5% zero readings over 2016-2017. Usage: python make_shortlist.py <bdg2_dir> <out_csv>"""
import sys

import pandas as pd

data_dir, out_csv = sys.argv[1:3]
cw = pd.read_csv(f"{data_dir}/chilledwater_cleaned.csv", parse_dates=["timestamp"]).set_index("timestamp")
meta = pd.read_csv(f"{data_dir}/metadata.csv").set_index("building_id")
LOC = {"Bull": "Austin, Texas (USA)", "Fox": "Tempe, Arizona (USA)"}
rows = []
for b in cw.columns:
    if b not in meta.index:
        continue
    m = meta.loc[b]
    if m.site_id not in LOC or m.primaryspaceusage not in ("Education", "Office"):
        continue
    y = cw[b]
    present = 100 * y.notna().mean()
    zeros = 100 * (y == 0).sum() / max(y.notna().sum(), 1)
    if present >= 95 and zeros < 5:
        rows.append(dict(building_id=b, site_id=m.site_id, location=LOC[m.site_id], primary_use=m.primaryspaceusage,
                         sub_use=m.sub_primaryspaceusage, floor_area_m2=m.sqm, year_built=m.yearbuilt,
                         hours_present_pct=round(present, 1), zero_readings_pct=round(zeros, 1),
                         mean_hourly_chilled_water_kwh=round(y.mean(), 1)))
out = pd.DataFrame(rows).sort_values(["site_id", "building_id"])
out.to_csv(out_csv, index=False)
print(out.groupby("site_id").size().to_string())
