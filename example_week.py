"""Figure: one week of day-ahead forecasts for one building (actual vs historic network vs recent methods).
Usage: python example_week.py <out_dir> <hist_dir> <fig_path> [building_id] [start_date]"""
import glob
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

out_dir, hist_dir, fig_path = sys.argv[1:4]
start = pd.Timestamp(sys.argv[5] if len(sys.argv) > 5 else "2017-08-07")
end = start + pd.Timedelta(days=7)
hist = pd.read_pickle(f"{hist_dir}/test_predictions.pkl.gz")
scores = pd.read_csv(f"{out_dir}/scores_nhits_inputs_seed1.csv")
if len(sys.argv) > 4 and sys.argv[4] != "auto":
    bid = sys.argv[4]
else:  # a typical Austin building: N-HiTS error closest to the site median
    b = scores[scores.site_id == "Bull"]
    bid = b.iloc[(b.cv_rmse - b.cv_rmse.median()).abs().argsort()].building_id.iloc[0]
h = hist.loc[bid]
h = h[(h.index >= start) & (h.index < end)]
series = {"Measured load": (h["actual"], "#1f1f1e", "-", 1.3),
          "MacKay-style network + load lags (1993)": (h["NN B"], "#eb6834", "-", 1.0)}
for f, name, col in [(f"{out_dir}/forecasts_nhits_inputs_seed1.parquet", "N-HiTS + weather and calendar (2023)", "#2a78d6"),
                     (f"{out_dir}/forecasts_chronos2_inputs.parquet", "Chronos-2 zero-shot + covariates (2025)", "#2e7d32")]:
    if glob.glob(f):
        d = pd.read_parquet(f)
        d = d[(d.unique_id == bid) & (d.ds >= start) & (d.ds < end)].set_index("ds").forecast
        series[name] = (d, col, (0, (4, 1.5)) if "Chronos" in name else "-", 1.0)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
fig, ax = plt.subplots(figsize=(6.7, 2.2), dpi=300)
for name, (s, col, ls, lw) in series.items():
    ax.plot(s.index, s.values, color=col, ls=ls, lw=lw, label=name)
ax.set_ylabel("Chilled-water load (kWh per hour)")
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
ax.grid(color="#e4e3dd", lw=0.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(ncol=2, frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
ax.set_xlim(start, end)
fig.tight_layout()
fig.savefig(fig_path, dpi=300)
print(bid, scores.set_index("building_id").loc[bid, "cv_rmse"].round(1))
