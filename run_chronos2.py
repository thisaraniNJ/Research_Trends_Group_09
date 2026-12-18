"""Zero-shot forecasting with Chronos-2 (Ansari et al., 2025), a pretrained model. We give it weather
and calendar covariates, like Kreusel et al. (2026) did for office cooling demand. It can also run
Chronos-3 (Amazon released it on 4 Dec 2026) so we can see how the two compare.

Nothing gets trained. For each day in 2017 the model sees a building's last 2,048 hours of load
(about 85 days) plus the inputs, and the inputs for the next 24 hours, and returns quantile forecasts.
We score the median on the same hours as every other method.

It needs to download from Hugging Face, so I'd run it on Colab with a GPU (roughly 15-30 min):
  python run_chronos2.py <bdg2_dir> <shortlist_csv> <out_dir> <setting> [model_id]
  setting:  inputs    weather + calendar covariates (all known ahead of time)
            noinputs  load history only
  model_id: amazon/chronos-2 (default) or amazon/chronos-3-small
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline, Chronos3Pipeline

from common import CALENDAR, WEATHER, load_bdg2, long_frame, mase_scale, score

# H: hours we forecast (one day). CONTEXT: hours of history the model looks at.
# DAYS_PER_CALL: days per predict call, 7 so the batch doesn't get too big for the GPU.
H, CONTEXT, DAYS_PER_CALL = 24, 2048, 7


def forecast_2017(pipeline, df, covariates, days=None):
    """Forecast each day of 2017. Every (building, day) pair is treated as its own series."""
    cols = ["unique_id", "ds", "y"] + covariates
    days = pd.date_range("2017-01-01", "2017-12-31", freq="D") if days is None else days
    out = []
    for start in range(0, len(days), DAYS_PER_CALL):
        ctx, fut = [], []
        for day in days[start:start + DAYS_PER_CALL]:
            # history = only hours before this day, so the model can't peek at what it's predicting
            past = df[(df.ds < day) & (df.ds >= day - pd.Timedelta(hours=CONTEXT))][cols].copy()
            # "building|date" label so each building-day is a separate series
            past["item"] = past.unique_id + "|" + str(day.date())
            ctx.append(past)
            if covariates:
                # covariates for the next 24h (no load here, obviously). Calendar is known in advance
                # and weather would come from a forecast, so this is fair to use.
                nxt = df[(df.ds >= day) & (df.ds < day + pd.Timedelta(hours=H))][cols[:2] + covariates].copy()
                nxt["item"] = nxt.unique_id + "|" + str(day.date())
                fut.append(nxt)
        # "item" is the series id now, so unique_id would just be a duplicate column
        context_df = pd.concat(ctx).drop(columns="unique_id")
        future_df = pd.concat(fut).drop(columns="unique_id") if covariates else None
        # cross_learning=False is important: if series can see each other, a later day's load
        # leaks into the forecast for an earlier day
        pred = pipeline.predict_df(context_df, future_df=future_df, id_column="item", timestamp_column="ds",
                                   target="y", prediction_length=H, quantile_levels=[0.1, 0.5, 0.9],
                                   cross_learning=False)
        out.append(pred)
    pred = pd.concat(out, ignore_index=True)
    # get the building id back out of the label, and rename the columns to something readable
    pred["unique_id"] = pred["item"].str.split("|").str[0]
    return pred.rename(columns={"predictions": "forecast", "0.1": "q10", "0.5": "q50", "0.9": "q90"})


def main():
    data_dir, shortlist_csv, out_dir, setting = sys.argv[1:5]
    model_id = sys.argv[5] if len(sys.argv) > 5 else "amazon/chronos-2"
    os.makedirs(out_dir, exist_ok=True)
    # load BDG2 and turn it into one long table, one row per building per hour
    cw, weather, short = load_bdg2(data_dir, shortlist_csv)
    df = long_frame(cw, weather, short)
    # "noinputs" is the ablation: same model without weather/calendar, to see what they add
    covariates = WEATHER + CALENDAR if setting == "inputs" else []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Chronos-3 needs its own pipeline class
    cls = Chronos3Pipeline if "chronos-3" in model_id else Chronos2Pipeline
    pipeline = cls.from_pretrained(model_id, device_map=device)
    # only timing the forecasting part, not the download or data loading
    t0 = time.time()
    pred = forecast_2017(pipeline, df, covariates)
    run_s = time.time() - t0
    # attach the real load. "scored" marks the hours we evaluate on (same ones for every method)
    fc = pred[["unique_id", "ds", "forecast", "q10", "q90"]].merge(
        df[["unique_id", "ds", "y_obs", "scored"]], on=["unique_id", "ds"])
    family = "Chronos-3 (small)" if "chronos-3" in model_id else "Chronos-2"
    name = family if covariates else f"{family} (no inputs)"
    rows = []
    for b in short.itertuples():
        d = fc[(fc.unique_id == b.building_id) & fc.scored]
        # MASE is scaled by the error of a "same hour last week" forecast, measured on 2016 so it
        # doesn't use any of the 2017 test data
        y16 = cw[b.building_id][cw.index.year == 2016]
        r = score(b.building_id, b.site_id, b.primary_use, name, d.y_obs.values, d.forecast.values,
                  mase_scale(y16))
        # % of real values inside the 10-90% band, should come out near 80 if it's well calibrated
        r["coverage_80"] = 100 * np.mean((d.y_obs >= d.q10) & (d.y_obs <= d.q90))
        rows.append(r)
    scores = pd.DataFrame(rows)
    # e.g. "chronos2_inputs", keeps the runs from overwriting each other's files
    tag = f"{model_id.split('/')[-1].replace('-', '')}_{setting}"
    scores.to_csv(f"{out_dir}/scores_{tag}.csv", index=False)
    fc.to_parquet(f"{out_dir}/forecasts_{tag}.parquet", index=False)
    # keep the runtime + device so we can compare compute cost with the other methods
    with open(f"{out_dir}/timing_{tag}.txt", "w") as f:
        f.write(f"{run_s:.1f} {device}\n")
    # quick per-site medians, just to sanity check the run
    print(tag, f"{run_s:.0f} s on {device}", "\n",
          scores.groupby("site_id")[["cv_rmse", "nmbe", "mase", "coverage_80"]].median().round(2))


if __name__ == "__main__":
    main()
