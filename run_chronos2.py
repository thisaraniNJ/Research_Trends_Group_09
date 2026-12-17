"""Very recent method: Chronos-2 (Ansari et al., 2025), a pretrained forecaster, used zero-shot with
weather and calendar covariates as Kreusel et al. (2026) did for office cooling demand. The same
script also runs Chronos-3 (released by Amazon on 4 December 2026) for comparison.

No training: for every 2017 day, the model reads each building's previous 2,048 hours of load
(about 85 days) and inputs, plus the inputs for the next 24 hours, and returns quantile forecasts.
The median is scored on the same hours as the other methods.

Run it where Hugging Face can be reached (Google Colab with a GPU, about 15-30 minutes):
  python run_chronos2.py <bdg2_dir> <shortlist_csv> <out_dir> <setting> [model_id]
  setting:  inputs    weather and calendar covariates known in advance
            noinputs  the load history alone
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

H, CONTEXT, DAYS_PER_CALL = 24, 2048, 7


def forecast_2017(pipeline, df, covariates, days=None):
    """Forecast all 365 days of 2017; each (building, day) pair is one series in the batch."""
    cols = ["unique_id", "ds", "y"] + covariates
    days = pd.date_range("2017-01-01", "2017-12-31", freq="D") if days is None else days
    out = []
    for start in range(0, len(days), DAYS_PER_CALL):
        ctx, fut = [], []
        for day in days[start:start + DAYS_PER_CALL]:
            past = df[(df.ds < day) & (df.ds >= day - pd.Timedelta(hours=CONTEXT))][cols].copy()
            past["item"] = past.unique_id + "|" + str(day.date())
            ctx.append(past)
            if covariates:
                nxt = df[(df.ds >= day) & (df.ds < day + pd.Timedelta(hours=H))][cols[:2] + covariates].copy()
                nxt["item"] = nxt.unique_id + "|" + str(day.date())
                fut.append(nxt)
        context_df = pd.concat(ctx).drop(columns="unique_id")
        future_df = pd.concat(fut).drop(columns="unique_id") if covariates else None
        # cross_learning=False: each (building, day) series is forecast on its own, so no series can
        # see another series' context (which would leak later days' loads into earlier forecasts)
        pred = pipeline.predict_df(context_df, future_df=future_df, id_column="item", timestamp_column="ds",
                                   target="y", prediction_length=H, quantile_levels=[0.1, 0.5, 0.9],
                                   cross_learning=False)
        out.append(pred)
    pred = pd.concat(out, ignore_index=True)
    pred["unique_id"] = pred["item"].str.split("|").str[0]
    return pred.rename(columns={"predictions": "forecast", "0.1": "q10", "0.5": "q50", "0.9": "q90"})


def main():
    data_dir, shortlist_csv, out_dir, setting = sys.argv[1:5]
    model_id = sys.argv[5] if len(sys.argv) > 5 else "amazon/chronos-2"
    os.makedirs(out_dir, exist_ok=True)
    cw, weather, short = load_bdg2(data_dir, shortlist_csv)
    df = long_frame(cw, weather, short)
    covariates = WEATHER + CALENDAR if setting == "inputs" else []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cls = Chronos3Pipeline if "chronos-3" in model_id else Chronos2Pipeline
    pipeline = cls.from_pretrained(model_id, device_map=device)
    t0 = time.time()
    pred = forecast_2017(pipeline, df, covariates)
    run_s = time.time() - t0
    fc = pred[["unique_id", "ds", "forecast", "q10", "q90"]].merge(
        df[["unique_id", "ds", "y_obs", "scored"]], on=["unique_id", "ds"])
    family = "Chronos-3 (small)" if "chronos-3" in model_id else "Chronos-2"
    name = family if covariates else f"{family} (no inputs)"
    rows = []
    for b in short.itertuples():
        d = fc[(fc.unique_id == b.building_id) & fc.scored]
        y16 = cw[b.building_id][cw.index.year == 2016]
        r = score(b.building_id, b.site_id, b.primary_use, name, d.y_obs.values, d.forecast.values,
                  mase_scale(y16))
        r["coverage_80"] = 100 * np.mean((d.y_obs >= d.q10) & (d.y_obs <= d.q90))
        rows.append(r)
    scores = pd.DataFrame(rows)
    tag = f"{model_id.split('/')[-1].replace('-', '')}_{setting}"
    scores.to_csv(f"{out_dir}/scores_{tag}.csv", index=False)
    fc.to_parquet(f"{out_dir}/forecasts_{tag}.parquet", index=False)
    with open(f"{out_dir}/timing_{tag}.txt", "w") as f:
        f.write(f"{run_s:.1f} {device}\n")
    print(tag, f"{run_s:.0f} s on {device}", "\n",
          scores.groupby("site_id")[["cv_rmse", "nmbe", "mase", "coverage_80"]].median().round(2))


if __name__ == "__main__":
    main()
