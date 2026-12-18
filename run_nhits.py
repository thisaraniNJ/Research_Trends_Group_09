"""This is the very recent method: N-HiTS (Challu et al., 2023) with the NeuralForecast library, as used for
day-ahead chilled-water cooling load by Ulfath et al. (2026).

One global N-HiTS model is trained on all 103 buildings' 2016 data (the last two months of 2016
for early stopping). It then forecasts each 2017 day hour by hour from the previous 7 days of
load which was issued at 23:00 the day before, with no retraining. With "inputs", the actual weather
stands in for a perfect weather forecast, as for the historic methods.

Usage: python run_nhits.py <bdg2_dir> <shortlist_csv> <out_dir> <setting> [seed]
  setting: inputs    weather and calendar inputs known in advance
           noinputs  only the load history 
           transfer  inputs, trained on Austin (Bull) only and tested on Tempe (Fox)
"""
import os
import logging
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS

from common import CALENDAR, WEATHER, load_bdg2, long_frame, mase_scale, score

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
torch.set_num_threads(2)

H, LOOKBACK, VAL = 24, 7 * 24, 61 * 24          # day ahead with a 7-day look-back, Nov-Dec 2016

# The N-HiTS model is configured with a lookback of 7 days (168 hours) and a forecast horizon of 24 hours. 
# The validation size is set to 61 days (1464 hours), the last two months of 2016 for early stopping during training.
def make_model(exog, seed):
    return NHITS(h=H, input_size=LOOKBACK, futr_exog_list=exog,
                 n_pool_kernel_size=[8, 4, 1], n_freq_downsample=[24, 12, 1],
                 scaler_type="robust", learning_rate=1e-3, max_steps=1000,
                 val_check_steps=50, early_stop_patience_steps=5,
                 batch_size=32, windows_batch_size=512, random_seed=seed,
                 enable_progress_bar=False, enable_model_summary=False, logger=False)


def rolling_2017(df, exog, seed):
    # Train once on 2016, then forecast every day of 2017 (365 windows, no refit).
    nf = NeuralForecast(models=[make_model(exog, seed)], freq="h")
    t0 = time.time()
    cv = nf.cross_validation(df=df[["unique_id", "ds", "y"] + exog], n_windows=365, step_size=H,
                             val_size=VAL, refit=False)
    return cv.rename(columns={"NHITS": "forecast"}), time.time() - t0


def transfer_2017(df_train, df_target, exog, seed):
    # Train on one site's 2016 data, then forecast the other site's 2017 days.
    nf = NeuralForecast(models=[make_model(exog, seed)], freq="h")
    t0 = time.time()
    nf.fit(df=df_train[df_train.ds.dt.year == 2016][["unique_id", "ds", "y"] + exog], val_size=VAL)
    fit_s = time.time() - t0
    out = []
    for day in pd.date_range("2017-01-01", "2017-12-31", freq="D"):
        hist = df_target[(df_target.ds < day) & (df_target.ds >= day - pd.Timedelta(hours=LOOKBACK))]
        futr = df_target[(df_target.ds >= day) & (df_target.ds < day + pd.Timedelta(hours=H))]
        p = nf.predict(df=hist[["unique_id", "ds", "y"] + exog], futr_df=futr[["unique_id", "ds"] + exog])
        out.append(p.rename(columns={"NHITS": "forecast"}))
    return pd.concat(out, ignore_index=True), fit_s


# Main function to run the N-HiTS forecasting process based on the specified setting.
def main():
    data_dir, shortlist_csv, out_dir, setting = sys.argv[1:5]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    os.makedirs(out_dir, exist_ok=True)
    cw, weather, short = load_bdg2(data_dir, shortlist_csv)
    df = long_frame(cw, weather, short)
    exog = [] if setting == "noinputs" else WEATHER + CALENDAR
    if setting == "transfer":
        bull = set(short[short.site_id == "Bull"].building_id)
        fc, fit_s = transfer_2017(df[df.unique_id.isin(bull)], df[~df.unique_id.isin(bull)], exog, seed)
        short = short[short.site_id == "Fox"]
    else:
        fc, fit_s = rolling_2017(df, exog, seed)
    name = {"inputs": "N-HiTS", "noinputs": "N-HiTS (no inputs)",
            "transfer": "N-HiTS (trained on Austin)"}[setting]
    fc = fc[["unique_id", "ds", "forecast"]].merge(df[["unique_id", "ds", "y_obs", "scored"]],
                                                    on=["unique_id", "ds"])
    rows = []
    for b in short.itertuples():
        d = fc[(fc.unique_id == b.building_id) & fc.scored]
        y16 = cw[b.building_id][cw.index.year == 2016]
        rows.append(score(b.building_id, b.site_id, b.primary_use, name,
                          d.y_obs.values, d.forecast.values, mase_scale(y16)))
    scores = pd.DataFrame(rows)
    tag = f"nhits_{setting}_seed{seed}"
    scores.to_csv(f"{out_dir}/scores_{tag}.csv", index=False)
    fc.to_parquet(f"{out_dir}/forecasts_{tag}.parquet", index=False)
    with open(f"{out_dir}/timing_{tag}.txt", "w") as f:
        f.write(f"{fit_s:.1f}\n")
    print(tag, f"{fit_s:.0f} s", "\n", scores.groupby("site_id")[["cv_rmse", "nmbe", "mase"]].median().round(2))


if __name__ == "__main__":
    main()
