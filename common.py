"""Shared data loading, test mask and metrics for the Task 5 implementations.

All three methods (historic neural network, N-HiTS, Chronos-2) are scored on exactly the same
hours: every 2017 hour of the 103 shortlisted BDG2 buildings at which the load is observed, the
load 24 h and 168 h earlier is observed, and the site weather is available.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

WEATHER = ["airTemperature", "dewTemperature", "windSpeed"]
HOLIDAYS = set(USFederalHolidayCalendar().holidays("2015-12-01", "2017-12-31").date)


# ----------------------------------------------------------------------------- data
def load_bdg2(data_dir, shortlist_csv):
    cw = pd.read_csv(f"{data_dir}/chilledwater_cleaned.csv", parse_dates=["timestamp"]).set_index("timestamp")
    wx = pd.read_csv(f"{data_dir}/weather.csv", parse_dates=["timestamp"])
    short = pd.read_csv(shortlist_csv)
    weather = {s: site_weather(wx, s, cw.index) for s in short.site_id.unique()}
    return cw, weather, short


def site_weather(wx, site, index):
    w = wx[wx.site_id == site].set_index("timestamp")[WEATHER]
    w = w[~w.index.duplicated()].reindex(index)
    return w.interpolate(limit=6).ffill(limit=6).bfill(limit=6)


def test_mask(y, w):
    """2017 hours that every method is scored on (same rule as the historic script)."""
    ok = y.notna() & y.shift(24).notna() & y.shift(168).notna() & w[WEATHER].notna().all(axis=1)
    return ok & (y.index.year == 2017)


def calendar_features(idx):
    """Inputs known in advance: daily, weekly and yearly cycles and a day-off flag."""
    hour, dow, doy = idx.hour.values, idx.dayofweek.values, idx.dayofyear.values
    hol = pd.Series(idx.date, index=idx).isin(HOLIDAYS).values
    day, week, year = 2 * np.pi * hour / 24, 2 * np.pi * (dow * 24 + hour) / 168, 2 * np.pi * doy / 365.25
    return pd.DataFrame({"day_cos": np.cos(day), "day_sin": np.sin(day),
                         "week_cos": np.cos(week), "week_sin": np.sin(week),
                         "year_cos": np.cos(year), "year_sin": np.sin(year),
                         "day_off": ((dow >= 5) | hol).astype(float)}, index=idx)


CALENDAR = ["day_cos", "day_sin", "week_cos", "week_sin", "year_cos", "year_sin", "day_off"]


def long_frame(cw, weather, short):
    """Long table (unique_id, ds, y, inputs) for the neural forecasters. Gaps in the load are
    filled by interpolation so the input windows are complete; y_obs keeps the original values
    and only observed hours are scored."""
    cal = calendar_features(cw.index)
    parts = []
    for b in short.itertuples():
        y = cw[b.building_id]
        w = weather[b.site_id].interpolate(limit_direction="both")
        d = pd.DataFrame({"unique_id": b.building_id, "ds": cw.index,
                          "y": y.interpolate(limit_direction="both").values,
                          "y_obs": y.values, "scored": test_mask(y, weather[b.site_id]).values})
        d[WEATHER] = w.values
        d[CALENDAR] = cal.values
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- metrics
def cv_rmse(y, p, n_par=1):
    """ASHRAE Guideline 14 coefficient of variation of the RMSE, in %."""
    return 100 * np.sqrt(np.sum((y - p) ** 2) / (len(y) - n_par)) / np.mean(y)


def nmbe(y, p, n_par=1):
    """ASHRAE Guideline 14 normalised mean bias error, in % (positive = under-prediction)."""
    return 100 * np.sum(y - p) / ((len(y) - n_par) * np.mean(y))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def mase_scale(y_train):
    """In-sample MAE of the same-hour-last-week forecast on 2016, the MASE denominator."""
    return float(np.nanmean(np.abs(y_train - y_train.shift(168))))


def score(building, site, use, model, y, p, scale):
    return dict(building_id=building, site_id=site, primary_use=use, model=model,
                cv_rmse=cv_rmse(y, p), nmbe=nmbe(y, p), mae=mae(y, p), mase=mae(y, p) / scale,
                n_test=len(y))
