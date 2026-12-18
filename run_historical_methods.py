"""The historic methods for day-ahead cooling load prediction, run on the BDG2 chilled-water data.

We run two older methods plus a simple baseline:
  Regression (MLR) - the kind of weather regression used for building energy baselines. It uses the
                     weather, a "change point" term (cooling only kicks in above a certain outdoor
                     temperature), the hour of day split into working and non-working days, and a
                     smooth yearly cycle.
  Neural network   - our version of MacKay's (1994) winning entry: a small group ("committee") of
                     tanh networks from scikit-learn. We pick the networks and how many to keep by
                     their error on Nov-Dec 2016, then retrain them on the whole of 2016. The inputs
                     follow MacKay: weather, moving averages of the weather, time of day/week/year
                     and a holiday flag. To see which inputs matter we use scikit-learn's
                     ARDRegression, which does MacKay's automatic relevance determination on a linear
                     model. So this is close to MacKay's method, not an exact copy of it.
  Persistence      - the baseline: just repeat the load from the same hour one week earlier.

Both methods are run with two sets of inputs:
  A  "1993 setting"  weather and calendar only, like the original ASHRAE Shootout
  B  "day-ahead"     the same, plus the building's own load 24 h and 168 h (one week) earlier

We train on 2016 and test on 2017. The metrics come from common.py (CV(RMSE) and NMBE as in ASHRAE
Guideline 14, plus MAE and MASE). We use the actual weather as if it were a perfect forecast.

Output files: scores_historic.csv (used by analyse_task5.py), test_predictions.pkl.gz (used by
example_week.py for Figure 6), fit_info_per_building.csv, summary.csv and the ARD results.

Usage: python run_historical_methods.py <bdg2_dir> <shortlist_csv> <out_dir> [n_buildings] [--drop-zeros]
  n_buildings   optional, only run this many buildings per site (handy for a quick test)
  --drop-zeros  extra check: leave out 2016 hours where the load (or the load 24 h / 168 h before)
                is zero. Almost all Austin meters read zero on 2-4 July and 15-16 October 2016,
                which looks like a meter fault. The 2017 test hours stay the same.
                Save these results in a different <out_dir> so they don't overwrite the main ones.
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import ARDRegression, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Loading, test hours and metrics come from common.py, so every method is scored the same way
from common import HOLIDAYS, WEATHER, load_bdg2, mase_scale, score, test_mask

warnings.filterwarnings("ignore")

CHANGE_POINTS = np.arange(10, 25, 1.0)  # outdoor temperatures (deg C) to try as the point where cooling starts
# The 8 candidate networks: (number of hidden units, weight decay, random seed).
# MacKay worked out the weight decay with Bayesian maths; we just try a wide range and let the
# validation error decide.
CANDIDATES = [(4, 1e-2, 0), (8, 1e-2, 1), (4, 1e-1, 2), (8, 1e-1, 3),
              (6, 1.0, 4), (8, 1.0, 5), (6, 10.0, 6), (8, 10.0, 7)]


# ----------------------------------------------------------------------------- inputs
def ema(s, tau_h):
    """Moving average of a weather series over roughly tau_h hours. Only uses past values."""
    return s.ewm(alpha=1 - np.exp(-1 / tau_h), adjust=False).mean()


def calendar(idx):
    # hour, day of week, day of year and a 0/1 public holiday flag for every timestamp
    hol = pd.Series(idx.date, index=idx).isin(HOLIDAYS).astype(int).values
    return idx.hour.values, idx.dayofweek.values, idx.dayofyear.values, hol


def mackay_features(w):
    """Inputs for the network, following MacKay (1994).

    Each weather variable plus its moving averages over 2.5, 24 and 72 hours (temperature also
    over 144 hours), so the network can see how warm it has been recently. Time of day, week and
    year are turned into sine/cosine pairs so that, for example, 23:00 and 00:00 end up close."""
    X = pd.DataFrame(index=w.index)
    for c in WEATHER:
        X[c] = w[c]
        for tau in (2.5, 24, 72):
            X[f"{c} EMA {tau:g} h"] = ema(w[c], tau)
    X["airTemperature EMA 144 h"] = ema(w["airTemperature"], 144)
    hour, dow, doy, hol = calendar(w.index)
    day, week, year = 2 * np.pi * hour / 24, 2 * np.pi * (dow * 24 + hour) / 168, 2 * np.pi * doy / 365.25
    X["cos day"], X["sin day"] = np.cos(day), np.sin(day)
    X["cos 2day"], X["sin 2day"] = np.cos(2 * day), np.sin(2 * day)
    X["cos week"], X["sin week"] = np.cos(week), np.sin(week)
    X["cos year"] = np.cos(year)
    X["holiday"] = hol
    return X


def mlr_features(w, t_cp):
    """Inputs for the regression: weather, the change-point term and one column per hour of a work/off day."""
    T = w["airTemperature"]
    X = pd.DataFrame({"T": T, "dewT": w["dewTemperature"], "wind": w["windSpeed"],
                      "CDH": np.maximum(0.0, T - t_cp),          # how far the temperature is above the change point
                      "T EMA 24 h": ema(T, 24)}, index=w.index)
    hour, dow, doy, hol = calendar(w.index)
    daytype = np.where((dow >= 5) | (hol == 1), "off", "work")
    tow = pd.get_dummies(pd.Series([f"{d}_{h:02d}" for d, h in zip(daytype, hour)], index=w.index),
                         drop_first=True).astype(float)
    X = pd.concat([X, tow], axis=1)
    X["cos year"], X["sin year"] = np.cos(2 * np.pi * doy / 365.25), np.sin(2 * np.pi * doy / 365.25)
    return X


def add_lags(X, y):
    # setting B: add the load from 24 h and 168 h earlier (both known when the forecast is made)
    X = X.copy()
    X["load lag 24 h"], X["load lag 168 h"] = y.shift(24), y.shift(168)
    return X


# ----------------------------------------------------------------------------- models
def make_mlp(hidden, decay, seed):
    # one small network with a single hidden layer. Inputs and target are scaled first,
    # which neural networks need to train well.
    net = MLPRegressor(hidden_layer_sizes=(hidden,), activation="tanh", solver="lbfgs",
                       alpha=decay, max_iter=1000, random_state=seed)
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net),
                                      transformer=StandardScaler())


def fit_mlr(w, y, train, lags):
    """Fit the regression once per candidate change point and keep the one that fits 2016 best."""
    best = None
    for t_cp in CHANGE_POINTS:
        X = mlr_features(w, t_cp)
        X = add_lags(X, y) if lags else X
        model = make_pipeline(StandardScaler(), LinearRegression()).fit(X[train], y[train])
        rmse = np.sqrt(np.mean((model.predict(X[train]) - y[train]) ** 2))
        if best is None or rmse < best[0]:
            best = (rmse, t_cp, model, X)
    return best[2], best[3], best[1]


def fit_committee(X, y, train):
    """Choose the committee the way MacKay did, by validation error.

    Each candidate is trained on Jan-Oct 2016 and tested on Nov-Dec 2016. They are sorted from
    best to worst, and we keep the top k where averaging k networks gives the lowest error.
    The chosen ones are then retrained on the whole of 2016."""
    months = X.index.month
    fit_part, val_part = train & (months <= 10), train & (months >= 11)
    ranked = []
    for h, a, s in CANDIDATES:
        pv = make_mlp(h, a, s).fit(X[fit_part], y[fit_part]).predict(X[val_part])
        ranked.append((np.sqrt(np.mean((pv - y[val_part]) ** 2)), (h, a, s), pv))
    ranked.sort(key=lambda t: t[0])
    # try averaging the best 1, best 2, best 3 ... and keep the size with the lowest error
    best_k, best_rmse = 1, np.inf
    for k in range(1, len(ranked) + 1):
        avg = np.mean([r[2] for r in ranked[:k]], axis=0)
        rmse = np.sqrt(np.mean((avg - y[val_part]) ** 2))
        if rmse < best_rmse:
            best_k, best_rmse = k, rmse
    chosen = [r[1] for r in ranked[:best_k]]
    return [make_mlp(*c).fit(X[train], y[train]) for c in chosen], chosen


def ard_relevance(X, y, train):
    """How much each input matters, using ARD (MacKay, 1994) on a linear model.

    Inputs and load are standardised, so the size of each weight can be compared. ARD pushes the
    weights of unhelpful inputs towards zero."""
    ard = make_pipeline(StandardScaler(), ARDRegression())
    ard.fit(X[train], (y[train] - y[train].mean()) / y[train].std())
    return pd.Series(np.abs(ard[-1].coef_), index=X.columns)


# ----------------------------------------------------------------------------- one building
def run_building(bid, site, use, y, w, drop_zeros=False):
    """Train and test every historic method on one building and return its scores and forecasts."""
    idx = y.index
    lagged_ok = y.notna() & y.shift(24).notna() & y.shift(168).notna()
    wx_ok = w[WEATHER].notna().all(axis=1)
    # training hours: 2016, with the load, the lagged loads and the weather all present
    train = (idx.year == 2016) & lagged_ok & wx_ok
    if drop_zeros:  # the extra check: also leave out hours where the meter read zero
        train = train & (y != 0) & (y.shift(24) != 0) & (y.shift(168) != 0)
    test = test_mask(y, w)  # the same 2017 test hours that N-HiTS and Chronos-2 are scored on
    if train.sum() < 2000 or test.sum() < 2000:  # skip buildings with too little data
        return None
    y_te = y[test].values
    preds = {"Persistence": y.shift(168)[test].values}  # baseline: same hour last week
    rows, relevance, info = [], {}, {}
    for setting, lags in (("A", False), ("B", True)):
        t0 = time.time()
        mlr, Xm, t_cp = fit_mlr(w, y, train, lags)
        preds[f"MLR {setting}"] = mlr.predict(Xm[test])
        info[f"MLR {setting} fit s"], info[f"MLR {setting} change point"] = time.time() - t0, t_cp
        Xn = mackay_features(w)
        Xn = add_lags(Xn, y) if lags else Xn
        t0 = time.time()
        committee, chosen = fit_committee(Xn, y, train)
        preds[f"NN {setting}"] = np.mean([m.predict(Xn[test]) for m in committee], axis=0)
        info[f"NN {setting} fit s"], info[f"NN {setting} committee size"] = time.time() - t0, len(committee)
        info[f"NN {setting} decays"] = ";".join(f"{c[0]}/{c[1]:g}" for c in chosen)
        relevance[setting] = ard_relevance(Xn, y, train)
    scale = mase_scale(y[idx.year == 2016])  # MASE divides by the error of "same hour last week" in 2016
    for model, p in preds.items():
        rows.append(dict(score(bid, site, use, model, y_te, p, scale), n_train=int(train.sum())))
    pred_df = pd.DataFrame(preds, index=idx[test])
    pred_df.insert(0, "actual", y_te)
    return rows, relevance, info, pred_df


def main():
    # read the arguments: --drop-zeros can go anywhere, the rest are in order
    args = [a for a in sys.argv[1:] if a != "--drop-zeros"]
    drop_zeros = len(args) < len(sys.argv) - 1
    data_dir, shortlist_csv, out_dir = args[:3]
    limit = int(args[3]) if len(args) > 3 else None
    cw, weather, short = load_bdg2(data_dir, shortlist_csv)
    if limit:
        short = short.groupby("site_id").head(limit)
    # run the buildings in parallel, using every CPU core
    jobs = [delayed(run_building)(b.building_id, b.site_id, b.primary_use, cw[b.building_id], weather[b.site_id],
                                  drop_zeros)
            for b in short.itertuples()]
    results = [r for r in Parallel(n_jobs=-1, verbose=5)(jobs) if r is not None]

    scores = pd.DataFrame([row for r in results for row in r[0]])
    scores.to_csv(f"{out_dir}/scores_historic.csv", index=False)     # used by analyse_task5.py
    rel = {s: pd.DataFrame({r[0][0]["building_id"]: r[1][s] for r in results}).T for s in ("A", "B")}
    for s, df in rel.items():
        df.to_csv(f"{out_dir}/ard_relevance_setting_{s}.csv")
    info = pd.DataFrame({r[0][0]["building_id"]: r[2] for r in results}).T
    info.to_csv(f"{out_dir}/fit_info_per_building.csv")
    # all 2017 forecasts, used by example_week.py to draw Figure 6
    preds = pd.concat({r[0][0]["building_id"]: r[3] for r in results}, names=["building_id", "timestamp"])
    preds.to_pickle(f"{out_dir}/test_predictions.pkl.gz")
    # quick summary per model: median error and the share of buildings that pass Guideline 14
    summary = (scores.groupby("model")
               .agg(buildings=("building_id", "nunique"),
                    cv_median=("cv_rmse", "median"), cv_q1=("cv_rmse", lambda s: s.quantile(.25)),
                    cv_q3=("cv_rmse", lambda s: s.quantile(.75)),
                    nmbe_median=("nmbe", "median"), mase_median=("mase", "median"),
                    pass_cv30=("cv_rmse", lambda s: 100 * (s <= 30).mean()),
                    pass_nmbe10=("nmbe", lambda s: 100 * (s.abs() <= 10).mean()))
               .round(2))
    summary.to_csv(f"{out_dir}/summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
