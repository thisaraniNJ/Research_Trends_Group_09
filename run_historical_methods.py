"""Two historical methods for day-ahead cooling load prediction on BDG2 chilled-water data.

Method 1 - Multiple linear regression (MLR), in the inverse-modelling form used for building
           energy baselines: weather, a change-point cooling-degree-hour term, hour-of-day by
           day-type (working / non-working) indicators and smooth seasonal terms.
Method 2 - A MacKay (1994)-style neural network: a committee of small tanh networks
           (scikit-learn MLPRegressor with L2 weight decay) whose members and size are chosen by
           validation error on November-December 2016 and then refitted on all of 2016, with
           MacKay's inputs (exponential moving averages of weather, cyclic
           time encodings, holiday flag). Input relevance comes from scikit-learn ARDRegression,
           which applies MacKay's automatic relevance determination (evidence maximisation) to a
           linear model. This approximates, and does not reproduce, MacKay's Bayesian network.
Baseline - Persistence: the load at the same hour one week earlier.

Two input settings for both methods:
  A  "1993 setting"  weather and calendar inputs only, as in the ASHRAE Shootout
  B  "day-ahead"     setting A plus the building's load 24 h and 168 h earlier

Train on 2016, test on 2017 (chronological). Metrics (from common.py): CV(RMSE) and NMBE in the
ASHRAE Guideline 14 form with p = 1, MAE and MASE. Actual weather stands in for a perfect weather forecast.

Writes scores_historic.csv (read by analyse_task5.py), test_predictions.pkl.gz (read by
example_week.py), fit_info_per_building.csv, summary.csv and the ARD relevance of both settings.

Usage: python run_historical_methods.py <bdg2_dir> <shortlist_csv> <out_dir> [n_buildings] [--drop-zeros]
  --drop-zeros  sensitivity check: exclude 2016 hours whose load, or load 24 h or 168 h earlier, is
                zero from the training data (most Austin meters read zero on 2-4 July and 15-16
                October 2016). Test hours are unchanged. Use a separate <out_dir>.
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

# data loading, test hours and metrics are the shared ones, so every Task 5 method is scored alike
from common import HOLIDAYS, WEATHER, load_bdg2, mase_scale, score, test_mask

warnings.filterwarnings("ignore")

CHANGE_POINTS = np.arange(10, 25, 1.0)  # candidate cooling balance points (deg C)
# committee candidates: (hidden tanh units, L2 weight decay, random seed); the wide decay range
# stands in for MacKay's evidence-based choice of the regularisation constant
CANDIDATES = [(4, 1e-2, 0), (8, 1e-2, 1), (4, 1e-1, 2), (8, 1e-1, 3),
              (6, 1.0, 4), (8, 1.0, 5), (6, 10.0, 6), (8, 10.0, 7)]


# ----------------------------------------------------------------------------- features
def ema(s, tau_h):
    """Exponential moving average with time constant tau_h hours (causal)."""
    return s.ewm(alpha=1 - np.exp(-1 / tau_h), adjust=False).mean()


def calendar(idx):
    hol = pd.Series(idx.date, index=idx).isin(HOLIDAYS).astype(int).values
    return idx.hour.values, idx.dayofweek.values, idx.dayofyear.values, hol


def mackay_features(w):
    """MacKay (1994)-style inputs: weather, its moving averages, cyclic time, holiday."""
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
    """Inverse-modelling regression inputs with a change-point and time-of-week terms."""
    T = w["airTemperature"]
    X = pd.DataFrame({"T": T, "dewT": w["dewTemperature"], "wind": w["windSpeed"],
                      "CDH": np.maximum(0.0, T - t_cp),          # cooling degree-hours above t_cp
                      "T EMA 24 h": ema(T, 24)}, index=w.index)
    hour, dow, doy, hol = calendar(w.index)
    daytype = np.where((dow >= 5) | (hol == 1), "off", "work")
    tow = pd.get_dummies(pd.Series([f"{d}_{h:02d}" for d, h in zip(daytype, hour)], index=w.index),
                         drop_first=True).astype(float)
    X = pd.concat([X, tow], axis=1)
    X["cos year"], X["sin year"] = np.cos(2 * np.pi * doy / 365.25), np.sin(2 * np.pi * doy / 365.25)
    return X


def add_lags(X, y):
    X = X.copy()
    X["load lag 24 h"], X["load lag 168 h"] = y.shift(24), y.shift(168)
    return X


# ----------------------------------------------------------------------------- models
def make_mlp(hidden, decay, seed):
    net = MLPRegressor(hidden_layer_sizes=(hidden,), activation="tanh", solver="lbfgs",
                       alpha=decay, max_iter=1000, random_state=seed)
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net),
                                      transformer=StandardScaler())


def fit_mlr(w, y, train, lags):
    """Choose the change point by least squares on 2016, as in ASHRAE inverse modelling."""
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
    """Rank candidate networks trained on Jan-Oct 2016 by their error on Nov-Dec 2016, keep the
    committee size with the lowest validation error (MacKay ranked and sized committees by
    validation error), then refit the chosen members on all of 2016."""
    months = X.index.month
    fit_part, val_part = train & (months <= 10), train & (months >= 11)
    ranked = []
    for h, a, s in CANDIDATES:
        pv = make_mlp(h, a, s).fit(X[fit_part], y[fit_part]).predict(X[val_part])
        ranked.append((np.sqrt(np.mean((pv - y[val_part]) ** 2)), (h, a, s), pv))
    ranked.sort(key=lambda t: t[0])
    best_k, best_rmse = 1, np.inf
    for k in range(1, len(ranked) + 1):
        avg = np.mean([r[2] for r in ranked[:k]], axis=0)
        rmse = np.sqrt(np.mean((avg - y[val_part]) ** 2))
        if rmse < best_rmse:
            best_k, best_rmse = k, rmse
    chosen = [r[1] for r in ranked[:best_k]]
    return [make_mlp(*c).fit(X[train], y[train]) for c in chosen], chosen


def ard_relevance(X, y, train):
    """ARD on a linear model (evidence maximisation, MacKay 1994): standardised |weights|."""
    ard = make_pipeline(StandardScaler(), ARDRegression())
    ard.fit(X[train], (y[train] - y[train].mean()) / y[train].std())
    return pd.Series(np.abs(ard[-1].coef_), index=X.columns)


# ----------------------------------------------------------------------------- per building
def run_building(bid, site, use, y, w, drop_zeros=False):
    idx = y.index
    lagged_ok = y.notna() & y.shift(24).notna() & y.shift(168).notna()
    wx_ok = w[WEATHER].notna().all(axis=1)
    train = (idx.year == 2016) & lagged_ok & wx_ok
    if drop_zeros:  # sensitivity check: leave meter outages (zero readings) out of the training hours
        train = train & (y != 0) & (y.shift(24) != 0) & (y.shift(168) != 0)
    test = test_mask(y, w)
    if train.sum() < 2000 or test.sum() < 2000:
        return None
    y_te = y[test].values
    preds = {"Persistence": y.shift(168)[test].values}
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
    scale = mase_scale(y[idx.year == 2016])
    for model, p in preds.items():
        rows.append(dict(score(bid, site, use, model, y_te, p, scale), n_train=int(train.sum())))
    pred_df = pd.DataFrame(preds, index=idx[test])
    pred_df.insert(0, "actual", y_te)
    return rows, relevance, info, pred_df


def main():
    args = [a for a in sys.argv[1:] if a != "--drop-zeros"]
    drop_zeros = len(args) < len(sys.argv) - 1
    data_dir, shortlist_csv, out_dir = args[:3]
    limit = int(args[3]) if len(args) > 3 else None
    cw, weather, short = load_bdg2(data_dir, shortlist_csv)
    if limit:
        short = short.groupby("site_id").head(limit)
    jobs = [delayed(run_building)(b.building_id, b.site_id, b.primary_use, cw[b.building_id], weather[b.site_id],
                                  drop_zeros)
            for b in short.itertuples()]
    results = [r for r in Parallel(n_jobs=-1, verbose=5)(jobs) if r is not None]

    scores = pd.DataFrame([row for r in results for row in r[0]])
    scores.to_csv(f"{out_dir}/scores_historic.csv", index=False)     # read by analyse_task5.py
    rel = {s: pd.DataFrame({r[0][0]["building_id"]: r[1][s] for r in results}).T for s in ("A", "B")}
    for s, df in rel.items():
        df.to_csv(f"{out_dir}/ard_relevance_setting_{s}.csv")
    info = pd.DataFrame({r[0][0]["building_id"]: r[2] for r in results}).T
    info.to_csv(f"{out_dir}/fit_info_per_building.csv")
    preds = pd.concat({r[0][0]["building_id"]: r[3] for r in results}, names=["building_id", "timestamp"])
    preds.to_pickle(f"{out_dir}/test_predictions.pkl.gz")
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
