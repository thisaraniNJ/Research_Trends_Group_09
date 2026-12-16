"""ARD input relevance (MacKay, 1994) for every building, in the 1993 setting (weather and calendar only).
Reuses the feature code of run_historical_methods.py. Usage: python ard_all.py <bdg2_dir> <shortlist> <out_csv>"""
import sys
import warnings

import pandas as pd

from common import load_bdg2, test_mask
from run_historical_methods import ard_relevance, mackay_features

warnings.filterwarnings("ignore")
data_dir, shortlist, out_csv = sys.argv[1:4]
cw, weather, short = load_bdg2(data_dir, shortlist)
rows = {}
for b in short.itertuples():
    y, w = cw[b.building_id], weather[b.site_id]
    X = mackay_features(w)
    train = (y.index.year == 2016) & y.notna() & X.notna().all(axis=1)
    rel = ard_relevance(X, y, train)
    rows[b.building_id] = rel / rel.max()          # scale so the most relevant input = 1
rel = pd.DataFrame(rows).T
rel.insert(0, "site_id", short.set_index("building_id").loc[rel.index, "site_id"])
rel.to_csv(out_csv)
summary = rel.drop(columns="site_id").median().sort_values(ascending=False)
print(summary.round(2).to_string())
