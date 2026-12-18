"""Which inputs matter most for each building, using ARD (MacKay, 1994).

Uses the 1993 setting (weather and calendar inputs only, no past load) and the same input and ARD
code as run_historical_methods.py. The results are behind the "ARD" finding in Section 6.3.

Usage: python ard_all.py <bdg2_dir> <shortlist> <out_csv>"""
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
    # fit on the 2016 hours where the load and every input are present
    train = (y.index.year == 2016) & y.notna() & X.notna().all(axis=1)
    rel = ard_relevance(X, y, train)
    rows[b.building_id] = rel / rel.max()          # scale so the top input is 1 and buildings can be compared
rel = pd.DataFrame(rows).T
# one row per building, one column per input, plus the site so Austin and Tempe can be compared
rel.insert(0, "site_id", short.set_index("building_id").loc[rel.index, "site_id"])
rel.to_csv(out_csv)
# print the typical (median) relevance of each input across all buildings
summary = rel.drop(columns="site_id").median().sort_values(ascending=False)
print(summary.round(2).to_string())
