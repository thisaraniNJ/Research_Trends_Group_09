"""Pulls literature numbers from OpenAlex (free, no API key) for the CM4604 final report.

Everything ends up in lit_results/:
  prisma_counts.csv           how many records the review's search string finds, and how many are free to read
  pubs_per_year_by_method.csv cooling-load papers per year for each method family (for the trend chart)
  top_records.csv             the 300 most-cited and 100 newest matches, so we can screen titles by hand
  paper_citations.csv         citation counts for the papers our report cites (matched by title)
  contributor_stats.csv       h-index and citations for the key contributors (Task 4)
Run: python lit_metrics.py   (needs internet, takes 1-3 minutes)
"""
import os
import time

import pandas as pd
import requests

API = "https://api.openalex.org"
OUT = "lit_results"
YEARS = "1984-2026"

# The search string is built from four blocks that all have to match (load, task, building, method)
LOAD = '("cooling load" OR "chilled water" OR "cooling energy" OR "cooling demand")'
TASK = "(predict OR prediction OR forecast OR forecasting)"
BUILDING = "(building OR buildings OR campus OR office)"
METHOD = ('("regression" OR "neural network" OR "machine learning" OR "deep learning" OR "support vector" '
          'OR "transformer" OR "foundation model")')
SEARCH = f"{LOAD} AND {TASK} AND {BUILDING} AND {METHOD}"

# Method families for the trend chart. These swap in for the METHOD block above, so each one is
# searched on its own (a paper can land in more than one family).
FAMILIES = {
    "Regression and time-series statistics": '("linear regression" OR "multiple regression" OR ARIMA OR "change-point")',
    "Shallow neural networks": '("neural network" OR "back-propagation" OR "multilayer perceptron")',
    "Support vector machines": '("support vector")',
    "Tree ensembles and boosting": '("random forest" OR "gradient boosting" OR XGBoost OR LightGBM)',
    "Deep learning (LSTM, CNN)": '("deep learning" OR LSTM OR "long short-term memory" OR convolutional)',
    "Attention and Transformers": '(attention OR transformer)',
    "Physics-informed and hybrid": '("physics-informed" OR "physics-guided" OR "grey-box" OR "hybrid model")',
    "Transfer learning and pretrained models": '("transfer learning" OR "foundation model" OR pretrained OR "zero-shot")',
}

# Papers cited in the report: (short label, title, year). The year is only used to narrow the title
# search to +/- 1 year, so it's the OpenAlex year, not always the one in the citation (N-BEATS is 2019 there).
PAPERS = [
    ("MacKay 1994", "Bayesian nonlinear modeling for the prediction competition", 1994),
    ("Yang, Rivard and Zmeureanu 2005", "Building energy prediction with adaptive artificial neural networks", 2005),
    ("Li et al. 2009", "Applying support vector machine to predict hourly cooling load in the building", 2009),
    ("Roldan-Blay et al. 2013", "Upgrade of an artificial neural network prediction method for electrical consumption forecasting using an hourly temperature curve model", 2013),
    ("Vaghefi et al. 2014", "Modeling and forecasting of cooling and electricity load demand", 2014),
    ("Fan, Xiao and Zhao 2017", "A short-term building cooling load prediction method using deep learning algorithms", 2017),
    ("Xiao, Wang and Fan 2017", "Mining big building operational data for building cooling load prediction and energy efficiency improvement", 2017),
    ("Huang, Zuo and Sohn 2018", "A Bayesian network model for predicting cooling load of commercial buildings", 2018),
    ("Wang et al. 2018", "A practical multi-sensor cooling demand estimation approach based on visual indoor and outdoor information sensing", 2018),
    ("Bourdeau et al. 2019", "Modeling and forecasting building energy consumption: a review of data-driven techniques", 2019),
    ("Runge and Zmeureanu 2019", "Forecasting energy use in buildings using artificial neural networks: a review", 2019),
    ("Fan et al. 2019", "Assessment of deep recurrent neural network-based strategies for short-term building energy predictions", 2019),
    ("Wang, Hong and Piette 2020", "Building thermal load prediction through shallow machine learning and deep learning", 2020),
    ("Miller et al. 2020a", "The ASHRAE Great Energy Predictor III competition: overview and results", 2020),
    ("Miller et al. 2020b", "The Building Data Genome Project 2 energy meter data from the ASHRAE Great Energy Predictor III competition", 2020),
    ("Fan et al. 2020", "Statistical investigations of transfer learning-based methodology for short-term building energy predictions", 2020),
    ("Oreshkin et al. 2020", "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting", 2019),
    ("Zhang et al. 2021", "A review of machine learning in building load prediction", 2021),
    ("Li et al. 2021", "Attention-based interpretable neural network for building cooling load prediction", 2021),
    ("Challu et al. 2023", "NHITS: Neural Hierarchical Interpolation for Time Series Forecasting", 2023),
    ("Li et al. 2023", "A novel Transformer-based network forecasting method for building cooling loads", 2023),
    ("Kondath et al. 2024", "Enhancing day-ahead cooling load prediction in tropical commercial buildings using advanced deep learning models", 2024),
    ("Ansari et al. 2024", "Chronos: Learning the Language of Time Series", 2024),
    ("Ansari et al. 2025", "Chronos-2: From Univariate to Universal Forecasting", 2025),
    ("Park et al. 2025", "Probabilistic forecasting for building energy systems using time-series foundation models", 2025),
    ("Chen et al. 2026", "Deployable knowledge-data hybrid models for day-ahead cooling load prediction under data scarcity", 2026),
    ("Ulfath et al. 2026", "Efficacy of historical context and exogenous features on deep learning for cooling load forecasting in chilled water plants", 2026),
    ("Kreusel et al. 2026", "Covariates are the key to accurate probabilistic building energy forecasting with time series foundation models", 2026),
    ("Mulayim et al. 2026", "Can time-series foundation models perform building energy management tasks", 2026),
]

# Key contributors: (surname to look for, label of the paper we find them on). We look the person up
# through that paper's author list, which avoids mixing them up with others who share the surname.
CONTRIBUTORS = [
    ("MacKay", "MacKay 1994"),
    ("Zmeureanu", "Runge and Zmeureanu 2019"),
    ("Xiao", "Fan, Xiao and Zhao 2017"),
    ("Fan", "Fan, Xiao and Zhao 2017"),
    ("Wang", "Xiao, Wang and Fan 2017"),
    ("Hong", "Wang, Hong and Piette 2020"),
    ("Piette", "Wang, Hong and Piette 2020"),
    ("Miller", "Miller et al. 2020b"),
    ("Nagy", "Miller et al. 2020a"),
    ("Haberl", "Miller et al. 2020a"),
    ("Oreshkin", "Oreshkin et al. 2020"),
    ("Challu", "Challu et al. 2023"),
    ("Dubrawski", "Challu et al. 2023"),
    ("Ansari", "Ansari et al. 2024"),
    ("Hagenmeyer", "Kreusel et al. 2026"),
    ("Mikut", "Kreusel et al. 2026"),
    ("Berg", "Mulayim et al. 2026"),
    ("Chakrabarty", "Park et al. 2025"),
]


def get(path, **params):
    # GET with a few retries, waiting a bit longer each time. Returns None if it never works,
    # so callers use `or {}` and the script carries on instead of crashing halfway through.
    for attempt in range(4):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            print("HTTP", r.status_code, r.text[:200])
        except requests.RequestException as e:
            print("error", e)
        time.sleep(2 * (attempt + 1))
    return None


def count(filter_):
    # we only want the total, so ask for one result per page and read meta.count
    j = get("works", filter=filter_, **{"per-page": 1})
    return j["meta"]["count"] if j else None


def main():
    os.makedirs(OUT, exist_ok=True)
    base = f"title_and_abstract.search:{SEARCH},publication_year:{YEARS}"

    # 1. PRISMA identification counts: each row adds one more filter, so the numbers shrink step by step
    rows = [("All records matching the search string, 1984-2026", count(base)),
            ("... journal and conference articles and reviews", count(base + ",type:article|review")),
            ("... of those, in English", count(base + ",type:article|review,language:en")),
            ("... of those, with a free full text (open access)",
             count(base + ",type:article|review,language:en,is_oa:true"))]
    pd.DataFrame(rows, columns=["stage", "records"]).to_csv(f"{OUT}/prisma_counts.csv", index=False)
    print(pd.DataFrame(rows, columns=["stage", "records"]).to_string(index=False))

    # 2. papers per year for each method family (group_by gives the yearly counts in one call)
    trend = []
    for fam, terms in FAMILIES.items():
        q = f"{LOAD} AND {TASK} AND {BUILDING} AND {terms}"
        j = get("works", filter=f"title_and_abstract.search:{q},publication_year:{YEARS}", group_by="publication_year")
        for g in (j or {}).get("group_by", []):
            trend.append((fam, int(g["key"]), g["count"]))
        time.sleep(0.5)  # small pause to be polite to the API
    pd.DataFrame(trend, columns=["family", "year", "papers"]).sort_values(["family", "year"]).to_csv(
        f"{OUT}/pubs_per_year_by_method.csv", index=False)
    print("trend rows:", len(trend))

    # 3. records for title screening: 2 pages of 150 most cited + 1 page of 100 newest = 400 rows.
    # `keep` limits the response to the fields we actually use, which keeps it small and fast.
    keep ="id,doi,display_name,publication_year,cited_by_count,type,open_access,primary_location"
    recs = []
    for sort, pages in (("cited_by_count:desc", 2), ("publication_date:desc", 1)):
        for page in range(1, pages + 1):
            per_page = 150 if sort.startswith("cited") else 100
            j = get("works", filter=base, sort=sort, page=page, select=keep, **{"per-page": per_page})
            for w in (j or {}).get("results", []):
                # venue name, some records have no location or source so guard each step
                src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
                recs.append(dict(list=sort.split(":")[0], openalex_id=w["id"], doi=w.get("doi"),
                                 title=w.get("display_name"), year=w.get("publication_year"),
                                 citations=w.get("cited_by_count"), type=w.get("type"), venue=src,
                                 free_full_text=(w.get("open_access") or {}).get("is_oa"),
                                 oa_url=(w.get("open_access") or {}).get("oa_url")))
    # a paper can be both highly cited and recent, so drop the repeats
    pd.DataFrame(recs).drop_duplicates("openalex_id").to_csv(f"{OUT}/top_records.csv", index=False)
    print("screening records:", len(recs))

    # 4. citation counts for the papers we cite. We search by title and take the top hit, so
    # check matched_title in the CSV by eye, a wrong match would give a wrong count.
    cites, works = [], {}
    for label, title, year in PAPERS:
        j = get("works", search=title.replace(",", " "), filter=f"publication_year:{year - 1}-{year + 1}",
                **{"per-page": 3})
        res = (j or {}).get("results", [])
        if not res:
            cites.append(dict(label=label, matched_title=None))
            continue
        w = res[0]
        works[label] = w  # keep it, step 5 needs the author list
        cites.append(dict(label=label, matched_title=w.get("display_name"), year=w.get("publication_year"),
                          citations=w.get("cited_by_count"), doi=w.get("doi"), openalex_id=w["id"]))
        time.sleep(0.2)
    pd.DataFrame(cites).to_csv(f"{OUT}/paper_citations.csv", index=False)
    print(pd.DataFrame(cites)[["label", "citations"]].to_string(index=False))

    # 5. contributors: find the person in the author list of their key paper, then use their
    # OpenAlex author id to fetch h-index, citations and institution
    stats = []
    for name, label in CONTRIBUTORS:
        w = works.get(label)
        match = None
        for a in (w or {}).get("authorships", []):
            if name.lower() in (a.get("author") or {}).get("display_name", "").lower():
                match = a
                break
        if not match:  # paper wasn't found in step 4, or the surname isn't in its author list
            stats.append(dict(name=name, paper=label, author=None))
            continue
        aid = match["author"]["id"].split("/")[-1]
        j = get(f"authors/{aid}") or {}
        inst = [i.get("display_name") for i in (j.get("last_known_institutions") or [])]
        stats.append(dict(name=name, paper=label, author=j.get("display_name"), openalex_id=aid,
                          institution="; ".join(inst), works=j.get("works_count"),
                          citations=j.get("cited_by_count"),
                          h_index=(j.get("summary_stats") or {}).get("h_index"),
                          i10_index=(j.get("summary_stats") or {}).get("i10_index")))
        time.sleep(0.2)
    pd.DataFrame(stats).to_csv(f"{OUT}/contributor_stats.csv", index=False)
    print(pd.DataFrame(stats)[["name", "author", "h_index", "citations"]].to_string(index=False))
    # note when we pulled the data and the exact search string, since OpenAlex counts change over time
    with open(f"{OUT}/retrieved.txt", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()) + "\n" + SEARCH + "\n")


if __name__ == "__main__":
    main()
