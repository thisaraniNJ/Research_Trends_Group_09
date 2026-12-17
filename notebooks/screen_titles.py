"""Title screening for the PRISMA review (Section 3.1 and Figure 1 of the report).

What is code and what is judgement:
  * Code (this script): picks the records to screen from the OpenAlex results, joins the
    screening decisions, checks that every record has exactly one decision, marks which included
    records are cited in the report, and counts the numbers shown in Figure 1.
  * Judgement (screening_log.csv): the include/exclude decision and reason for each title,
    made by reading the title against the inclusion and exclusion criteria in Section 3.1.
    In a systematic review this step is always done by people; the log records it so it can be checked.

Usage (from the notebooks folder):  python screen_titles.py
Reads:   lit_results/top_records.csv   (from lit_metrics.py)
         screening_log.csv             (one decision per screened title)
Writes:  lit_results/screening_decisions.csv
         lit_results/screening_counts.json
"""
import json
import re

import pandas as pd

TOP = "lit_results/top_records.csv"
LOG = "screening_log.csv"
OUT_CSV = "lit_results/screening_decisions.csv"
OUT_JSON = "lit_results/screening_counts.json"

# The 32 studies included in the review (building studies, reviews, and the method and benchmark
# papers they apply), identified by the start of their titles.
INCLUDED = [
    "Bayesian nonlinear modeling for the prediction competition",
    "Building energy prediction with adaptive artificial neural networks",
    "An intelligent approach to access building occupancy",
    "Upgrade of an artificial neural network prediction method",
    "Modeling and forecasting of cooling and electricity load demand",
    "A short-term building cooling load prediction method using deep learning algorithms",
    "Mining big building operational data",
    "A Bayesian network model for predicting cooling load",
    "A practical multi-sensor cooling demand estimation",
    "Building thermal load prediction through shallow machine learning and deep learning",
    "The ASHRAE Great Energy Predictor III competition",
    "The Building Data Genome Project 2",
    "Statistical investigations of transfer learning",
    "Attention-based interpretable neural network for building cooling load prediction",
    "A novel Transformer-based network forecasting method",
    "Enhancing day-ahead cooling load prediction in tropical commercial buildings",
    "Probabilistic forecasting for building energy systems using time-series foundation models",
    "Deployable knowledge",
    "Efficacy of historical context and exogenous features",
    "Covariates are the key",
    "Can time-series foundation models perform building energy management",
    "Modeling and forecasting building energy consumption: a review",
    "Forecasting energy use in buildings using artificial neural networks",
    "Bayesian methods for adaptive models",
    "Long short-term memory",
    "Attention is all you need",
    "XGBoost",
    "Temporal Fusion Transformers",
    "N-BEATS",
    "NHITS",
    "Chronos: Learning the Language",
    "Chronos-2",
]


def norm(text):
    """Lower case, letters, digits and spaces only, so titles match despite punctuation."""
    return re.sub(r"[^a-z0-9 ]", "", str(text).lower())


def main():
    top = pd.read_csv(TOP)
    # 1. Records to screen: free full text, journal article or review (most-cited and most recent lists).
    screened = top[(top.free_full_text == True) & (top.type.isin(["article", "review"]))]  # noqa: E712
    screened = screened.drop_duplicates("openalex_id").reset_index(drop=True)

    # 2. Join the screening decisions and check that every record has exactly one.
    log = pd.read_csv(LOG)
    assert log.openalex_id.is_unique, "a record has more than one decision in the log"
    assert set(log.decision) <= {"include", "exclude"}, "decisions must be include or exclude"
    out = screened.merge(log[["openalex_id", "decision", "reason"]], on="openalex_id", how="left")
    missing = out[out.decision.isna()]
    assert missing.empty, f"{len(missing)} screened records have no decision: {missing.title.tolist()[:3]}"
    extra = set(log.openalex_id) - set(screened.openalex_id)
    assert not extra, f"{len(extra)} decisions are for records that are not screened"

    # 3. Which included records are also cited in the report.
    out["cited_in_report"] = [any(norm(k)[:40] in norm(t) for k in INCLUDED) for t in out.title]
    assert not out[out.cited_in_report & (out.decision == "exclude")].shape[0], "a cited study was excluded"

    # 4. Save and count the Figure 1 numbers.
    out[["list", "year", "citations", "title", "doi", "venue", "decision", "reason", "cited_in_report"]] \
        .to_csv(OUT_CSV, index_label="record")
    from_search = int(out.cited_in_report.sum())
    counts = {"screened": len(out),
              "relevant": int((out.decision == "include").sum()),
              "included_from_search": from_search,
              "included_other_methods": len(INCLUDED) - from_search,
              "included_total": len(INCLUDED),
              "exclusion_reasons": out[out.decision == "exclude"].reason.value_counts().to_dict()}
    json.dump(counts, open(OUT_JSON, "w"), indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
