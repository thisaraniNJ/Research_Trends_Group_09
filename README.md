# Task 5 – Demonstrating the trend: historic vs very recent cooling load forecasting

CM4604 Research Trends, CW1. End-to-end prototype that runs a **historic** method (a MacKay-style
Bayesian neural-network committee with automatic relevance determination, winner of the 1993 ASHRAE
Shootout, plus change-point regression) and **very recent** methods (N-HiTS, 2023; Chronos-2, 2025;
optionally Chronos-3, December 2026) on the **same 103 university and office buildings**, with the
same test hours and the same metrics. The group wrote only the glue code; the models come from
existing open-source libraries.

## What each file does

| File | Purpose |
|---|---|
| `download_bdg2.sh` | Downloads the BDG2 chilled-water, weather and metadata files (Miller et al., 2020b) from GitHub |
| `make_shortlist.py` | Selects the 103 education and office buildings (Austin 60, Tempe 43; ≥95% hours present, <5% zeros) → `shortlist.csv` |
| `common.py` | Shared data loading, calendar inputs, **the common test mask** and the metrics (CV(RMSE), NMBE, MAE, MASE) |
| `run_historical_methods.py` | Historic methods (scikit-learn): change-point regression and the MacKay-style network committee, in the 1993 setting (weather + calendar) and the day-ahead setting (+ load 24 h and 168 h earlier); persistence baseline |
| `ard_all.py` | ARD input relevance for every building (which inputs matter) |
| `run_nhits.py` | N-HiTS (NeuralForecast): one global model, 7-day look-back, weather + calendar inputs; settings `inputs`, `noinputs`, `transfer` (train on Austin, test on Tempe) |
| `run_chronos2.py` | Chronos-2 / Chronos-3 zero-shot with covariates (chronos-forecasting); needs a GPU and Hugging Face access |
| `notebooks/Chronos2_BDG2_Colab.ipynb` | Runs `run_chronos2.py` in Google Colab (T4 GPU, recommended) or in Jupyter on your own computer (CPU, much slower) and zips the results |
| `notebooks/Literature_Metrics_Colab.ipynb` | Not part of Task 5: gets the review counts, trend data and h-indices used in the report (Colab or local Jupyter) |
| `analyse_task5.py` | Combines all scores, paired Wilcoxon tests, Figure 5 of the report |
| `make_values.py` | Writes the numbers quoted in the report to one JSON file |
| `results/` | Scores per building, summaries and figures from our run |

## How to run

Run these from this folder, in this order. Each script creates its output folder if it does not exist,
and every step writes into the same `out` folder, which the later steps read.

```bash
pip install -r requirements.txt
bash download_bdg2.sh data                                   # ~100 MB of BDG2 files into data/
python make_shortlist.py data shortlist.csv                  # the 103 buildings
python run_historical_methods.py data shortlist.csv out      # ~16 min on 2 CPU cores -> out/scores_historic.csv
python ard_all.py data shortlist.csv out/ard_relevance_1993.csv
python run_nhits.py data shortlist.csv out inputs            # ~14 min -> out/scores_nhits_inputs_seed1.csv
python run_nhits.py data shortlist.csv out noinputs          # ~2 min
python run_nhits.py data shortlist.csv out transfer          # ~15 min (train on Austin, test on Tempe)
# Chronos-2: run notebooks/Chronos2_BDG2_Colab.ipynb (Colab T4 GPU, or local Jupyter on CPU),
# then unzip chronos2_results.zip into out/
python analyse_task5.py out figs                             # summary tables + figs/fig5_task5_results.png
python make_values.py out out/values.json                    # the numbers quoted in the report
python example_week.py out out figs/fig6_example_week.png auto   # one week of forecasts (Figure 6)
```

To try everything quickly first, add a number after `out` in the historic step (for example
`python run_historical_methods.py data shortlist.csv out 2` runs 2 buildings per site), or use a
shortened `shortlist.csv`. Paired tests need at least 5 buildings per site, so they are skipped in tiny runs.

## Protocol (identical for every method)

* Train on 2016 (November–December 2016 for tuning or early stopping), test on 2017.
* Each day of 2017 is forecast hour by hour (24 values) from information available the evening before.
* Actual weather stands in for a perfect weather forecast, for every method.
* Every method is scored on exactly the same 2017 hours (load, load 24 h and 168 h earlier, and weather observed).
* Metrics: CV(RMSE) and NMBE as in ASHRAE Guideline 14 (hourly limits 30% and ±10%), MAE and MASE.

## Reused software and data (licences)

* Building Data Genome Project 2 – CC BY-SA 4.0 – https://github.com/buds-lab/building-data-genome-project-2
* scikit-learn – BSD-3-Clause – https://github.com/scikit-learn/scikit-learn
* NeuralForecast (Nixtla) – Apache-2.0 – https://github.com/Nixtla/neuralforecast
* chronos-forecasting and Chronos model weights (Amazon) – Apache-2.0 – https://github.com/amazon-science/chronos-forecasting

Results vary slightly between runs and library versions (random initialisation of the networks).
