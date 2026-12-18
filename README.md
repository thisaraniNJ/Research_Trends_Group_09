# Task 5 – Demonstrating the trend: historic vs very recent cooling load forecasting

CM4604 Research Trends, CW1, Group 09. End-to-end prototype that runs a **historic** method (a MacKay-style
Bayesian neural-network committee with automatic relevance determination, winner of the 1993 ASHRAE
Shootout, plus change-point regression) and **very recent** methods (N-HiTS, 2023; Chronos-2, 2025;
Chronos-3 small, December 2026) on the **same 103 university and office buildings**, with the same test
hours and the same metrics. The group wrote only the glue code; the models come from existing
open-source libraries.

## What each file does

| File or folder | Purpose |
|---|---|
| `data/` | The BDG2 chilled-water, weather and metadata files (Miller et al., 2020b) used in the report, unchanged copies (CC BY-SA 4.0) |
| `download_bdg2.sh` | Downloads the same BDG2 files from GitHub into `data/` (only needed if `data/` is missing) |
| `make_shortlist.py` | Selects the 103 education and office buildings (Austin 60, Tempe 43; ≥95% hours present, <5% zeros) → `shortlist.csv` |
| `common.py` | Shared data loading, calendar inputs, **the common test mask** and the metrics (CV(RMSE), NMBE, MAE, MASE), used by every method |
| `run_historical_methods.py` | Historic methods (scikit-learn): change-point regression and the MacKay-style network committee, in the 1993 setting (weather + calendar) and the day-ahead setting (+ load 24 h and 168 h earlier); persistence baseline. `--drop-zeros` runs the sensitivity check |
| `ard_all.py` | ARD input relevance for every building (which inputs matter) |
| `run_nhits.py` | N-HiTS (NeuralForecast): one global model, 7-day look-back, weather + calendar inputs; settings `inputs`, `noinputs`, `transfer` (train on Austin, test on Tempe) |
| `run_chronos2.py` | Chronos-2 / Chronos-3 zero-shot with covariates (chronos-forecasting); needs a GPU and Hugging Face access |
| `analyse_task5.py` | Combines all scores, paired Wilcoxon tests, Figure 5 of the report |
| `make_values.py` | Writes every number quoted in the report to one JSON file |
| `example_week.py` | One week of forecasts for Bull_office_Lilla (Figure 6 of the report) |
| `notebooks/Chronos2_BDG2_Colab.ipynb` | Runs `run_chronos2.py` in Google Colab (T4 GPU, recommended) or in Jupyter on your own computer (CPU, much slower) and zips the results; saved with the outputs of our run |
| `notebooks/results/` | Chronos-2 and Chronos-3 score, forecast and timing files from that notebook run |
| `notebooks/Literature_Metrics_Colab.ipynb`, `notebooks/lit_metrics.py` | Not part of Task 5: OpenAlex review counts, trend data and h-indices used in Sections 3 to 5 of the report |
| `notebooks/screen_titles.py`, `notebooks/screening_log.csv` | Title screening for the PRISMA review: the script picks the 144 records to screen, joins the decisions recorded in the log, checks them and counts the Figure 1 numbers |
| `notebooks/lit_results/` | OpenAlex results (retrieved 16 December 2026), `screening_decisions.csv` and `screening_counts.json` |
| `out/` | **The results behind the report**: scores per building for every method, `summary_task5.csv` (Table 6), `paired_task5.csv` (paired tests), run times, `values.json` |
| `out_dropzeros/` | Sensitivity check quoted with Figure 6: the historic methods trained without the zero readings |
| `figs/` | Figures 5 and 6 of the report |

## How to run

Run these from this folder, in this order. Create the `out` and `out_dropzeros` folders first
(`run_historical_methods.py`, `ard_all.py`, `make_values.py` and `example_week.py` do not create them;
`analyse_task5.py` creates `figs`). Every step writes into the same `out` folder, which the later steps read.

```bash
pip install -r requirements.txt
mkdir -p out out_dropzeros                                   # on Windows: mkdir out  and  mkdir  out_dropzeros
bash download_bdg2.sh data                                   # optional: data folder is already in the repository
python make_shortlist.py data shortlist.csv                  # the 103 buildings
python run_historical_methods.py data shortlist.csv out      # takes ~15 min on 2 CPU cores = out/scores_historic.csv
python ard_all.py data shortlist.csv out/ard_relevance_1993.csv
python run_nhits.py data shortlist.csv out inputs            # takes ~15 min = out/scores_nhits_inputs_seed1.csv
python run_nhits.py data shortlist.csv out noinputs          # takes ~7 min
python run_nhits.py data shortlist.csv out transfer          # takes ~10 min (trains on Austin and tests on Tempe)
# Chronos-2 and Chronos-3: run notebooks/Chronos2_BDG2_Colab.ipynb (takes about 70 min for Chronos-2 on a Colab T4 GPU) and then copy its result files (notebooks/results/) into out/
python analyse_task5.py out figs                             # summary tables + figs/fig5_task5_results.png
python make_values.py out out/values.json                    # the numbers that are in the report
python example_week.py out out figs/fig6_example_week.png Bull_office_Lilla   # Figure 6
python run_historical_methods.py data shortlist.csv out_dropzeros --drop-zeros   # sensitivity check (zero readings left out)
```

Literature review (not part of Task 5):

```bash
pip install requests           # this is used by lit_metrics.py only
cd notebooks
python lit_metrics.py          # or run Literature_Metrics_Colab.ipynb; it needs internet access = lit_results/
python screen_titles.py        # title screening counts for Figure 1 = lit_results/screening_decisions.csv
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

## What is and is not in the repository

* `data/` holds the BDG2 files used in the report, so every script runs without downloading anything;
  `download_bdg2.sh` fetches the same files again if needed.
* The forecast files of our run (`*.parquet` in `out/` and `notebooks/results/`, `test_predictions.pkl.gz`)
  are included, so Figure 6 can be redrawn without rerunning the models.
* Results of the two trained neural networks (MacKay-style network, N-HiTS) can vary slightly between
  computers and library versions; regression, persistence, ARD and Chronos results repeat exactly.

## Reused software and data (licences)

* Building Data Genome Project 2 – CC BY-SA 4.0 – https://github.com/buds-lab/building-data-genome-project-2
* scikit-learn – BSD-3-Clause – https://github.com/scikit-learn/scikit-learn
* NeuralForecast (Nixtla) – Apache-2.0 – https://github.com/Nixtla/neuralforecast
* chronos-forecasting and Chronos model weights (Amazon) – Apache-2.0 – https://github.com/amazon-science/chronos-forecasting
* OpenAlex (literature metadata) – CC0 – https://openalex.org