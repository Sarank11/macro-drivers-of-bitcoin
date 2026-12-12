# Macroeconomic Drivers of Bitcoin

Code for my UCL MECH0020 third-year individual project, supervised by Dr Lama Hamadeh.

The project asks whether US interest rates, liquidity and industrial activity lead Bitcoin's returns, and if they do, whether that can guide how much Bitcoin to hold. The planned method is stationarity testing (ADF and KPSS), then a vector autoregression (VAR) with Granger causality tests and impulse responses. The last step is an allocation rule, backtested against buy-and-hold.

This repository holds the code only. The data is not included (see [Data](#data)).

## Contents

| File | What it does | Output |
|---|---|---|
| `analysis/plot_peaks_troughs.py` | Plots BTC and the three indicators from 2015 to 2026, with Bitcoin cycle peaks and troughs and major events marked (COVID, Ukraine invasion and first Fed hike, spot ETFs) | `peaks_troughs_events.png`, `.pdf` |
| `analysis/stationarity_checks.py` | Runs ADF (lags by AIC) and KPSS on each series as a level and as a monthly change, and saves the transformed, VAR-ready dataset | `stationarity_results.csv`, `var_ready_monthly.csv` |
| `analysis/stationarity_figures.py` | Figures explaining how the ADF and KPSS tests work, using the project data: levels against changes, the ADF regression slope, a simulated Dickey–Fuller distribution, and the KPSS running total | `fig_levels_vs_changes.pdf`, `fig_adf_pullback.pdf`, `fig_adf_distribution.pdf`, `fig_kpss_partial_sums.pdf` |
| `analysis/covid_case_study.py` | COVID-19 case study: zoomed chart of Jan 2019 to Dec 2021, M2 growth by period, and ADF tests on M2 growth with and without the COVID months | `fig_covid_zoom.pdf`, `fig_m2_regimes.pdf`, `covid_adf_results.csv`, `covid_key_numbers.csv` |
| `presentation/slide_chart.py` | Compact version of the events chart for the plan and progress presentation slide | PNG at the path given |

## Setup

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Running

Every script reads the aligned monthly dataset described below.

```bash
python analysis/stationarity_checks.py aligned_monthly_2015_onwards.csv results/
python analysis/stationarity_figures.py aligned_monthly_2015_onwards.csv figures/
python analysis/plot_peaks_troughs.py aligned_monthly_2015_onwards.csv
python analysis/covid_case_study.py aligned_monthly_2015_onwards.csv figures/
python presentation/slide_chart.py aligned_monthly_2015_onwards.csv chart.png
```

`plot_peaks_troughs.py` saves its figures in the current folder.

## Data

The data files are not in this repository. Some of them come from licensed sources that can't be redistributed (the ISM PMI comes from LSEG). The scripts expect one CSV, `aligned_monthly_2015_onwards.csv`: monthly, Jan 2015 to Sep 2026, one row per month, with these columns:

| Column | Series | Units | Source |
|---|---|---|---|
| `time` | first day of the month (`YYYY-MM-DD`) | | |
| `btc_close` | Bitcoin monthly close | USD | TradingView, INDEX:BTCUSD |
| `fedfunds` | Effective federal funds rate | % | FRED `FEDFUNDS`, via TradingView |
| `m2` | US M2 money stock | USD | FRED `M2SL`, via TradingView |
| `pmi` | ISM Manufacturing PMI, first release | index | LSEG |

FRED series are available free at <https://fred.stlouisfed.org>.
