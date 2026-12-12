"""
Stationarity checks for the MECH0020 project "Macroeconomic Drivers of Bitcoin".

Runs an Augmented Dickey-Fuller (ADF) test on each series in levels and in its
transformed form, with a KPSS test as a cross-check.

  ADF  : null = unit root (non-stationary).  p < 0.05 -> stationary
  KPSS : null = stationary.                  p > 0.05 -> stationary

Usage:
  python stationarity_checks.py <aligned_monthly_csv> <output_folder>
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")  # KPSS warns when p is outside its lookup table

ALPHA = 0.05


def run_tests(series: pd.Series, regression: str):
    s = series.dropna()
    adf_stat, adf_p, adf_lags, nobs, crit, _ = adfuller(s, regression=regression, autolag="AIC")
    kpss_stat, kpss_p, _, _ = kpss(s, regression=regression, nlags="auto")
    return {
        "n_obs": int(nobs),
        "adf_stat": round(adf_stat, 3),
        "adf_crit_5pct": round(crit["5%"], 3),
        "adf_lags": int(adf_lags),
        "adf_p": round(adf_p, 4),
        "kpss_p": round(kpss_p, 3),
        "adf_says": "stationary" if adf_p < ALPHA else "non-stationary",
        "kpss_says": "stationary" if kpss_p > ALPHA else "non-stationary",
    }


def main(csv_path: str, out_dir: str):
    df = pd.read_csv(csv_path, parse_dates=["time"], index_col="time")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Transformed series (all monthly)
    df["btc_logret"] = np.log(df["btc_close"]).diff() * 100   # BTC monthly log return, %
    df["m2_growth"] = np.log(df["m2"]).diff() * 100           # M2 monthly growth, %
    df["fedfunds_diff"] = df["fedfunds"].diff()               # change in Fed funds rate, pp
    df["pmi_diff"] = df["pmi"].diff()                         # change in PMI (only if PMI level fails)

    # (column, label, form, regression). Trending levels use constant + trend ('ct').
    tests = [
        ("btc_close", "BTC", "level (log price)", "ct"),
        ("btc_logret", "BTC", "monthly log return (%)", "c"),
        ("m2", "M2", "level (log)", "ct"),
        ("m2_growth", "M2", "monthly growth (%)", "c"),
        ("fedfunds", "FEDFUNDS", "level (%)", "c"),
        ("fedfunds_diff", "FEDFUNDS", "first difference (pp)", "c"),
        ("pmi", "ISM PMI", "level (index)", "c"),
        ("pmi_diff", "ISM PMI", "first difference", "c"),
    ]

    rows = []
    for col, label, form, reg in tests:
        s = np.log(df[col]) if col in ("btc_close", "m2") else df[col]
        r = run_tests(s, reg)
        rows.append({"series": label, "form": form, "regression": reg, **r})

    res = pd.DataFrame(rows)
    res.to_csv(out / "stationarity_results.csv", index=False)

    pd.set_option("display.width", 200)
    print(res.to_string(index=False))

    # Save the VAR-ready dataset (transformed series only)
    var_ready = df[["btc_logret", "m2_growth", "fedfunds_diff", "pmi"]].dropna()
    var_ready.to_csv(out / "var_ready_monthly.csv")
    print(f"\nVAR-ready rows: {len(var_ready)} ({var_ready.index[0]:%b %Y} to {var_ready.index[-1]:%b %Y})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
