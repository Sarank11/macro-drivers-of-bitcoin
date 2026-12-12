"""COVID-19 case study (Jan 2019 to Dec 2021) for MECH0020 "Macroeconomic Drivers of Bitcoin".
Input:  aligned_monthly_2015_onwards.csv
Output: fig_covid_zoom.pdf, fig_m2_regimes.pdf, covid_adf_results.csv, covid_key_numbers.csv
Usage:  python covid_case_study.py <aligned_monthly_csv> <output_folder>
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from statsmodels.tsa.adfvalues import mackinnonp

warnings.filterwarnings("ignore")

src = sys.argv[1] if len(sys.argv) > 1 else "aligned_monthly_2015_onwards.csv"
out = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
out.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID, LINE, ALT = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#e34948"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


df = pd.read_csv(src, parse_dates=["time"], index_col="time")
df["btc_ret"] = np.log(df["btc_close"]).diff() * 100
df["m2_growth"] = np.log(df["m2"]).diff() * 100
df["m2_tn"] = df["m2"] / 1e12
COVID = pd.to_datetime(["2020-03-01", "2020-04-01", "2020-05-01"])
C0, C1 = pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-01")

# ------------------------------------------------------------ key numbers
key = df.loc["2020-01":"2020-07", ["btc_close", "btc_ret", "fedfunds", "m2_tn", "m2_growth", "pmi"]].round(2)
key.to_csv(out / "covid_key_numbers.csv")
print(key)

# ------------------------------------------------------------ Figure A: zoom
z = df.loc["2019-01":"2021-12"]
fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True,
                         gridspec_kw={"height_ratios": [1.4, 1, 1, 1], "hspace": 0.28})
panels = [("btc_close", "Bitcoin price (USD, monthly close, log scale)"),
          ("fedfunds", "Fed funds rate (%)"),
          ("m2_tn", "US M2 money supply ($ trillion)"),
          ("pmi", "ISM Manufacturing PMI (index, 50 = no change)")]
for ax, (c, t) in zip(axes, panels):
    ax.axvspan(C0, C1, color=ALT, alpha=0.15, lw=0, zorder=0)
    ax.plot(z.index, z[c], color=LINE, lw=1.8, marker="o", ms=2.5)
    ax.set_title(t, loc="left", fontsize=10, color=INK, pad=3)
    tidy(ax)

ax = axes[0]
ax.set_yscale("log")
ax.yaxis.set_major_locator(FixedLocator([5000, 10000, 20000, 40000, 60000]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
ax.yaxis.set_minor_locator(NullLocator())
ax.text(C1, 0.95, " COVID shock\n Mar to May 2020", transform=ax.get_xaxis_transform(),
        ha="left", va="top", fontsize=8, color=ALT)


def note(ax, date, col, text, dx, dy):
    d = pd.Timestamp(date)
    ax.annotate(text, (d, df.loc[d, col]), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, color=INK, ha="left",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))


note(axes[0], "2020-03-01", "btc_close", "Mar 2020: $6,424\n(-28% in a month)", 20, -18)
note(axes[0], "2021-10-01", "btc_close", "Oct 2021: $61,358", -95, 4)
note(axes[1], "2020-04-01", "fedfunds", "1.58% to 0.05% in two months", 15, 25)
note(axes[2], "2020-04-01", "m2_tn", "Apr 2020: +6.2% in one month\n(normal: about 0.45%)", -185, 12)
note(axes[3], "2020-04-01", "pmi", "Apr 2020: 41.5", -90, 2)
axes[3].axhline(50, color=MUTED, lw=0.8)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[-1].set_xlabel("Month")
fig.text(0.07, 0.01, "Dots: monthly values. Shaded: COVID shock, Mar to May 2020. "
         "Data: TradingView (BTC, FRED FEDFUNDS, FRED M2SL), LSEG (ISM PMI).", fontsize=8, color=MUTED)
fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.07)
fig.savefig(out / "fig_covid_zoom.pdf")
fig.savefig(out / "fig_covid_zoom.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------ Figure B: M2 regimes
g = df["m2_growth"].dropna()
regimes = [("2015-02", "2020-02", "Before COVID"), ("2020-06", "2021-11", "After the spike"),
           ("2021-12", "2023-12", "Tightening"), ("2024-01", "2026-09", "Recent")]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axvspan(C0, C1, color=ALT, alpha=0.15, lw=0, zorder=0)
ax.plot(g.index, g, color=LINE, lw=1.3)
ax.axhline(g.mean(), color=MUTED, lw=0.9, ls="--")
reg_rows = []
for a, b, lab in regimes:
    seg = g[a:b]
    m = seg.mean()
    reg_rows.append((lab, a, b, round(m, 2)))
    ax.hlines(m, seg.index[0], seg.index[-1], color=INK, lw=2.2)
    ax.text(seg.index[len(seg) // 2], m + 0.45 if m > 0 else m - 0.45, f"{lab}\n{m:.2f}% a month",
            ha="center", va="bottom" if m > 0 else "top", fontsize=8, color=INK)
ax.set_ylim(-2.5, 7)
ax.set_title("M2 monthly log growth (%), with the average of each period", loc="left", fontsize=10, color=INK)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlabel("Year")
tidy(ax)
fig.text(0.07, 0.01, "Thick lines: period averages. Dashed: full-sample average (0.49%). Shaded: COVID shock.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out / "fig_m2_regimes.pdf")
fig.savefig(out / "fig_m2_regimes.png", dpi=150)
plt.close(fig)
print(pd.DataFrame(reg_rows, columns=["period", "start", "end", "mean_growth_pct"]))
print("full-sample mean", round(g.mean(), 3))


# ------------------------------------------------------------ ADF with and without COVID
def adf_fixed(y, p, pulses=(), maxlag=13):
    """ADF regression (constant only) with p lagged changes. Optional pulse dummies:
    one per COVID month plus its echoes through the lagged-change terms, so the spike
    is fully removed from the regression. Same estimation sample for every p."""
    dy = y.diff()
    X = pd.DataFrame({"const": 1.0, "ylag": y.shift(1)}, index=y.index)
    for j in range(1, p + 1):
        X[f"d{j}"] = dy.shift(j)
    for d in pulses:
        for k in range(0, p + 2):
            dd = d + pd.DateOffset(months=k)
            X[f"D{dd:%Y%m}"] = (y.index == dd).astype(float)
    dat = pd.concat([dy.rename("dy"), X], axis=1).iloc[maxlag + 1:].dropna()
    dat = dat.loc[:, (dat != 0).any()]
    m = sm.OLS(dat["dy"], dat.drop(columns="dy")).fit()
    t = m.tvalues["ylag"]
    return t, mackinnonp(t, regression="c", N=1)


replaced = g.copy()
replaced[COVID] = g[:"2020-02"].mean()
rows = []
for p in [0, 2, 7, 12]:
    for lab, series, pulses in [("original", g, ()), ("COVID pulse dummies", g, COVID),
                                ("COVID months replaced", replaced, ())]:
        t, pv = adf_fixed(series, p, pulses)
        rows.append({"lags": p, "version": lab, "adf_t": round(t, 2), "p": round(pv, 4)})
pre_t, pre_p = adf_fixed(g[:"2020-02"], 0, maxlag=0)
rows.append({"lags": 0, "version": "before COVID only (Feb 2015 to Feb 2020)", "adf_t": round(pre_t, 2), "p": round(pre_p, 6)})
res = pd.DataFrame(rows)
res.to_csv(out / "covid_adf_results.csv", index=False)
print(res.pivot(index="lags", columns="version", values="p") if False else res.to_string(index=False))
