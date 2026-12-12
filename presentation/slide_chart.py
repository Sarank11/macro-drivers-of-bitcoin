"""Compact peaks/troughs + events chart for the MECH0020 plan & progress slide.
Usage: python slide_chart.py <aligned_monthly_csv> <output_png>
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

df = pd.read_csv(sys.argv[1], parse_dates=["time"]).set_index("time")
df["m2_yoy"] = df["m2"].pct_change(12) * 100

NAVY, ORANGE, TEAL, MUTED, GRID = "#1B2A41", "#D9730D", "#2A8C82", "#5B6573", "#E3E6EA"
PEAK, TROUGH = "#C0392B", "#1E8E5A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": NAVY, "axes.labelsize": 7.5})

events = [("2020-03-01", "COVID"), ("2022-03-01", "Fed hikes"), ("2024-01-01", "Spot ETFs")]
windows = {"peak": [("2017-01", "2018-06"), ("2021-01", "2021-12"), ("2024-01", "2025-12")],
           "trough": [("2018-06", "2019-06"), ("2022-01", "2023-06")]}

fig, axes = plt.subplots(3, 1, figsize=(5.6, 3.85), sharex=True,
                         gridspec_kw={"height_ratios": [1.7, 1, 1], "hspace": 0.34})
for ax in axes:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for d, _ in events:
        ax.axvline(pd.Timestamp(d), color="#9AA1AB", lw=0.8, ls="--", zorder=0)

# Panel 1: Bitcoin (output)
ax = axes[0]
ax.plot(df.index, df["btc_close"], color=ORANGE, lw=1.6)
ax.set_yscale("log")
ax.set_ylim(150, 600000)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v/1000:,.0f}k" if v >= 1000 else f"${v:,.0f}"))
ax.set_ylabel("Price (USD, log)")
ax.set_title("Output: Bitcoin monthly close [1]; dots = cycle peaks/troughs", loc="left", fontsize=8.5, color=NAVY, pad=2, fontweight="bold")
for kind, wins in windows.items():
    for a, b in wins:
        s = df.loc[a:b, "btc_close"]
        t = s.idxmax() if kind == "peak" else s.idxmin()
        ax.scatter(t, s.loc[t], s=22, color=PEAK if kind == "peak" else TROUGH,
                   edgecolor="white", lw=1, zorder=5)
for d, lab in events:
    ax.text(pd.Timestamp(d), 330000, lab, ha="center", va="center", fontsize=7, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9AA1AB", lw=0.6))

# Panel 2: rates and liquidity (inputs)
ax = axes[1]
ax.plot(df.index, df["fedfunds"], color=NAVY, lw=1.4, label="Fed funds rate")
ax.plot(df.index, df["m2_yoy"], color=TEAL, lw=1.4, label="US M2 growth (YoY)")
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_ylabel("Rate / growth (%)")
ax.set_title("Inputs: interest rate and liquidity [1]", loc="left", fontsize=8.5, color=NAVY, pad=2, fontweight="bold")
ax.legend(loc="upper left", fontsize=6.8, frameon=False, ncol=2, handlelength=1.4, borderaxespad=0.1)
ax.set_ylim(-6, 30)

# Panel 3: ISM PMI (input)
ax = axes[2]
ax.plot(df.index, df["pmi"], color=NAVY, lw=1.4)
ax.axhline(50, color=MUTED, lw=0.6)
ax.text(pd.Timestamp("2023-01-01"), 50.8, "above 50 = expanding", ha="left", va="bottom", fontsize=6.5, color=MUTED)
ax.set_ylabel("PMI (index)")
ax.set_title("Input: ISM Manufacturing PMI [2]", loc="left", fontsize=8.5, color=NAVY, pad=2, fontweight="bold")
ax.set_xlabel("Year", labelpad=1)

axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("'%y"))
axes[-1].set_xlim(df.index[0], df.index[-1] + pd.Timedelta(days=20))
fig.align_ylabels(axes)
fig.subplots_adjust(left=0.135, right=0.99, top=0.95, bottom=0.11)
fig.savefig(sys.argv[2], dpi=300)
