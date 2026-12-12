"""Peaks and troughs of BTC and the three macro indicators, Jan 2015 to Sep 2026,
with major real-world events marked. Input: data/processed/aligned_monthly_2015_onwards.csv
Outputs: peaks_troughs_events.png (slides) and peaks_troughs_events.pdf (Overleaf)."""
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

src = sys.argv[1] if len(sys.argv) > 1 else "aligned_monthly_2015_onwards.csv"
df = pd.read_csv(src, parse_dates=["time"]).set_index("time")
df["m2_yoy"] = df["m2"].pct_change(12) * 100

INK, MUTED, GRID, LINE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
EVENT, PEAK, TROUGH = "#8a8984", "#e34948", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

events = [  # (date, short label)
    ("2020-03-01", "COVID crash (Mar 2020)"),
    ("2022-02-01", "Russia invades Ukraine (Feb 2022), first Fed hike a month later"),
    ("2024-01-01", "Spot BTC ETFs approved (Jan 2024)"),
]

# BTC cycle peaks/troughs: highest / lowest monthly close in each window
windows = {"peak": [("2017-01", "2018-06"), ("2021-01", "2021-12"), ("2024-01", "2025-12")],
           "trough": [("2018-06", "2019-06"), ("2022-01", "2023-06"), ("2025-11", "2026-09")]}

fig, axes = plt.subplots(4, 1, figsize=(10, 10.5), sharex=True,
                         gridspec_kw={"height_ratios": [1.6, 1, 1, 1], "hspace": 0.12})
panels = [
    ("btc_close", "Bitcoin (USD, monthly close, log scale)"),
    ("fedfunds", "Federal funds rate (%)"),
    ("m2_yoy", "US M2 money supply, year-on-year growth (%)"),
    ("pmi", "ISM Manufacturing PMI (first release; above 50 = expansion, below = contraction)"),
]
for ax, (col, title) in zip(axes, panels):
    ax.plot(df.index, df[col], color=LINE, lw=1.8)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for i, (d, _) in enumerate(events, 1):
        ax.axvline(pd.Timestamp(d), color=EVENT, lw=1, ls="--", zorder=0)

# BTC panel
ax = axes[0]
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
for kind, wins in windows.items():
    for a, b in wins:
        s = df.loc[a:b, "btc_close"]
        t = s.idxmax() if kind == "peak" else s.idxmin()
        v = s.loc[t]
        ax.scatter(t, v, s=40, color=PEAK if kind == "peak" else TROUGH,
                   edgecolor="white", lw=1.5, zorder=5)
        dy = 10 if kind == "peak" else -16
        ax.annotate(f"{t:%b %Y}\n${v:,.0f}", (t, v), xytext=(0, dy),
                    textcoords="offset points", ha="center",
                    va="bottom" if kind == "peak" else "top", fontsize=8, color=INK)
ax.set_ylim(150, 400000)
for i, (d, _) in enumerate(events, 1):
    ax.text(pd.Timestamp(d), 300000, str(i), ha="center", va="center", fontsize=8,
            color="white", bbox=dict(boxstyle="circle,pad=0.25", fc=EVENT, ec="none"))

axes[2].axhline(0, color=MUTED, lw=0.8)
axes[3].axhline(50, color=MUTED, lw=0.8)

axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlim(df.index[0], df.index[-1] + pd.Timedelta(days=20))

key = "   ".join(f"({i}) {lab}" for i, (d, lab) in enumerate(events, 1))
fig.text(0.07, 0.035, "Dashed lines: " + key, fontsize=8, color=MUTED)
fig.text(0.07, 0.018, "Red dots: Bitcoin cycle peaks; green dots: cycle troughs (highest/lowest monthly close). "
         "Sources: TradingView (BTC, FRED FEDFUNDS, FRED M2SL), LSEG (ISM PMI).", fontsize=8, color=MUTED)
fig.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.08)
fig.savefig("peaks_troughs_events.png", dpi=200)
fig.savefig("peaks_troughs_events.pdf")
print(df.loc[["2020-03-01", "2021-11-01", "2022-06-01", "2022-12-01"], ["btc_close", "fedfunds", "m2_yoy", "pmi"]].round(2))
print("M2 YoY max:", df["m2_yoy"].idxmax().date(), round(df["m2_yoy"].max(), 1),
      "| min:", df["m2_yoy"].idxmin().date(), round(df["m2_yoy"].min(), 1))
