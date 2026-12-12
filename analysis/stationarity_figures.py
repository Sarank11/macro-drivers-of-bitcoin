"""Figures explaining how the ADF and KPSS tests work, using the project data.
Input:  data/processed/aligned_monthly_2015_onwards.csv
Output: fig_levels_vs_changes.pdf, fig_adf_pullback.pdf, fig_adf_distribution.pdf, fig_kpss_partial_sums.pdf
Usage:  python stationarity_figures.py <aligned_monthly_csv> <output_folder>
Updated 11 Dec 2026: Figure 1 levels in real units, COVID period shaded, event lines added (supervisor meeting 4 Dec).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from statsmodels.tsa.stattools import adfuller, kpss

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
df["log_btc"] = np.log(df["btc_close"])
df["log_m2"] = np.log(df["m2"])
df["btc_logret"] = df["log_btc"].diff() * 100
df["m2_growth"] = df["log_m2"].diff() * 100
df["fedfunds_diff"] = df["fedfunds"].diff()
df["pmi_diff"] = df["pmi"].diff()

# ---------------------------------------------------------------- Figure 1
# Levels are shown in their real units (USD, $ trillion, %, index) so they read as the
# actual value each month. BTC and M2 use a log axis: same shape as the log level the
# tests use, but the tick labels are real prices. Dashed line = sample average of the
# series as tested (for BTC and M2, the average of the log, shown back in real units).
COVID_START, COVID_END = pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-01")
# Same events as the peaks and troughs chart (plot_peaks_troughs.py)
EVENTS = [(pd.Timestamp("2022-03-01"), "Ukraine +\n first hike", 0.22),
          (pd.Timestamp("2024-01-01"), "Spot BTC\n ETFs", 0.04)]
df["m2_tn"] = df["m2"] / 1e12
pairs = [
    ("btc_close", "BTC price (USD, log scale)", "btc_logret", "BTC: monthly log return (%)"),
    ("m2_tn", "US M2 money supply ($ trillion, log scale)", "m2_growth", "M2: monthly log growth (%)"),
    ("fedfunds", "Fed funds rate (%)", "fedfunds_diff", "Fed funds: monthly change (percentage points)"),
    ("pmi", "ISM PMI (index, 50 = no change)", "pmi_diff", "ISM PMI: monthly change (index points)"),
]
LOG_LEVELS = {"btc_close", "m2_tn"}
fig, axes = plt.subplots(4, 2, figsize=(9, 9.4), sharex=True)
for row, (lv, lv_t, ch, ch_t) in enumerate(pairs):
    for col, (c, t) in enumerate([(lv, lv_t), (ch, ch_t)]):
        ax = axes[row, col]
        s = df[c].dropna()
        ax.axvspan(COVID_START, COVID_END, color=ALT, alpha=0.15, lw=0, zorder=0)
        ax.plot(s.index, s, color=LINE, lw=1.4)
        if c in LOG_LEVELS:
            ax.set_yscale("log")
            ax.axhline(np.exp(np.log(s).mean()), color=MUTED, lw=0.9, ls="--")
        else:
            ax.axhline(s.mean(), color=MUTED, lw=0.9, ls="--")
        ax.set_title(t, loc="left", fontsize=9.5, color=INK, pad=3)
        tidy(ax)
        for d, *_ in EVENTS:
            ax.axvline(d, color=MUTED, lw=0.9, ls=":", zorder=1)
        if row == 1 and col == 0:   # empty space under the M2 line, so labels hide no data
            ax.text(COVID_END, 0.04, " COVID", transform=ax.get_xaxis_transform(),
                    ha="left", va="bottom", fontsize=8, color=ALT)
            for d, lab, yy in EVENTS:
                ax.text(d, yy, " " + lab, transform=ax.get_xaxis_transform(), ha="left",
                        va="bottom", fontsize=7.5, color=INK)
btc_ax = axes[0, 0]
btc_ax.yaxis.set_major_locator(FixedLocator([100, 1000, 10000, 100000]))
btc_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
btc_ax.yaxis.set_minor_locator(NullLocator())
m2_ax = axes[1, 0]
m2_ax.yaxis.set_major_locator(FixedLocator([12, 14, 16, 18, 20, 22, 24]))
m2_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}tn"))
m2_ax.yaxis.set_minor_locator(NullLocator())
for ax in axes[-1]:
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Year")
axes[0, 0].text(0.0, 1.24, "Level: the actual value each month", transform=axes[0, 0].transAxes,
                fontsize=10.5, fontweight="bold", color=INK)
axes[0, 1].text(0.0, 1.24, "Monthly change: this month minus last month", transform=axes[0, 1].transAxes,
                fontsize=10.5, fontweight="bold", color=INK)
fig.text(0.07, 0.005, "Dashed line: sample average, Jan 2015 to Sep 2026.   "
         "Shaded: COVID shock, Mar to May 2020.\n"
         "Dotted: Ukraine invasion and first Fed hike "
         "(Feb/Mar 2022), spot Bitcoin ETFs approved (Jan 2024).", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.035, 1, 0.98))
fig.savefig(out / "fig_levels_vs_changes.pdf")
fig.savefig(out / "fig_levels_vs_changes.png", dpi=150)
plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def adf_partial(y, regression):
    """Frisch-Waugh partial regression for the ADF equation.
    Returns (x, z, gamma): residualised y_{t-1}, residualised dy_t and the slope gamma,
    which equals the ADF coefficient on y_{t-1} exactly."""
    y = y.dropna().to_numpy()
    lags = adfuller(y, regression=regression, autolag="AIC")[2]
    dy = np.diff(y)
    T = len(dy)
    rows = range(lags, T)
    Y = np.array([dy[t] for t in rows])
    ylag = np.array([y[t] for t in rows])            # y_{t-1} for dy_t = y[t+1]-y[t]
    W = [np.ones(len(Y))]
    if regression == "ct":
        W.append(np.arange(1, len(Y) + 1, dtype=float))
    for j in range(1, lags + 1):
        W.append(np.array([dy[t - j] for t in rows]))
    W = np.column_stack(W)
    proj = W @ np.linalg.pinv(W)
    x = ylag - proj @ ylag
    z = Y - proj @ Y
    gamma = (x @ z) / (x @ x)
    return x, z, gamma, lags


fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, (c, reg, title) in zip(axes, [("log_btc", "ct", "BTC log price (non-stationary)"),
                                      ("btc_logret", "c", "BTC monthly log return (stationary)")]):
    x, z, g, k = adf_partial(df[c], reg)
    ax.scatter(x, z, s=14, color=LINE, alpha=0.75, edgecolor="none")
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, g * xs, color=INK, lw=1.6)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(r"$y_{t-1}$, distance from its usual path")
    ax.set_ylabel(r"$\Delta y_t$, next month's change")
    ax.text(0.03, 0.05, rf"slope $\hat\gamma = {g:.3f}$", transform=ax.transAxes,
            fontsize=10, color=INK, bbox=dict(fc="white", ec=GRID))
    tidy(ax)
fig.tight_layout()
fig.savefig(out / "fig_adf_pullback.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
rng = np.random.default_rng(1979)
T, N = 139, 20000
e = rng.standard_normal((N, T + 1))
y = np.cumsum(e, axis=1)                   # random walks: the ADF null is true
dy, ylag = np.diff(y, axis=1), y[:, :-1]
stats = np.empty(N)
for i in range(N):
    X = np.column_stack([np.ones(T), ylag[i]])
    beta, res, *_ = np.linalg.lstsq(X, dy[i], rcond=None)
    s2 = res[0] / (T - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    stats[i] = beta[1] / se
crit = np.quantile(stats, 0.05)

fig, ax = plt.subplots(figsize=(9, 4.3))
bins = np.linspace(-6, 3, 90)
ax.hist(stats, bins=bins, density=True, color=LINE, alpha=0.55, edgecolor="white", lw=0.4,
        label="ADF statistic when the series really has a unit root (20,000 simulations)")
xx = np.linspace(-6, 3, 300)
ax.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color=MUTED, lw=1.4, ls="--",
        label="Normal curve used by an ordinary t-test")
ax.axvline(crit, color=INK, lw=1.4)
ax.text(crit - 0.08, 0.60, f"5% critical value\n{crit:.2f}", ha="right", va="top", fontsize=8.5)
ax.axvline(-1.645, color=MUTED, lw=1, ls=":")
ax.text(-1.60, 0.60, "ordinary t-test\n5% cut-off -1.65", ha="left", va="top", fontsize=8.5, color=MUTED)
marks = [(-1.696, "Fed funds level"), (-2.347, "M2 growth"), (-2.997, "PMI level"), (-3.215, "Fed funds change")]
for v, lab in marks:
    ax.plot(v, 0.0, marker="v", ms=8, color=ALT, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(v, 0.035, lab, rotation=90, ha="center", va="bottom", fontsize=8, color=INK,
            transform=ax.get_xaxis_transform(),
            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9))
ax.annotate("BTC return: -10.28\n(far off the chart)", xy=(-6, 0.02), xycoords=("data", "axes fraction"),
            xytext=(-5.85, 0.30), textcoords=("data", "axes fraction"), fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="->", color=ALT, lw=0.9))
ax.set_xlim(-6, 3)
ax.set_ylim(0, 0.62)
ax.set_xlabel(r"ADF test statistic  $\hat\gamma / \mathrm{SE}(\hat\gamma)$  (constant-only version)")
ax.set_ylabel("Density")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=8)
tidy(ax)
fig.tight_layout()
fig.savefig(out / "fig_adf_distribution.pdf")
plt.close(fig)
print(f"Simulated 5% DF critical value (constant, T={T}): {crit:.3f}")


# ---------------------------------------------------------------- Figure 4
def kpss_parts(y, regression):
    y = y.dropna()
    n = len(y)
    t = np.arange(1, n + 1, dtype=float)
    X = np.column_stack([np.ones(n), t]) if regression == "ct" else np.ones((n, 1))
    beta = np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0]
    e = y.to_numpy() - X @ beta
    S = np.cumsum(e)
    stat, p, lags, _ = kpss(y, regression=regression, nlags="auto")
    # long-run variance with Bartlett weights, same lag as statsmodels
    lrv = e @ e / n
    for j in range(1, lags + 1):
        lrv += 2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / n
    scaled = S / np.sqrt(n ** 2 * lrv) * np.sqrt(n)   # S_t / (sqrt(n) * sigma_LR)
    check = np.sum(S ** 2) / (n ** 2 * lrv)
    return y.index, scaled, stat, check


fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (c, reg, title, crit5) in zip(axes, [("log_btc", "ct", "BTC log price (detrended)", 0.146),
                                              ("btc_logret", "c", "BTC monthly log return", 0.463)]):
    idx, sc, stat, check = kpss_parts(df[c], reg)
    ax.fill_between(idx, sc, 0, color=LINE, alpha=0.25, lw=0)
    ax.plot(idx, sc, color=LINE, lw=1.4)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.text(0.03, 0.06, f"KPSS stat = {stat:.3f}\n5% critical value = {crit5}",
            transform=ax.transAxes, fontsize=9, color=INK, bbox=dict(fc="white", ec=GRID))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Year")
    tidy(ax)
    print(f"KPSS {c}: statsmodels {stat:.4f}, recomputed {check:.4f}")
axes[0].set_ylabel(r"Scaled running total  $S_t / (\sqrt{T}\,\hat\sigma_{LR})$")
fig.tight_layout()
fig.savefig(out / "fig_kpss_partial_sums.pdf")
plt.close(fig)

# gamma values for the write-up
for c, reg in [("log_btc", "ct"), ("btc_logret", "c")]:
    print(c, "gamma", round(adf_partial(df[c], reg)[2], 4), "lags", adf_partial(df[c], reg)[3])
