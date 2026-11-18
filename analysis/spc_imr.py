"""I-MR control charts for weekday rush-hour PM2.5 at the 5 AirX monitors.

Method follows "3. Statistical Process Control" in Preliminary Results.docx.
Raw data files are only read, never modified.

Run from the repo root:  python analysis/spc_imr.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PM_FILES = ["August_PM2.5.csv", "September_PM2.5.csv", "October_PM2.5.csv"]

# Site IDs from the Measures table in Preliminary Results.docx
MONITORS = {
    "36061NY09929": "Midtown-DOT",
    "36005NY12387": "Cross Bronx Expy",
    "36047NY07974": "BQE",
    "36081NY07615": "Van Wyck",
    "36085NY03820": "SI Expwy",
}
ORDER = list(MONITORS.values())
# Borough from the county FIPS code in each site ID (061, 005, 047, 081, 085)
BOROUGH = {
    "Midtown-DOT": "Manhattan",
    "Cross Bronx Expy": "Bronx",
    "BQE": "Brooklyn",
    "Van Wyck": "Queens",
    "SI Expwy": "Staten Island",
}

START, END = "2026-08-01", "2026-10-27"
HOLIDAYS = ["2026-09-07", "2026-10-12"]  # Labor Day, Columbus Day
RUSH_HOURS = [6, 7, 8, 9, 16, 17, 18, 19]  # hour-start, 6-10 AM and 4-8 PM ET
MIN_READINGS = 6

# I-MR constants for moving ranges of size 2
D2 = 1.128
D4 = 3.267
RUN_LENGTH = 8

EPA_24HR = 35.0
EPA_ANNUAL = 9.0

# Weekends + a holiday leave up to 4 days between points; longer is a monitor outage
MAX_GAP_DAYS = 4

INK, MUTED, FLAG = "#333333", "#888888", "#C0392B"

# Sized so the figures stay readable when pasted at page width in a Word doc
FIG_W = 10
LABEL_FS, TITLE_FS, SUPTITLE_FS = 12, 14, 15
LW, MS = 2.0, 5.5
plt.rcParams.update({"font.size": 13, "axes.labelsize": 13,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})


def daily_rush_hour():
    raw = pd.concat([pd.read_csv(ROOT / f) for f in PM_FILES], ignore_index=True)
    raw["SiteID"] = raw["SiteID"].str.strip()
    raw = raw[raw["SiteID"].isin(MONITORS)].copy()
    raw["monitor"] = raw["SiteID"].map(MONITORS)

    local = (pd.to_datetime(raw["ObservationTimeUTC"])
             .dt.tz_localize("UTC").dt.tz_convert("America/New_York"))
    raw["date"] = local.dt.tz_localize(None).dt.normalize()
    raw["hour"] = local.dt.hour

    rush = raw[
        raw["hour"].isin(RUSH_HOURS)
        & (raw["date"].dt.dayofweek < 5)
        & raw["date"].between(START, END)
        & ~raw["date"].isin(pd.to_datetime(HOLIDAYS))
    ]
    daily = (rush.groupby(["monitor", "date"])["Value"]
             .agg(pm25="mean", n_readings="count").reset_index())
    dropped = daily[daily["n_readings"] < MIN_READINGS]
    daily = daily[daily["n_readings"] >= MIN_READINGS].reset_index(drop=True)
    return daily, dropped


def run_flags(above):
    """Mark every point that belongs to a run of RUN_LENGTH+ on one side of the CL."""
    flags = np.zeros(len(above), dtype=bool)
    start = 0
    for i in range(1, len(above) + 1):
        if i == len(above) or above[i] != above[start]:
            if i - start >= RUN_LENGTH:
                flags[start:i] = True
            start = i
    return flags


def imr(series):
    x = series.to_numpy()
    mr = np.abs(np.diff(x, prepend=np.nan))
    mr_bar = np.nanmean(mr)
    cl = x.mean()
    sigma = mr_bar / D2
    limits = {"n_days": len(x), "center_line": cl, "mr_bar": mr_bar, "sigma": sigma,
              "ucl": cl + 3 * sigma, "lcl": cl - 3 * sigma, "mr_ucl": D4 * mr_bar}
    return mr, limits


def analyze(daily):
    rows, limit_rows = [], []
    for name in ORDER:
        d = daily[daily["monitor"] == name].sort_values("date").copy()
        mr, lim = imr(d["pm25"])
        d["moving_range"] = mr
        d["above_ucl"] = d["pm25"] > lim["ucl"]
        d["below_lcl"] = d["pm25"] < lim["lcl"]
        d["mr_above_ucl"] = d["moving_range"] > lim["mr_ucl"]
        d["side"] = np.where(d["pm25"] > lim["center_line"], "above", "below")
        d["in_run_8"] = run_flags((d["side"] == "above").to_numpy())
        # Advisory signal per the doc: above UCL, or part of a run above the CL
        d["advisory_signal"] = d["above_ucl"] | (d["in_run_8"] & (d["side"] == "above"))
        rows.append(d)
        limit_rows.append({"monitor": name, **lim})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(limit_rows)


def with_gap_breaks(d, col):
    """Insert NaN rows at outages so the line is not drawn across them."""
    d = d[["date", col]]
    gap = d["date"].diff() > pd.Timedelta(days=MAX_GAP_DAYS)
    breaks = pd.DataFrame({"date": d.loc[gap, "date"] - pd.Timedelta(days=1), col: np.nan})
    return pd.concat([d, breaks]).sort_values("date")


def label_lines(ax, items):
    """Write limit labels at the right edge, nudged apart so close lines don't collide."""
    lo, hi = ax.get_ylim()
    gap = 0.085 * (hi - lo)
    items = sorted(items)
    ys = [items[0][0]]
    for y, _ in items[1:]:
        ys.append(max(y, ys[-1] + gap))
    for y, (_, txt) in zip(ys, items):
        ax.text(1.01, y, txt, transform=ax.get_yaxis_transform(),
                fontsize=LABEL_FS, va="center", color=INK)


def finish(fig, axes, title, path, handles):
    for ax in axes:
        ax.grid(axis="y", color="#E5E5E5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle(title, fontsize=SUPTITLE_FS, fontweight="bold")
    height = fig.get_figheight()  # title + legend need a fixed ~1 in, not a fraction
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.70 / height),
               ncol=len(handles), fontsize=LABEL_FS, frameon=False)
    fig.tight_layout(rect=[0, 0, 0.87, 1])
    fig.subplots_adjust(top=1 - 1.5 / height)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_individuals(charts, limits, path):
    fig, axes = plt.subplots(len(ORDER), 1, figsize=(FIG_W, 3.2 * len(ORDER)), sharex=True)
    for ax_i, name in zip(axes, ORDER):
        d = charts[charts["monitor"] == name]
        lim = limits.set_index("monitor").loc[name]

        line = with_gap_breaks(d, "pm25")
        ax_i.plot(line["date"], line["pm25"], color=INK, lw=LW, marker="o", ms=MS, zorder=3)
        ax_i.axhline(lim["center_line"], color="#2E6DB4", lw=LW)
        for y in (lim["ucl"], lim["lcl"]):
            ax_i.axhline(y, color=FLAG, lw=LW)
        ax_i.axhline(EPA_ANNUAL, color=MUTED, lw=1.6, ls="--")
        labels = [(lim["ucl"], f"UCL {lim['ucl']:.1f}"),
                  (lim["center_line"], f"CL {lim['center_line']:.1f}"),
                  (lim["lcl"], f"LCL {lim['lcl']:.1f}"), (EPA_ANNUAL, "EPA annual 9")]

        out = d[d["above_ucl"] | d["below_lcl"]]
        ax_i.scatter(out["date"], out["pm25"], s=110, marker="D", color=FLAG,
                     zorder=5, label="beyond control limit")

        # Fit the axis to the data; the EPA 24-hr line only shows where readings reach it
        top = max(lim["ucl"], d["pm25"].max()) + 3
        if top > EPA_24HR:
            ax_i.axhline(EPA_24HR, color=MUTED, lw=1.6, ls="--")
            labels.append((EPA_24HR, "EPA 24-hr 35"))
        ax_i.set_ylim(min(0, lim["lcl"]) - 1, top)
        label_lines(ax_i, labels)
        ax_i.set_ylabel("PM2.5 (µg/m³)")
        ax_i.set_title(f"{BOROUGH[name]}: {name} individuals (n={int(lim['n_days'])} days)",
                       loc="left", fontsize=TITLE_FS, fontweight="bold")

    finish(fig, axes, "Weekday rush-hour PM2.5 individuals charts, Aug 1 – Oct 27, 2026\n"
           "(limits from full period; dashed = EPA reference lines)", path,
           axes[0].get_legend_handles_labels()[0])


def plot_moving_range(charts, limits, path):
    fig, axes = plt.subplots(len(ORDER), 1, figsize=(FIG_W, 2.9 * len(ORDER)), sharex=True)
    for ax_mr, name in zip(axes, ORDER):
        d = charts[charts["monitor"] == name]
        lim = limits.set_index("monitor").loc[name]

        line = with_gap_breaks(d, "moving_range")
        ax_mr.plot(line["date"], line["moving_range"], color=INK, lw=LW, marker="o", ms=MS)
        ax_mr.axhline(lim["mr_bar"], color="#2E6DB4", lw=LW)
        ax_mr.axhline(lim["mr_ucl"], color=FLAG, lw=LW)
        mr_out = d[d["mr_above_ucl"]]
        ax_mr.scatter(mr_out["date"], mr_out["moving_range"], s=110, marker="D",
                      color=FLAG, zorder=5, label="beyond control limit")
        label_lines(ax_mr, [(lim["mr_ucl"], f"UCL {lim['mr_ucl']:.1f}"),
                         (lim["mr_bar"], f"MR̄ {lim['mr_bar']:.1f}")])
        ax_mr.set_ylabel("Moving range")
        ax_mr.set_title(f"{BOROUGH[name]}: {name} moving range", loc="left",
                        fontsize=TITLE_FS, fontweight="bold")

    handles = [h for ax in axes for h in ax.get_legend_handles_labels()[0]][:1]
    finish(fig, axes, "Weekday rush-hour PM2.5 moving-range charts, Aug 1 – Oct 27, 2026\n"
           "(limits from full period)", path, handles)


def main():
    RESULTS.mkdir(exist_ok=True)
    daily, dropped = daily_rush_hour()
    charts, limits = analyze(daily)

    charts.drop(columns=["side"]).to_csv(RESULTS / "spc_daily_values.csv", index=False)
    limits.round(3).to_csv(RESULTS / "spc_limits.csv", index=False)
    flagged = charts[charts[["above_ucl", "below_lcl", "mr_above_ucl", "in_run_8"]].any(axis=1)]
    flagged.drop(columns=["side"]).to_csv(RESULTS / "spc_flags.csv", index=False)
    plot_individuals(charts, limits, RESULTS / "spc_i_charts.png")
    plot_moving_range(charts, limits, RESULTS / "spc_mr_charts.png")

    print(f"Dropped {len(dropped)} monitor-days with < {MIN_READINGS} readings")
    print(limits.round(2).to_string(index=False))
    summary = charts.groupby("monitor")[["above_ucl", "below_lcl", "mr_above_ucl",
                                         "in_run_8", "advisory_signal"]].sum()
    print(summary.loc[ORDER].to_string())


if __name__ == "__main__":
    main()
