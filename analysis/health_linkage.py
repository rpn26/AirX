"""Health linkage: rush-hour PM2.5 signals vs same-day asthma/respiratory ER visits.

Part 1: I-MR charts of daily ER visits (EpiQuery syndromic data), same limits and
run rule as the PM2.5 charts in spc_imr.py.
Part 2: one-sided permutation test (Workshop 12 style) of mean ER visits on days the
borough's monitor was above its UCL vs all other monitored days, plain and with the
flags shuffled within calendar month.

Reads results/spc_daily_values.csv, so run spc_imr.py first.
Raw data files are only read, never modified. No regression.

Run from the repo root:  python analysis/health_linkage.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Same constants, limits and run rule as the PM2.5 charts
from spc_imr import (BOROUGH, D2, D4, END, FIG_W, FLAG, HOLIDAYS, INK, LABEL_FS, LW,
                     MS, MUTED, ORDER, RUN_LENGTH, START, SUPTITLE_FS, TITLE_FS, imr,
                     label_lines, run_flags, with_gap_breaks)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ER_FILES = {"Asthma": "Asthma_Data.csv", "Respiratory": "Respiratory.csv"}
BOROUGHS = [BOROUGH[m] for m in ORDER]
MONITOR = {b: m for m, b in BOROUGH.items()}
ALL_AGES = "All age groups"  # EpiQuery's total over the four age groups

# The four dates where at least one monitor was above its PM2.5 UCL
SIGNAL_DATES = pd.to_datetime(["2026-08-11", "2026-08-13", "2026-09-01", "2026-10-02"])

N_SHUFFLES = 10_000
SEED = 5300
MIN_FLAGGED = 3


# Data ###############################################################

def load_er():
    """All days (weekends too, for the lag-1 check), boroughs and Citywide, all ages."""
    frames = []
    for outcome, f in ER_FILES.items():
        # EpiQuery exports are UTF-16, tab-separated, with "1,016"-style thousands
        d = pd.read_csv(ROOT / f, sep="\t", encoding="utf-16", thousands=",")
        d.columns = [c.strip() for c in d.columns]
        frames.append(pd.DataFrame({
            "outcome": outcome,
            "borough": d["Dim1Value"].str.strip(),
            "age": d["Dim2Value"].str.strip(),
            "date": pd.to_datetime(d["Date"].str.strip(), format="%m/%d/%y"),
            "visits": d.iloc[:, -1].astype(float)}))
    er = pd.concat(frames, ignore_index=True)
    return er[er["date"].between(START, END)].reset_index(drop=True)


def weekdays(d):
    return d[(d["date"].dt.dayofweek < 5)
             & ~d["date"].isin(pd.to_datetime(HOLIDAYS))].copy()


# Part 1: I-MR charts of ER visits #####################################

def er_imr(er):
    """I-MR on weekday all-ages visits for every outcome x borough."""
    rows, limit_rows = [], []
    wk = weekdays(er[er["borough"].isin(BOROUGHS) & (er["age"] == ALL_AGES)])
    for (outcome, borough), d in wk.groupby(["outcome", "borough"]):
        d = d.sort_values("date").copy()
        mr, lim = imr(d["visits"])
        d["moving_range"] = mr
        d["above_ucl"] = d["visits"] > lim["ucl"]
        d["below_lcl"] = d["visits"] < lim["lcl"]
        d["mr_above_ucl"] = d["moving_range"] > lim["mr_ucl"]
        side_above = (d["visits"] > lim["center_line"]).to_numpy()
        d["in_run_8"] = run_flags(side_above)
        d["run_above"] = d["in_run_8"] & side_above
        # Same signal definition as the PM2.5 advisory: above UCL or in a run above the CL
        d["er_signal"] = d["above_ucl"] | d["run_above"]
        rows.append(d)
        limit_rows.append({"outcome": outcome, "borough": borough, **lim})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(limit_rows)


def signal_table(charts, pm):
    """For each of the four PM2.5 signal dates: was ER also a signal, per borough?"""
    own = pm[pm["above_ucl"]].assign(borough=lambda x: x["monitor"].map(BOROUGH))
    own = set(zip(own["borough"], own["date"]))
    t = charts[charts["date"].isin(SIGNAL_DATES)].copy()
    t["own_monitor_above_ucl"] = [(b, dt) in own for b, dt in zip(t["borough"], t["date"])]
    cols = ["outcome", "borough", "date", "own_monitor_above_ucl", "visits",
            "above_ucl", "run_above", "mr_above_ucl", "er_signal"]
    return t[cols].sort_values(["outcome", "borough", "date"])


def finish(fig, axes, title, path, handles, top_in=1.5):
    for ax in axes.flat:
        ax.grid(axis="y", color="#E5E5E5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
    fig.suptitle(title, fontsize=SUPTITLE_FS, fontweight="bold")
    height = fig.get_figheight()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.70 / height),
               ncol=len(handles), fontsize=LABEL_FS, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 1])
    fig.subplots_adjust(top=1 - top_in / height)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def legend_handles():
    return [Line2D([], [], color=FLAG, marker="D", ls="", ms=8, label="beyond control limit")]


def plot_individuals(charts, limits, path):
    """Rows = boroughs, columns = Asthma / Respiratory, all ages."""
    outcomes = list(ER_FILES)
    fig, axes = plt.subplots(len(BOROUGHS), len(outcomes),
                             figsize=(FIG_W * 1.5, 3.2 * len(BOROUGHS)), sharex=True)
    lim_idx = limits.set_index(["outcome", "borough"])
    for r, borough in enumerate(BOROUGHS):
        for c, outcome in enumerate(outcomes):
            ax = axes[r, c]
            d = charts[(charts["outcome"] == outcome) & (charts["borough"] == borough)]
            lim = lim_idx.loc[(outcome, borough)]
            line = with_gap_breaks(d, "visits")
            ax.plot(line["date"], line["visits"], color=INK, lw=LW, marker="o", ms=MS, zorder=3)
            ax.axhline(lim["center_line"], color="#2E6DB4", lw=LW)
            for y in (lim["ucl"], lim["lcl"]):
                ax.axhline(y, color=FLAG, lw=LW)
            out = d[d["above_ucl"] | d["below_lcl"]]
            ax.scatter(out["date"], out["visits"], s=110, marker="D", color=FLAG, zorder=5)
            ax.set_ylim(max(0, min(lim["lcl"], d["visits"].min())) * 0.9,
                        max(lim["ucl"], d["visits"].max()) * 1.05)
            label_lines(ax, [(lim["ucl"], f"UCL {lim['ucl']:.0f}"),
                             (lim["center_line"], f"CL {lim['center_line']:.0f}"),
                             (lim["lcl"], f"LCL {lim['lcl']:.0f}")])
            if c == 0:
                ax.set_ylabel("ER visits / day")
            ax.set_title(f"{borough}: {outcome.lower()} ({MONITOR[borough]})",
                         loc="left", fontsize=TITLE_FS, fontweight="bold")
    finish(fig, axes, "Weekday asthma and respiratory ER visits, individuals charts, "
           "Aug 1 – Oct 27, 2026\n(all ages; limits from full period)", path, legend_handles())


def plot_moving_range(charts, limits, path):
    outcomes = list(ER_FILES)
    fig, axes = plt.subplots(len(BOROUGHS), len(outcomes),
                             figsize=(FIG_W * 1.5, 2.9 * len(BOROUGHS)), sharex=True)
    lim_idx = limits.set_index(["outcome", "borough"])
    for r, borough in enumerate(BOROUGHS):
        for c, outcome in enumerate(outcomes):
            ax = axes[r, c]
            d = charts[(charts["outcome"] == outcome) & (charts["borough"] == borough)]
            lim = lim_idx.loc[(outcome, borough)]
            line = with_gap_breaks(d, "moving_range")
            ax.plot(line["date"], line["moving_range"], color=INK, lw=LW, marker="o", ms=MS)
            ax.axhline(lim["mr_bar"], color="#2E6DB4", lw=LW)
            ax.axhline(lim["mr_ucl"], color=FLAG, lw=LW)
            out = d[d["mr_above_ucl"]]
            ax.scatter(out["date"], out["moving_range"], s=110, marker="D", color=FLAG, zorder=5)
            label_lines(ax, [(lim["mr_ucl"], f"UCL {lim['mr_ucl']:.0f}"),
                             (lim["mr_bar"], f"MR̄ {lim['mr_bar']:.0f}")])
            if c == 0:
                ax.set_ylabel("Moving range")
            ax.set_title(f"{borough}: {outcome.lower()} moving range",
                         loc="left", fontsize=TITLE_FS, fontweight="bold")
    finish(fig, axes, "Weekday asthma and respiratory ER visits, moving-range charts, "
           "Aug 1 – Oct 27, 2026\n(all ages; limits from full period)", path, legend_handles())


# Part 2: permutation test ############################################

def shuffled_flags(flags, strata, rng):
    """N_SHUFFLES rows of the flags, each shuffled only within its stratum.

    Sorting stratum + uniform noise orders positions by stratum, random inside each,
    so moving flags from that order back onto the stable stratum order is a
    within-stratum shuffle. One stratum = the plain Workshop 12 shuffle.
    """
    codes = pd.factorize(strata)[0]
    base = np.argsort(codes, kind="stable")
    order = np.argsort(codes + rng.random((N_SHUFFLES, len(flags))), axis=1)
    out = np.empty((N_SHUFFLES, len(flags)), dtype=bool)
    out[:, base] = flags[order]
    return out


def diff_of_means(y, flags):
    """Mean on flagged days minus mean on unflagged days; works on one row or many."""
    f = flags.astype(float)
    n_f = f.sum(axis=-1)
    return (f @ y) / n_f - ((1 - f) @ y) / (len(y) - n_f)


def permutation_test(y, flags, strata_plain, strata_month, rng):
    with np.errstate(invalid="ignore"):
        obs = diff_of_means(y, flags)
    out = {"n_days": len(y), "n_flagged": int(flags.sum()),
           "mean_flagged": y[flags].mean() if flags.any() else np.nan,
           "mean_unflagged": y[~flags].mean(), "difference": obs}
    for name, strata in [("plain", strata_plain), ("within_month", strata_month)]:
        if not flags.any():
            out[f"p_value_{name}"] = np.nan
            continue
        dbar = diff_of_means(y, shuffled_flags(flags, strata, rng))
        # 1-tailed: share of shuffles at least as large as observed (Workshop 12)
        out[f"p_value_{name}"] = (dbar >= obs).mean()
    return out


def linkage_data(er, pm, lag):
    """One row per monitored weekday per borough: flag + ER visits `lag` days later."""
    d = pm.assign(borough=lambda x: x["monitor"].map(BOROUGH))[
        ["borough", "date", "above_ucl"]].copy()
    if lag:
        # Friday's next day is a Saturday (~15-20% fewer visits), so keep Mon-Thu only
        d = d[d["date"].dt.dayofweek < 4]
    d["er_date"] = d["date"] + pd.Timedelta(days=lag)
    e = er[er["age"] == ALL_AGES].pivot_table(index=["borough", "date"], columns="outcome",
                                              values="visits").reset_index()
    d = d.merge(e.rename(columns={"date": "er_date"}), on=["borough", "er_date"], how="inner")
    d["month"] = d["date"].dt.month
    return d


def run_tests(er, pm, rng):
    rows = []
    for lag in (0, 1):
        data = linkage_data(er, pm, lag)
        for outcome in ER_FILES:
            for borough in BOROUGHS:
                d = data[data["borough"] == borough]
                res = permutation_test(d[outcome].to_numpy(), d["above_ucl"].to_numpy(),
                                       np.zeros(len(d)), d["month"].to_numpy(), rng)
                rows.append({"outcome": outcome, "lag_days": lag, "borough": borough,
                             "monitor": MONITOR[borough], "units": "visits/day", **res})
            # Pooled: boroughs differ ~5x in size, so put each on % of its own weekday mean
            # and only shuffle flags within borough (within borough x month for v2)
            pct = 100 * data[outcome] / data.groupby("borough")[outcome].transform("mean")
            res = permutation_test(pct.to_numpy(), data["above_ucl"].to_numpy(),
                                   data["borough"].to_numpy(),
                                   (data["borough"] + data["month"].astype(str)).to_numpy(), rng)
            rows.append({"outcome": outcome, "lag_days": lag, "borough": "Pooled",
                         "monitor": "all 5", "units": "% of borough mean", **res})
    out = pd.DataFrame(rows)
    out["informative"] = out["n_flagged"] >= MIN_FLAGGED
    return out


# Summary #############################################################

def fmt_p(p):
    return "<0.0001" if p == 0 else f"{p:.3f}"


def write_summary(limits, sig, perm, path):
    hits = sig[sig["er_signal"]]
    own_hits = hits[hits["own_monitor_above_ucl"]]

    same = perm[perm["lag_days"] == 0]
    lines = [
        "# Health linkage: rush-hour PM2.5 signals vs ER visits",
        "",
        "Generated by `analysis/health_linkage.py`. Weekdays only, Aug 1 – Oct 27, 2026, "
        "Labor Day and Columbus Day excluded. ER data: NYC EpiQuery syndromic surveillance "
        "(asthma and respiratory ER visits, daily counts by borough, all ages combined).",
        "",
        "## Part 1: Do ER visits show signals on the PM2.5 signal days?",
        "",
        f"Each borough's daily ER visits got an I-MR chart with the same rules as PM2.5 "
        f"(limits = mean ± 3·MR̄/{D2}, MR UCL = {D4}·MR̄, signal = above UCL or in a run of "
        f"{RUN_LENGTH} above the center line). The four PM2.5 signal dates are Aug 11, Aug 13, "
        "Sep 1 and Oct 2.",
        "",
        f"- {len(hits)} of {len(sig)} borough/outcome/date checks were ER signals; "
        f"{len(own_hits)} of those were on a day the borough's *own* monitor was above its UCL.",
    ]
    for _, r in hits.iterrows():
        why = "above UCL" if r["above_ucl"] else "run of 8 above CL"
        own = "own monitor flagged" if r["own_monitor_above_ucl"] else "own monitor not flagged"
        lines.append(f"  - {r['borough']}, {r['outcome'].lower()}, {r['date']:%b %d}: "
                     f"{r['visits']:.0f} visits ({why}; {own})")
    lines += [
        "- Charts: `er_i_charts.png` (individuals) and `er_mr_charts.png` (moving range); "
        "details per date in `er_signal_dates.csv`.",
        "",
        "## Part 2: Permutation test (same-day)",
        "",
        "Flag = the borough's monitor was above its PM2.5 UCL that day. Statistic = mean ER "
        f"visits on flagged days minus unflagged days, one-sided, {N_SHUFFLES:,} shuffles, "
        f"seed {SEED}. *Plain* shuffles the flags over all days; *within month* only shuffles "
        "them inside each calendar month, which removes the Aug→Oct seasonal rise.",
        "",
        "| Outcome | Borough | n flagged | Flagged mean | Unflagged mean | Difference "
        "| p (plain) | p (within month) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in same.iterrows():
        note = "" if r["informative"] else " †"
        unit = "%" if r["borough"] == "Pooled" else ""
        lines.append(f"| {r['outcome']} | {r['borough']}{note} | {r['n_flagged']} "
                     f"| {r['mean_flagged']:.1f}{unit} | {r['mean_unflagged']:.1f}{unit} "
                     f"| {r['difference']:+.1f}{unit} | {fmt_p(r['p_value_plain'])} "
                     f"| {fmt_p(r['p_value_within_month'])} |")
    lines += [
        "",
        f"† Fewer than {MIN_FLAGGED} flagged days: the test is not informative for this borough.",
        "Pooled rows use each borough's visits as a % of its own weekday average (boroughs "
        "differ ~5× in size) and shuffle flags only within borough.",
        "A lag-1 (next-day) version is in `permutation_results.csv` (lag_days = 1); it uses "
        "Mon–Thu monitor days only, because a Friday's next day is a lower-volume Saturday.",
        "",
        "## Caveats",
        "",
        "- **Very low power.** Only four dates had any monitor above its UCL, and each borough "
        "has 1–4 flagged days. A null result here is not evidence of no effect.",
        "- **Seasonality.** ER visits rise steadily from August to October (respiratory ~+40%) "
        "while PM2.5 falls, and most flags are in August. The plain test is biased against "
        "finding a link; the within-month version controls for this but leaves very few "
        "flagged days in each month to shuffle.",
        "- **Short date range.** 60 weekdays (fewer for monitors with outages); ER limits are "
        "computed over a trending series, so runs mostly reflect the season, not PM2.5.",
        "- **Same-day only** (plus a small lag-1 check). Health effects of PM2.5 can lag "
        "several days.",
        "- **Spatial mismatch.** One roadside monitor stands in for a whole borough.",
        "- **Provisional data.** EpiQuery marks the most recent two weeks (mid–late Oct) as "
        "not final.",
        "- **Many comparisons** (2 outcomes × 6 groups × 2 versions × 2 lags); a single "
        "p < 0.05 should not be read as a finding on its own.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    er = load_er()
    pm = pd.read_csv(RESULTS / "spc_daily_values.csv", parse_dates=["date"])

    pm_dates = pd.DatetimeIndex(sorted(pm.loc[pm["above_ucl"], "date"].unique()))
    if not pm_dates.equals(SIGNAL_DATES):
        print(f"WARNING: PM2.5 UCL dates in spc_daily_values.csv are {list(pm_dates.date)}")

    charts, limits = er_imr(er)
    sig = signal_table(charts, pm)
    perm = run_tests(er, pm, rng)

    limits.round(3).to_csv(RESULTS / "er_imr_limits.csv", index=False)
    sig.to_csv(RESULTS / "er_signal_dates.csv", index=False)
    perm.round(4).to_csv(RESULTS / "permutation_results.csv", index=False)
    plot_individuals(charts, limits, RESULTS / "er_i_charts.png")
    plot_moving_range(charts, limits, RESULTS / "er_mr_charts.png")
    write_summary(limits, sig, perm, RESULTS / "health_linkage_summary.md")

    pd.set_option("display.width", 200)
    print(limits.round(1).to_string(index=False))
    print("\nER signals on PM2.5 signal dates (all ages):")
    print(sig[sig["er_signal"]].to_string(index=False))
    print("\nPermutation tests:")
    print(perm.drop(columns=["monitor", "units"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
