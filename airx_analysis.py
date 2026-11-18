"""
AirX -- Rush-hour PM2.5 and asthma / respiratory ER visits in NYC
=================================================================

One command runs everything, from the top of the repository:

    python airx_analysis.py

What it does, in order (one function per step, run one after another):

  1. Data prep (ET conversion)
       - PM2.5 monitor readings and Central Park weather arrive in UTC; both are
         converted to US Eastern time (America/New_York) BEFORE rush hours are
         selected.
       - EpiQuery ER counts are already local calendar dates (no conversion).
       - Builds one row per borough x weekday with the rush-hour average PM2.5
         (6-10 AM and 4-8 PM ET), rush-hour temperature and humidity, and the
         ER visit counts for each age group.
  2. Bivariate regression (baseline, Silverman & Ito 2010)
       visits ~ PM2.5 + borough fixed effects
  3. Multivariate regression (primary model, Mireku et al. 2009)
       visits ~ PM2.5 + temperature + humidity + borough fixed effects + day of week
     Both are negative binomial count models, fit separately for each age group
     (0-4, 5-17, 18-64, 65+) and each outcome (asthma, respiratory). Both are also
     re-run without the last two weeks (Oct 14-27), which EpiQuery says may
     still be revised.
     Robustness: the multivariate model plus a linear time trend. Visits rise
     sharply from August to October (back-to-school / viral season) while
     temperature falls, so temperature can partly stand in for season; the
     trend term separates the two.
  4. Statistical process control
       Individuals and moving-range (I-MR) charts of daily rush-hour PM2.5 for
       each borough's monitor, with the 8 tests for special causes and the EPA
       35 and 9 ug/m3 reference lines.

Outputs go to outputs/ (data/, tables/, charts/) plus outputs/results.md, a
summary of the key numbers for the Preliminary Results write-up.

Course code: the control-limit, special-cause test and coefficient-table
helpers come from Timothy Fraser's SYSEN 5300 repository
(github.com/timothyfraser/sysen, MIT License), copied unchanged into
functions/ -- see functions/LICENSE_sysen.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from plotnine import (
    aes, coord_flip, element_text, facet_wrap, geom_errorbar, geom_hline,
    geom_line, geom_point, geom_ribbon, ggplot, labs, position_dodge,
    scale_color_manual, scale_shape_manual, theme, theme_classic,
)

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "functions"))
from functions_process_control import limits_mr, spc_tests_from  # noqa: E402
from functions_models import tidy  # noqa: E402


# =============================================================================
# Settings
# =============================================================================

TZ = "America/New_York"

PM_FILES = ["August_PM2.5.csv", "September_PM2.5.csv", "October_PM2.5.csv"]
WEATHER_FILE = "NYC_centralpark_weather_2026-08-01_to_2026-10-27.csv"
ER_FILES = {"Asthma": "Asthma_Data.csv", "Respiratory": "Respiratory.csv"}

# One roadside NYCCAS real-time monitor per borough
SITES = {
    "36061NY09929": ("Manhattan", "Midtown-DOT"),
    "36005NY12387": ("Bronx", "Cross Bronx Expy"),
    "36047NY07974": ("Brooklyn", "BQE"),
    "36081NY07615": ("Queens", "Van Wyck"),
    "36085NY03820": ("Staten Island", "SI Expwy"),
}
BOROUGHS = [b for b, _ in SITES.values()]

START, END = pd.Timestamp("2026-08-01"), pd.Timestamp("2026-10-27")
# Rush hours, as hour-of-day in ET: 6:00-9:59 AM and 4:00-7:59 PM
RUSH_HOURS = [6, 7, 8, 9, 16, 17, 18, 19]
MIN_RUSH_HOURS = 6              # a day needs at least 6 of the 8 rush hours
HOLIDAYS = pd.to_datetime(["2026-09-07", "2026-10-12"])   # Labor Day, Columbus Day
PRELIM_FROM = pd.Timestamp("2026-10-14")  # EpiQuery: last 2 weeks not final

AGE_GROUPS = ["Ages 0-4 years", "Ages 5-17 years",
              "Ages 18-64 years", "Ages 65+ years"]
AGE_LABELS = {"Ages 0-4 years": "0-4", "Ages 5-17 years": "5-17",
              "Ages 18-64 years": "18-64", "Ages 65+ years": "65+"}

EPA_24H, EPA_ANNUAL = 35.0, 9.0   # ug/m3 (U.S. EPA, 2024)
PM_STEP = 10                      # report effects per 10 ug/m3 PM2.5
SEED = 5300                       # limits_mr() simulates d2; fix it

OUT = ROOT / "outputs"
OUT_DATA, OUT_TABLES, OUT_CHARTS = OUT / "data", OUT / "tables", OUT / "charts"


# =============================================================================
# 1. Data prep: convert to ET and build the analysis dataset
# =============================================================================

def utc_to_et(series):
    """Parse naive UTC timestamps and convert them to US Eastern time."""
    return (pd.to_datetime(series, utc=True)
              .dt.tz_convert(TZ))


def load_pm_hourly():
    """All hourly NYCCAS PM2.5 readings (every site), with ET timestamps."""
    pm = pd.concat([pd.read_csv(ROOT / f) for f in PM_FILES], ignore_index=True)
    pm = pm.drop_duplicates(["SiteID", "ObservationTimeUTC"])
    pm["time_et"] = utc_to_et(pm["ObservationTimeUTC"])
    pm = pm.rename(columns={"Value": "pm25"})
    return pm[["SiteID", "ObservationTimeUTC", "time_et", "pm25"]]


def load_weather_hourly():
    """Central Park hourly weather, ET timestamps, routine :51 readings only.

    The ASOS file also holds special storm reports at other minutes; keeping
    only the routine hourly reading stops stormy hours counting twice.
    """
    wx = pd.read_csv(ROOT / WEATHER_FILE, na_values=["M", "T"])
    wx["time_et"] = utc_to_et(wx["valid"])
    wx["routine"] = pd.to_datetime(wx["valid"]).dt.minute == 51
    wx = wx.rename(columns={"valid": "time_utc", "tmpf": "temp_f", "relh": "rh"})
    return wx[["station", "time_utc", "time_et", "routine", "temp_f", "rh"]]


def load_er():
    """EpiQuery syndromic ER visit counts: tab-separated, UTF-16 text."""
    frames = []
    for outcome, f in ER_FILES.items():
        raw = pd.read_csv(ROOT / f, sep="\t", encoding="utf-16")
        raw.columns = [c.strip() for c in raw.columns]
        df = pd.DataFrame({
            "outcome": outcome,
            "geo_type": raw["Dim1Name"],
            "borough": raw["Dim1Value"],
            "age_group": raw["Dim2Value"],
            "date": pd.to_datetime(raw["Date"], format="%m/%d/%y"),
            "visits": pd.to_numeric(raw.iloc[:, -1], errors="coerce"),
        })
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def rush_hour_daily(hourly, value_cols, group=None):
    """Average hourly values over weekday rush hours, per ET calendar day."""
    h = hourly.copy()
    local = h["time_et"].dt.tz_localize(None)
    h["date"] = local.dt.normalize()
    h["hour"] = local.dt.hour
    h = h[h["hour"].isin(RUSH_HOURS) & (h["date"].dt.dayofweek < 5)]
    keys = ([group] if group else []) + ["date"]
    agg = h.groupby(keys)[value_cols].mean()
    agg["n_hours"] = h.groupby(keys).size()
    return agg.reset_index()


def build_analysis_data():
    """Run the ET conversion and return (analysis_data, data_log)."""
    pm = load_pm_hourly()
    wx = load_weather_hourly()
    er = load_er()

    # Save the converted hourly data, so every later step can be checked
    pm.to_csv(OUT_DATA / "pm25_hourly_et.csv", index=False)
    wx.to_csv(OUT_DATA / "weather_hourly_et.csv", index=False)
    er.to_csv(OUT_DATA / "er_daily.csv", index=False)

    # PM2.5: rush-hour mean per site per weekday, at the five chosen sites
    pm_sel = pm[pm["SiteID"].isin(SITES)]
    pm_day = rush_hour_daily(pm_sel, ["pm25"], group="SiteID")
    pm_day["borough"] = pm_day["SiteID"].map(lambda s: SITES[s][0])
    pm_day["site"] = pm_day["SiteID"].map(lambda s: SITES[s][1])
    pm_day = pm_day[pm_day["date"].between(START, END)]

    # Every weekday x borough, so we can log what is dropped and why
    grid = pd.MultiIndex.from_product(
        [BOROUGHS, pd.bdate_range(START, END)], names=["borough", "date"]
    ).to_frame(index=False)
    full = grid.merge(pm_day, on=["borough", "date"], how="left")
    full["n_hours"] = full["n_hours"].fillna(0).astype(int)
    full["holiday"] = full["date"].isin(HOLIDAYS)
    full["low_coverage"] = full["n_hours"] < MIN_RUSH_HOURS
    keep = full[~full["holiday"] & ~full["low_coverage"]].copy()

    data_log = (full.groupby("borough")
                    .agg(weekdays=("date", "size"),
                         holidays=("holiday", "sum"),
                         low_coverage=("low_coverage",
                                       lambda s: int((s & ~full.loc[s.index, "holiday"]).sum())))
                    .reindex(BOROUGHS))
    data_log["usable_days"] = keep.groupby("borough").size().reindex(BOROUGHS)
    data_log["site"] = [SITES[k][1] for k in SITES]
    data_log["rush_hours_present"] = (full.groupby("borough")["n_hours"].sum()
                                          .reindex(BOROUGHS))
    data_log["rush_hours_expected"] = data_log["weekdays"] * len(RUSH_HOURS)

    # Weather: rush-hour mean temperature and humidity per weekday
    wx_day = rush_hour_daily(wx[wx["routine"]], ["temp_f", "rh"])
    wx_day = wx_day.rename(columns={"n_hours": "wx_hours"})

    # ER: borough rows, four age groups, wide by outcome
    er_b = er[(er["geo_type"] == "Borough") & er["borough"].isin(BOROUGHS)
              & er["age_group"].isin(AGE_GROUPS)]

    data = (keep[["borough", "site", "SiteID", "date", "pm25", "n_hours"]]
            .merge(wx_day, on="date", how="left")
            .merge(er_b[["borough", "date", "age_group", "outcome", "visits"]],
                   on=["borough", "date"], how="inner"))
    data["dow"] = data["date"].dt.day_name()
    data["day"] = (data["date"] - START).dt.days      # time trend, days since Aug 1
    data["age"] = data["age_group"].map(AGE_LABELS)
    data["preliminary"] = data["date"] >= PRELIM_FROM

    missing_wx = data["temp_f"].isna().sum()
    if missing_wx:
        warnings.warn(f"{missing_wx} rows have no rush-hour weather match")

    data.to_csv(OUT_DATA / "analysis_data.csv", index=False)
    data_log.to_csv(OUT_TABLES / "data_coverage.csv")
    return data, data_log


# =============================================================================
# 2 & 3. Regression: bivariate (baseline) and multivariate (primary)
# =============================================================================

FORMULAS = {
    "Bivariate": "visits ~ pm25 + C(borough)",
    "Multivariate": "visits ~ pm25 + temp_f + rh + C(borough) + C(dow)",
    "Multivariate + trend": "visits ~ pm25 + temp_f + rh + C(borough) + C(dow) + day",
}


def fit_nb(formula, df):
    """Negative binomial count model (dispersion estimated).

    If the dispersion parameter heads to zero the NB fit can fail to converge;
    the data then show no overdispersion, so we fall back to the Poisson model
    (the NB model's limit as dispersion -> 0). Returns (fit, family).
    """
    model = smf.negativebinomial(formula, data=df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(disp=0, maxiter=500)
        if not fit.mle_retvals.get("converged", True):
            fit = model.fit(method="bfgs", disp=0, maxiter=2000)
        if not fit.mle_retvals.get("converged", True):
            fit = smf.poisson(formula, data=df).fit(disp=0, maxiter=500)
            return fit, "Poisson (no overdispersion)"
    return fit, "Negative binomial"


def pm_effect(fit, ci=0.95):
    """PM2.5 coefficient as % change in visits per 10 ug/m3, with 95% CI."""
    t = tidy(fit, ci=ci).set_index("term").loc["pm25"]
    pct = lambda b: (np.exp(PM_STEP * b) - 1) * 100
    return {
        "beta": t["estimate"], "se": t["se"], "z": t["statistic"],
        "p_value": t["p_value"], "pct_change": pct(t["estimate"]),
        "pct_lower": pct(t["lower"]), "pct_upper": pct(t["upper"]),
        "alpha": fit.params.get("alpha", 0.0),
        "converged": bool(fit.mle_retvals.get("converged", True)),
    }


def run_regressions(data, kind, sample="Main"):
    """Fit one model type for every outcome x age group.

    Returns (effects table, all coefficients table).
    """
    formula = FORMULAS[kind]
    effects, coefs = [], []
    for outcome in ER_FILES:
        for age_group in AGE_GROUPS:
            df = data[(data["outcome"] == outcome) & (data["age_group"] == age_group)]
            df = df.dropna(subset=["visits", "pm25", "temp_f", "rh"])
            fit, family = fit_nb(formula, df)
            row = {"model": kind, "family": family, "sample": sample, "outcome": outcome,
                   "age": AGE_LABELS[age_group], "n": int(fit.nobs),
                   "mean_visits": df["visits"].mean(),
                   "share_zero_days": (df["visits"] == 0).mean()}
            row.update(pm_effect(fit))
            effects.append(row)
            c = tidy(fit)
            c.insert(0, "age", AGE_LABELS[age_group])
            c.insert(0, "outcome", outcome)
            c.insert(0, "sample", sample)
            c.insert(0, "model", kind)
            coefs.append(c)
    return pd.DataFrame(effects), pd.concat(coefs, ignore_index=True)


def run_bivariate(data, sample="Main"):
    """Baseline: visits ~ PM2.5 + borough fixed effects (Silverman & Ito, 2010)."""
    return run_regressions(data, "Bivariate", sample)


def run_multivariate(data, sample="Main"):
    """Primary: adds temperature, humidity and day of week (Mireku et al., 2009)."""
    return run_regressions(data, "Multivariate", sample)


def run_trend_check(data, sample="Main"):
    """Robustness: the multivariate model plus a linear time trend (days)."""
    return run_regressions(data, "Multivariate + trend", sample)


def chart_effects(effects, path):
    """Bivariate vs multivariate % change per 10 ug/m3, by age and outcome."""
    d = effects.copy()
    d["age"] = pd.Categorical(d["age"], categories=list(AGE_LABELS.values())[::-1])
    d["Model"] = pd.Categorical(d["model"], categories=list(FORMULAS))
    dodge = position_dodge(width=0.6)
    gg = (ggplot(d, aes(x="age", y="pct_change", color="Model", shape="Model"))
          + geom_hline(yintercept=0, linetype="dashed", color="grey")
          + geom_errorbar(aes(ymin="pct_lower", ymax="pct_upper"),
                          width=0.25, position=dodge)
          + geom_point(size=3, position=dodge)
          + coord_flip()
          + facet_wrap("~outcome", scales="free_x")
          + scale_color_manual(values=["#d35400", "#1f4e79", "#7f8c8d"])
          + scale_shape_manual(values=["o", "s", "^"])
          + theme_classic(base_size=11)
          + theme(legend_position="bottom",
                  plot_title=element_text(weight="bold"))
          + labs(y=f"% change in daily ER visits per {PM_STEP} µg/m³ rush-hour PM2.5 (95% CI)",
                 x="Age group",
                 title="Rush-hour PM2.5 and ER visits, by age group",
                 subtitle="Negative binomial models, all with borough fixed effects.\n"
                          "Multivariate adds temperature, humidity and day of week; "
                          "+ trend also adds a linear time trend."))
    gg.save(path, width=10, height=5.5, dpi=200, verbose=False)


# =============================================================================
# 4. Statistical process control: I-MR charts
# =============================================================================

def longest_run(flags):
    """Length of the longest run of consecutive True values."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def imr_limits(dates, values):
    """I-MR limits using the course's limits_mr() (sigma from average MR / d2)."""
    mr = limits_mr(x=dates, y=values)          # moving range + course constants
    sigma = mr["sigma_s"].iloc[0]
    center = float(np.mean(values))
    i_chart = pd.DataFrame({
        "date": dates, "pm25": values, "center": center,
        "upper": center + 3 * sigma, "lower": max(center - 3 * sigma, 0),
    })
    mr_chart = mr.rename(columns={"x": "date"})
    return i_chart, mr_chart, sigma


def run_spc(data):
    """I-MR control charts of daily rush-hour PM2.5 for each borough's monitor."""
    np.random.seed(SEED)
    series = (data[["borough", "site", "date", "pm25"]].drop_duplicates()
                  .sort_values(["borough", "date"]))
    i_frames, mr_frames, summary, tests = [], [], [], []
    for borough in BOROUGHS:
        s = series[series["borough"] == borough]
        dates, values = s["date"].reset_index(drop=True), s["pm25"].to_numpy()
        i_chart, mr_chart, sigma = imr_limits(dates, values)
        i_chart["borough"] = mr_chart["borough"] = borough

        # The course's 8 tests for special causes, on both charts
        t_i = spc_tests_from(x=dates.dt.date, stat=values, center=i_chart["center"].iloc[0],
                             lower=i_chart["lower"].iloc[0], upper=i_chart["upper"].iloc[0])
        t_mr = spc_tests_from(x=mr_chart["date"].dt.date, stat=mr_chart["mr"],
                              center=mr_chart["mrbar"].iloc[0],
                              lower=mr_chart["lower"].iloc[0], upper=mr_chart["upper"].iloc[0])
        for chart, t in (("Individuals", t_i), ("Moving range", t_mr)):
            t = t.copy()
            t.insert(0, "chart", chart)
            t.insert(0, "borough", borough)
            tests.append(t)

        above = i_chart.loc[i_chart["pm25"] > i_chart["upper"], "date"]
        summary.append({
            "borough": borough, "site": s["site"].iloc[0], "days": len(values),
            "mean": values.mean(), "sd": values.std(ddof=1), "min": values.min(),
            "max": values.max(), "sigma_s": sigma,
            "lcl": i_chart["lower"].iloc[0], "ucl": i_chart["upper"].iloc[0],
            "mr_bar": mr_chart["mrbar"].iloc[0], "mr_ucl": mr_chart["upper"].iloc[0],
            "days_above_ucl": len(above),
            "dates_above_ucl": ", ".join(d.strftime("%b %d") for d in above),
            "longest_run_above_center": longest_run(values > i_chart["center"].iloc[0]),
            "days_above_epa_24h": int((values >= EPA_24H).sum()),
            "days_above_epa_annual": int((values > EPA_ANNUAL).sum()),
            "tests_failed_i": ", ".join(str(x) for x in t_i.loc[~t_i["passed"], "test_id"]),
        })
        i_frames.append(i_chart)
        mr_frames.append(mr_chart)

    i_all, mr_all = pd.concat(i_frames), pd.concat(mr_frames)
    spc_summary = pd.DataFrame(summary)
    spc_tests = pd.concat(tests, ignore_index=True)

    chart_individuals(i_all, OUT_CHARTS / "spc_individuals_chart.png")
    chart_moving_range(mr_all, OUT_CHARTS / "spc_moving_range_chart.png")
    return spc_summary, spc_tests


def _facet_order(d):
    d = d.copy()
    d["borough"] = pd.Categorical(d["borough"], categories=BOROUGHS)
    return d


def chart_individuals(i_all, path):
    """Individuals chart per borough, styled after the course's control charts."""
    d = _facet_order(i_all)
    d["signal"] = np.where(d["pm25"] > d["upper"], "Above UCL", "In control")
    refs = pd.DataFrame({"y": [EPA_24H, EPA_ANNUAL],
                         "ref": ["EPA 24-h standard (35)", "EPA annual standard (9)"]})
    gg = (ggplot(d, aes(x="date"))
          + geom_ribbon(aes(ymin="lower", ymax="upper"), fill="steelblue", alpha=0.2)
          + geom_hline(aes(yintercept="center"), color="grey", size=0.8)
          + geom_hline(data=refs, mapping=aes(yintercept="y", linetype="ref"),
                       color="#c0392b")
          + geom_line(aes(y="pm25"), size=0.5)
          + geom_point(aes(y="pm25", color="signal"), size=1.6)
          + facet_wrap("~borough", ncol=1)
          + scale_color_manual(values={"In control": "black", "Above UCL": "#c0392b"})
          + theme_classic(base_size=10)
          + theme(legend_position="bottom", legend_title=element_text(size=0),
                  plot_title=element_text(weight="bold"))
          + labs(x="Weekday (ET)", y="Rush-hour PM2.5 (µg/m³)", color="", linetype="",
                 title="Individuals chart: daily weekday rush-hour PM2.5 by borough monitor",
                 subtitle="Grey line = center (mean); blue band = ±3σ control limits "
                          "(σ = average moving range / d2); Aug 1 – Oct 27, 2026"))
    gg.save(path, width=9, height=12, dpi=200, verbose=False)


def chart_moving_range(mr_all, path):
    """Moving range chart per borough (course limits_mr())."""
    d = _facet_order(mr_all)
    d["signal"] = np.where(d["mr"] > d["upper"], "Above UCL", "In control")
    gg = (ggplot(d, aes(x="date"))
          + geom_ribbon(aes(ymin="lower", ymax="upper"), fill="steelblue", alpha=0.2)
          + geom_hline(aes(yintercept="mrbar"), color="grey", size=0.8)
          + geom_line(aes(y="mr"), size=0.5)
          + geom_point(aes(y="mr", color="signal"), size=1.4)
          + facet_wrap("~borough", ncol=1)
          + scale_color_manual(values={"In control": "black", "Above UCL": "#c0392b"})
          + theme_classic(base_size=10)
          + theme(legend_position="bottom", plot_title=element_text(weight="bold"))
          + labs(x="Weekday (ET)", y="Moving range (µg/m³)", color="",
                 title="Moving range chart: day-to-day change in rush-hour PM2.5",
                 subtitle="Grey line = average moving range; blue band = control limits "
                          "from the course's limits_mr()"))
    gg.save(path, width=9, height=12, dpi=200, verbose=False)


# =============================================================================
# 5. Write-up: results.md
# =============================================================================

def fmt_pct(r):
    return (f"{r['pct_change']:+.1f}% (95% CI {r['pct_lower']:+.1f}% to "
            f"{r['pct_upper']:+.1f}%)")


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def effects_table_md(effects):
    """Bivariate and multivariate side by side, one row per outcome x age."""
    lines = ["| Outcome | Age | n | Mean visits/day | Bivariate % change (95% CI) | p | "
             "Multivariate % change (95% CI) | p |",
             "|---|---|---|---|---|---|---|---|"]
    for (outcome, age), g in effects.groupby(["outcome", "age"], sort=False):
        b = g[g["model"] == "Bivariate"].iloc[0]
        m = g[g["model"] == "Multivariate"].iloc[0]
        lines.append(f"| {outcome} | {age} | {m['n']} | {m['mean_visits']:.1f} | {fmt_pct(b)} | "
                     f"{fmt_p(b['p_value'])} | {fmt_pct(m)} | {fmt_p(m['p_value'])} |")
    return "\n".join(lines)


def write_results(data, data_log, effects, sens, spc_summary, path):
    one = data.drop_duplicates(["borough", "date"])
    main_m = effects[effects["model"] == "Multivariate"]
    sig = main_m[main_m["p_value"] < 0.05]
    corr = one.pivot(index="date", columns="borough", values="pm25").corr()
    off = corr.where(~np.eye(len(corr), dtype=bool)).stack()

    md = [
        "# AirX preliminary results (generated by `airx_analysis.py`)",
        "",
        f"Study period: {START:%b %d} – {END:%b %d, %Y} (weekdays). "
        f"Usable borough-days: **{one.shape[0]}** "
        f"({', '.join(f'{b} {int(n)}' for b, n in data_log['usable_days'].items())}). "
        "Excluded: Labor Day, Columbus Day, and days with fewer than "
        f"{MIN_RUSH_HOURS} of {len(RUSH_HOURS)} rush-hour PM2.5 readings.",
        "",
        "## Data",
        "",
        f"- Rush-hour PM2.5 averaged {one.pm25.mean():.1f} µg/m³ "
        f"(SD {one.pm25.std():.1f}, range {one.pm25.min():.1f}–{one.pm25.max():.1f}).",
        f"- Daily rush-hour PM2.5 is highly correlated across the five monitors "
        f"(r = {off.min():.2f}–{off.max():.2f}).",
        f"- Rush-hour temperature averaged {one.temp_f.mean():.1f} °F and humidity "
        f"{one.rh.mean():.1f}%. PM2.5 correlates with temperature (r = "
        f"{one.pm25.corr(one.temp_f):.2f}) and humidity (r = {one.pm25.corr(one.rh):.2f}).",
        "",
        "Monitor coverage (weekday rush hours):",
        "",
        "| Borough | Site | Rush hours present | Usable days |",
        "|---|---|---|---|",
    ]
    for b, r in data_log.iterrows():
        md.append(f"| {b} | {r.site} | {int(r.rush_hours_present)} / "
                  f"{int(r.rush_hours_expected)} | {int(r.usable_days)} |")

    md += [
        "",
        f"## Regression results: % change in daily ER visits per {PM_STEP} µg/m³ "
        "rush-hour PM2.5",
        "",
        "Negative binomial models. Bivariate = PM2.5 + borough fixed effects. "
        "Multivariate = adds temperature, humidity and day of week. A model is fit as "
        "Poisson only when the data show no overdispersion (noted in `pm25_effects.csv`).",
        "",
        effects_table_md(effects),
        "",
        f"Multivariate estimates significant at p < 0.05: **{len(sig)} of {len(main_m)}**"
        + (": " + "; ".join(f"{r['outcome']} {r['age']} {fmt_pct(r)}" for _, r in sig.iterrows())
           if len(sig) else "."),
        "",
        "How much the weather controls change the PM2.5 estimate "
        "(multivariate minus bivariate, percentage points):",
        "",
    ]
    wide = effects.pivot_table(index=["outcome", "age"], columns="model",
                               values="pct_change", sort=False)
    for (outcome, age), r in wide.iterrows():
        md.append(f"- {outcome}, {age}: {r['Bivariate']:+.1f}% → {r['Multivariate']:+.1f}% "
                  f"({r['Multivariate'] - r['Bivariate']:+.1f} pts)")

    trend = effects[effects["model"] == "Multivariate + trend"].set_index(["outcome", "age"])
    multi = main_m.set_index(["outcome", "age"])
    md += [
        "",
        "## Robustness check: multivariate model plus a time trend",
        "",
        "Visits rise sharply from August to October (e.g. respiratory ages 0-4: "
        + ", ".join(f"{m} {v:.0f}/day" for m, v in
                    data[(data.outcome == "Respiratory") & (data.age == "0-4")]
                    .groupby(data.date.dt.strftime("%b")).visits.mean()
                    .reindex(["Aug", "Sep", "Oct"]).items())
        + f") while temperature falls (r = {one.temp_f.corr(one.day):.2f} with date). "
        "Temperature can therefore stand in for season. Adding a linear time trend "
        "separates the two:",
        "",
        "| Outcome | Age | Multivariate % change (95% CI) | p | + time trend % change (95% CI) | p |",
        "|---|---|---|---|---|---|",
    ]
    for key, r in trend.iterrows():
        m = multi.loc[key]
        md.append(f"| {key[0]} | {key[1]} | {fmt_pct(m)} | {fmt_p(m['p_value'])} | "
                  f"{fmt_pct(r)} | {fmt_p(r['p_value'])} |")
    tsig = trend[trend["p_value"] < 0.05]
    md += [
        "",
        f"Significant at p < 0.05 with the trend: **{len(tsig)} of {len(trend)}**"
        + (": " + "; ".join(f"{k[0]} {k[1]}" for k in tsig.index) if len(tsig) else "."),
        "",
        f"## Sensitivity check: without {PRELIM_FROM:%b %d}–{END:%b %d} "
        "(preliminary EpiQuery data)",
        "",
        effects_table_md(sens),
        "",
        "## Statistical process control (I-MR charts)",
        "",
        "| Borough | Site | Days | Mean | Center ± 3σ (LCL–UCL) | Days above UCL | "
        "Longest run above center (days) | Days ≥ 35 | Days > 9 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in spc_summary.itertuples():
        md.append(f"| {r.borough} | {r.site} | {r.days} | {r.mean:.1f} | "
                  f"{r.lcl:.1f}–{r.ucl:.1f} | {r.days_above_ucl}"
                  f"{' (' + r.dates_above_ucl + ')' if r.days_above_ucl else ''} | "
                  f"{r.longest_run_above_center}{' (8+ signal)' if r.longest_run_above_center >= 8 else ''} | "
                  f"{r.days_above_epa_24h} | "
                  f"{r.days_above_epa_annual} |")
    md += [
        "",
        "Charts: `outputs/charts/regression_effects.png`, "
        "`outputs/charts/spc_individuals_chart.png`, `outputs/charts/spc_moving_range_chart.png`.",
        "Full tables: `outputs/tables/`. Converted data: `outputs/data/`.",
        "",
        "Notes: results are associations from observational data, not causal effects. "
        "Moving ranges are taken between consecutive usable days, so a few span "
        "monitor outages or holidays.",
    ]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


# =============================================================================
# Run everything
# =============================================================================

def main():
    for d in (OUT_DATA, OUT_TABLES, OUT_CHARTS):
        d.mkdir(parents=True, exist_ok=True)

    print("1/4  Converting to ET and building the analysis dataset ...")
    data, data_log = build_analysis_data()
    n_days = data.drop_duplicates(["borough", "date"]).shape[0]
    print(f"     {n_days} usable borough-days, {len(data)} model rows")

    print("2/4  Bivariate regressions ...")
    biv, biv_coefs = run_bivariate(data)
    print("3/4  Multivariate regressions ...")
    mult, mult_coefs = run_multivariate(data)
    print("     Robustness check with a time trend ...")
    trd, trd_coefs = run_trend_check(data)

    print("     Sensitivity check without the last two weeks ...")
    trimmed = data[~data["preliminary"]]
    biv_s, biv_s_coefs = run_bivariate(trimmed, sample="Without last 2 weeks")
    mult_s, mult_s_coefs = run_multivariate(trimmed, sample="Without last 2 weeks")

    effects = pd.concat([biv, mult, trd], ignore_index=True)
    sens = pd.concat([biv_s, mult_s], ignore_index=True)
    pd.concat([effects, sens]).to_csv(OUT_TABLES / "pm25_effects.csv", index=False)
    pd.concat([biv_coefs, mult_coefs, trd_coefs, biv_s_coefs, mult_s_coefs]).to_csv(
        OUT_TABLES / "regression_coefficients.csv", index=False)
    chart_effects(effects, OUT_CHARTS / "regression_effects.png")

    print("4/4  Statistical process control (I-MR) ...")
    spc_summary, spc_tests = run_spc(data)
    spc_summary.to_csv(OUT_TABLES / "spc_summary.csv", index=False)
    spc_tests.to_csv(OUT_TABLES / "spc_special_cause_tests.csv", index=False)

    write_results(data, data_log, effects, sens, spc_summary, OUT / "results.md")

    allfx = pd.concat([effects, sens])
    not_conv = allfx.query("~converged")
    if len(not_conv):
        print(f"     WARNING: {len(not_conv)} models did not converge -- see pm25_effects.csv")
    n_pois = (allfx["family"] != "Negative binomial").sum()
    if n_pois:
        print(f"     Note: {n_pois} model(s) showed no overdispersion and were fit as Poisson")
    print(f"Done. Summary: {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
