# AirX: Rush-Hour PM2.5 and NYC Respiratory ER Visits

Six Sigma Black Belt project for SYSEN 5300 (Cornell, Fall 2026), team AirX:
Nkenna Opara, Jake Janish, Owyn Adams, Carter Perun, Roman Nagirniak.

## Question

Is higher weekday rush-hour PM2.5 linked to more same-day asthma and respiratory ER visits in NYC, and does the
link differ by age (0–4, 5–17, 18–64, 65+)?

## Results

- **+11.6 respiratory ER visits** per borough on a high-PM day (95% CI 2.2–20.8; p = 0.015), +5.3% vs a normal day
- **Ages 0–4: +5.0 visits (+15%)**, 95% CI 2.0–7.9; p = 0.001. No other age group was significant.
- Asthma visits: +1.1 (95% CI −1.3 to 3.5; p = 0.36), not significant
- **Midtown: 11.8 µg/m³** (95% CI 10.65–13.05), above 9 on 68% of days; 4.2–5.0 µg/m³ higher than every other
  monitor (p < 0.001)
- SPC: 11 points above the upper control limit fell on just 4 dates, pointing to citywide pollution events, not
  single-site faults
- **Cost:** 91 high days ≈ $1.13M in excess respiratory ER visits in 60 weekdays (95% CI $222K–$2.19M)
- **Fix:** cut Midtown PM2.5 15% → save $125K (95% CI $23K–$278K); ≈ $519K/yr
- Limits: association, not cause; needs weather controls; monitor outages

| PM2.5 by monitor (Fig 1) | ER visits by age group (Fig 2) |
|---|---|
| ![Fig 1](output/final/fig_poster_pm_by_monitor.png) | ![Fig 2](output/final/fig_poster_er_forest.png) |

## Data (`data/`)

| File | Source |
|---|---|
| `August_PM2.5.csv`, `September_PM2.5.csv`, `October_PM2.5.csv` | Hourly PM2.5 from NYCCAS roadside monitors, 1 per borough (5 monitors) |
| `Asthma_Data.csv`, `Respiratory.csv` | Daily asthma & respiratory ER visits by borough and age (NYC EpiQuery) |
| `NYC_centralpark_weather_2026-08-01_to_2026-10-27.csv` | Central Park temp & humidity (Iowa Environmental Mesonet) |

Window: 60 weekdays, Aug 3–Oct 27, 2026.

## Methods

- SPC: I-MR charts on daily PM2.5 rush-hour means, with rush hour defined as 6–10 AM and 4–8 PM
- High-PM2.5 day: daily PM2.5 mean above 9 µg/m³ (EPA standard): 91 high vs 186 normal
- Regression by age: visits ~ high day + borough + temp + humidity
- 95% CIs: 1,000 bootstrap resamples within borough (`set.seed(5300)`)
- Financial impact: high days × excess ER visits per high day × cost per ER visit ($1,079), Scenario A vs B

## Run it

Needs R 4.x with `dplyr`, `readr`, `ggplot2` and `scales`:

```r
install.packages(c("dplyr", "readr", "ggplot2", "scales"))
```

From the repo root:

```bash
Rscript final_analysis.R
Rscript model_comparison.R
```

Each script runs `prelim_analysis.R` first, so these two commands rebuild everything.

## Files

| Path | What |
|---|---|
| `prelim_analysis.R` | Preliminary results: rush-hour PM2.5 per monitor with bootstrap CIs, Midtown vs other monitors, ER visits on high vs normal days, first financial scenarios. Writes `output/`. |
| `final_analysis.R` | Final report and poster numbers: every ER effect with its CI, the respiratory cost model, and the poster figures. Writes `output/final/`. |
| `model_comparison.R` | Six regression models compared (M1–M6), fit checks for the selected model (M3), and every outcome and age group with a time trend (M5). Writes `output/final/`. |
| `output/` | Preliminary tables and figures. `table1_with_ci.csv` is a hand-formatted copy of `table_pm_ci.csv`. |
| `output/final/` | Final tables (`table_effects_ci.csv`, `table_financial_respiratory.csv`, `table_model_comparison.csv`, `table_m3_fit_checks.csv`, `table_time_trend.csv`), `poster_metrics.csv` (every poster number with its 95% CI), poster figures, `run_log.txt`. |
| `docs/Preliminary Results.docx` | The preliminary results report (Nov 2026). |

## Branches

- `main`: the final analysis (this page).
- `final_poster_analysis`: the snapshot linked from the poster's QR code; same analysis, with the data files at the
  top level.
- `Analysis`, `owyn_first_pass_spc`, `carter_prelim_analysis`, `merged_analysis`: earlier work (first-pass SPC,
  Python analysis, preliminary results) kept for reference.

## AI use

The analysis code and the layout of this README were written with help from Claude (Anthropic), which the course
allows for project code; those commits carry a `Co-Authored-By: Claude` line. The question, results and methods text
above is copied from the team's poster, and the report and poster writing is the team's own.
