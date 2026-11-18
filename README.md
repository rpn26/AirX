# AirX
Jawn

AirX: weekday rush-hour PM2.5 and asthma / respiratory ER visits in NYC (Aug 1 – Oct 27, 2026).

## Run the analysis

```
pip install -r requirements.txt
python airx_analysis.py
```

`airx_analysis.py` runs every step with that one command:

1. **Data prep:** converts PM2.5 and weather timestamps from UTC to Eastern time, averages weekday rush hours (6–10 AM, 4–8 PM ET) at one monitor per borough, and joins the EpiQuery ER counts.
2. **Bivariate regression:** ER visits ~ PM2.5 + borough fixed effects.
3. **Multivariate regression:** adds temperature, humidity and day of week, plus a time-trend robustness check. Both regressions are negative binomial models for each age group and outcome, and both are re-run without the last two weeks (preliminary data).
4. **Statistical process control:** I-MR charts of rush-hour PM2.5 for each borough's monitor.

Results go to `outputs/`. Start with `outputs/results.md`, then see the charts in `outputs/charts/`, the tables in `outputs/tables/` and the ET-converted data in `outputs/data/`.

The control-chart, special-cause test and coefficient-table helpers in `functions/` are copied unchanged from Timothy Fraser's SYSEN 5300 repository ([timothyfraser/sysen](https://github.com/timothyfraser/sysen), MIT License; see `functions/LICENSE_sysen`).
