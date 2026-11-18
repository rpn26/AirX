# prelim_analysis.R
# AirX (SYSEN 5300): Preliminary Results & Financial Impacts
#
# What this script does:
#   1. Builds weekday rush-hour PM2.5 per monitor (reproduces Table 1 exactly)
#   2. Bootstraps 95% CIs for each monitor's mean rush-hour PM2.5
#   3. Compares asthma / respiratory ER visits on high-PM2.5 vs normal days
#      (difference in means within borough, with bootstrap CI and t-tests)
#   4. Financial impact: (failure days) x (excess ER visits per failure day)
#      x (cost per ER visit), Scenario A vs Scenario B, bootstrapped 1,000x
#
# Run from the AirX-main folder:  Rscript prelim_analysis.R
# Outputs go to output/

library(dplyr)
library(readr)
library(ggplot2)

set.seed(5300)
dir.create("output", showWarnings = FALSE)

# ---- Settings (change these to test other choices) ---------------------------

# Failure threshold: a borough-day with rush-hour PM2.5 above this (ug/m3).
# 9 = EPA 2024 annual PM2.5 standard (used here as a daily reference line).
threshold = 9

# Scenario B: Midtown (Manhattan) rush-hour PM2.5 cut by this fraction,
# e.g. from traffic reduction in the congestion zone. Other boroughs unchanged.
midtown_cut = 0.15

# Cost per asthma ER visit (USD). Casey et al. (2022), Am J Emerg Med 61:179-183:
# median estimated cost $597 (IQR $371-$980), adult asthma ED visits,
# HCUP Florida SEDD 2014, facility costs only.
cost_base = 597
cost_low  = 371
cost_high = 980

# Cost adjustment: 2014 Florida dollars -> 2026 New York City dollars.
# The Preliminary Results report said the $597 would be adjusted for inflation,
# rising healthcare costs and location. Each factor below is one of those three.
# Sources (retrieved 2026-11-17):
#   BLS CPI-U, U.S. city average, not seasonally adjusted (api.bls.gov):
#     all items                     CUUR0000SA0 : 2014 annual avg 236.736; Aug/Sep/Oct 2026 = 334.980, 336.940, 337.511
#     hospital and related services CUUR0000SEMD: 2014 annual avg  66.707; Aug/Sep/Oct 2026 = 110.022, 110.720, 111.493
#     medical care (sensitivity)    CUUR0000SAM : 2014 annual avg 435.292; Aug/Sep/Oct 2026 = 593.003, 593.651, 595.467
#   BEA regional price parities, all items, 2024 (latest year; fred.stlouisfed.org):
#     New York-Newark-Jersey City MSA (RPPALL35620) 112.563; Florida (FLRPPALL) 103.414
cpi_all_2014  = 236.736; cpi_all_2026  = mean(c(334.980, 336.940, 337.511))
cpi_hosp_2014 =  66.707; cpi_hosp_2026 = mean(c(110.022, 110.720, 111.493))
cpi_med_2014  = 435.292; cpi_med_2026  = mean(c(593.003, 593.651, 595.467))
rpp_nyc = 112.563; rpp_florida = 103.414

adj_inflation  = cpi_all_2026 / cpi_all_2014                       # general inflation, 2014 -> study window
adj_healthcare = (cpi_hosp_2026 / cpi_hosp_2014) / adj_inflation   # hospital prices rising faster than inflation
adj_location   = rpp_nyc / rpp_florida                             # New York City area vs Florida price level
adj_total      = adj_inflation * adj_healthcare * adj_location
cost_adj       = cost_base * adj_total                             # 2026 NYC dollars per asthma ER visit

n_boot = 1000

# Weekdays in a year (approx.), used only for the annualized line
weekdays_per_year = 250

# ---- 1. PM2.5: weekday rush-hour averages ------------------------------------

sites = tibble(
  SiteID  = c("36061NY09929", "36005NY12387", "36047NY07974", "36081NY07615", "36085NY03820"),
  monitor = c("Midtown-DOT", "Cross Bronx Expy", "BQE", "Van Wyck", "SI Expwy"),
  borough = c("Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island")
)

# Federal holidays in the window (excluded, matching the team's Table 1)
holidays = as.Date(c("2026-09-07", "2026-10-12"))  # Labor Day, Columbus Day

pm_hourly = bind_rows(
  read_csv("August_PM2.5.csv",    col_types = "dccd"),
  read_csv("September_PM2.5.csv", col_types = "dccd"),
  read_csv("October_PM2.5.csv",   col_types = "dccd")
) %>%
  inner_join(sites, by = "SiteID") %>%
  mutate(
    utc = as.POSIXct(ObservationTimeUTC, tz = "UTC", format = "%Y-%m-%d %H:%M:%OS"),
    # Convert UTC to New York local time before picking rush hours
    local = as.POSIXct(format(utc, tz = "America/New_York"), tz = "America/New_York"),
    date = as.Date(format(local, "%Y-%m-%d")),
    hour = as.integer(format(local, "%H")),
    weekday = as.integer(format(local, "%u"))  # 1 = Mon ... 7 = Sun
  )

pm_daily = pm_hourly %>%
  filter(
    weekday <= 5,
    hour %in% c(6:9, 16:19),             # 6-10 AM and 4-8 PM
    !is.na(Value),
    date >= as.Date("2026-08-01"), date <= as.Date("2026-10-27"),
    !date %in% holidays
  ) %>%
  group_by(monitor, borough, date) %>%
  summarize(n_hours = n(), pm = mean(Value), .groups = "drop") %>%
  filter(n_hours >= 6)                   # at least 6 of 8 rush-hour readings

# ---- 2. Control-chart table (check against Table 1) + bootstrap CI on mean ---

d2 = 1.128  # I-MR constant for moving ranges of 2

boot_mean_ci = function(x, reps = n_boot) {
  means = replicate(reps, mean(sample(x, size = length(x), replace = TRUE)))
  c(lower = unname(quantile(means, 0.025)), upper = unname(quantile(means, 0.975)),
    se = sd(means))
}

table_pm = pm_daily %>%
  arrange(monitor, date) %>%
  group_by(borough, monitor) %>%
  mutate(mr = abs(pm - lag(pm))) %>%
  summarize(
    days         = n(),
    mean_pm      = mean(pm),
    mrbar       = mean(mr, na.rm = TRUE),
    sigma        = mrbar / d2,
    lcl          = max(0, mean_pm - 3 * sigma),   # PM2.5 can't be negative
    ucl          = mean_pm + 3 * sigma,
    max_pm       = max(pm),
    days_gt_ucl  = sum(pm > ucl),
    days_gt_thr  = sum(pm > threshold),
    pct_gt_thr   = 100 * mean(pm > threshold),
    .groups = "drop"
  ) %>%
  arrange(desc(mean_pm))

# 95% bootstrap CI on each monitor's mean (resample its days 1,000 times)
ci_pm = pm_daily %>%
  group_by(monitor) %>%
  summarize(ci = list(boot_mean_ci(pm)), .groups = "drop") %>%
  mutate(ci_lower = sapply(ci, `[`, "lower"),
         ci_upper = sapply(ci, `[`, "upper"),
         boot_se  = sapply(ci, `[`, "se")) %>%
  select(-ci)

table_pm = table_pm %>% left_join(ci_pm, by = "monitor")

# Is Midtown's mean higher than every other monitor's? (Welch t-tests)
midtown = pm_daily$pm[pm_daily$monitor == "Midtown-DOT"]
tests_midtown = pm_daily %>%
  filter(monitor != "Midtown-DOT") %>%
  group_by(monitor) %>%
  summarize(
    diff = mean(midtown) - mean(pm),
    t    = t.test(midtown, pm)$statistic,
    p    = t.test(midtown, pm)$p.value,
    diff_lower = t.test(midtown, pm)$conf.int[1],
    diff_upper = t.test(midtown, pm)$conf.int[2],
    .groups = "drop"
  )

# ---- 3. ER visits: high-PM days vs normal days -------------------------------

read_er = function(file) {
  # EpiQuery exports are UTF-16 and the count column has no name
  raw = read.delim(file, fileEncoding = "UTF-16", check.names = FALSE,
                   stringsAsFactors = FALSE)
  names(raw)[9] = "visits"
  raw %>%
    as_tibble() %>%
    select(syndrome = Ind1Name, borough = Dim1Value, age = Dim2Value,
           date = Date, visits) %>%
    mutate(date = as.Date(date, format = "%m/%d/%y"),
           visits = as.numeric(gsub(",", "", visits)))  # e.g. "1,016"
}

er = bind_rows(read_er("Asthma_Data.csv"), read_er("Respiratory.csv")) %>%
  filter(borough != "Citywide")

# Daily Central Park temperature (F) and relative humidity (%)
weather = read_csv("NYC_centralpark_weather_2026-08-01_to_2026-10-27.csv",
                   col_types = "cccc") %>%
  mutate(date = as.Date(substr(valid, 1, 10)),
         tmpf = suppressWarnings(as.numeric(tmpf)),   # "M" = missing
         relh = suppressWarnings(as.numeric(relh))) %>%
  group_by(date) %>%
  summarize(tmpf = mean(tmpf, na.rm = TRUE), relh = mean(relh, na.rm = TRUE))

# One row per borough-day: PM2.5, weather and ER visits
merged = pm_daily %>%
  inner_join(er, by = c("borough", "date"), relationship = "many-to-many") %>%
  left_join(weather, by = "date") %>%
  mutate(high = pm > threshold)

asthma_all = merged %>% filter(syndrome == "Asthma", age == "All age groups")

# Excess visits per high-PM borough-day: the coefficient on `high` in
#   visits ~ high + borough + temperature + humidity
# Why weather: August had the most high-PM days but the fewest asthma visits,
# and visits climbed into Sept/Oct (school year). Without weather (season)
# controls, high-PM days look "protective", which is confounding, not a real effect.
# Set adjust_weather = FALSE to see the unadjusted comparison.
adjust_weather = TRUE

excess_fn = function(d, adjust = adjust_weather) {
  f = if (adjust) visits ~ high + borough + tmpf + relh else visits ~ high + borough
  coef(lm(f, data = d))[["highTRUE"]]
}

# Bootstrap: resample borough-days within each borough
boot_within = function(d) {
  d %>% group_by(borough) %>% slice_sample(prop = 1, replace = TRUE) %>% ungroup()
}

er_effect = function(d, adjust) {
  f = if (adjust) visits ~ high + borough + tmpf + relh else visits ~ high + borough
  s = summary(lm(f, data = d))$coefficients["highTRUE", ]
  boots = replicate(n_boot, excess_fn(boot_within(d), adjust = adjust))
  tibble(
    model = if (adjust) "adjusted (borough + temp + humidity)" else "unadjusted (borough only)",
    excess_per_day = s[["Estimate"]],
    se = s[["Std. Error"]],
    p  = s[["Pr(>|t|)"]],
    boot_lower = unname(quantile(boots, 0.025)),
    boot_upper = unname(quantile(boots, 0.975)),
    mean_visits_normal = mean(d$visits[!d$high]),
    n_high = sum(d$high),
    n_normal = sum(!d$high)
  )
}

table_er = merged %>%
  group_by(syndrome, age) %>%
  group_modify(~ bind_rows(er_effect(.x, adjust = TRUE), er_effect(.x, adjust = FALSE))) %>%
  ungroup() %>%
  mutate(pct_change = 100 * excess_per_day / mean_visits_normal)

# Per-borough t-tests (asthma, all ages): high vs normal days.
# Unadjusted (no weather control), so read alongside the adjusted model above.
tests_borough = asthma_all %>%
  group_by(borough) %>%
  summarize(
    n_high = sum(high), n_normal = sum(!high),
    mean_high = mean(visits[high]), mean_normal = mean(visits[!high]),
    diff = mean_high - mean_normal,
    p = if (n_high >= 2 && n_normal >= 2) t.test(visits[high], visits[!high])$p.value else NA_real_,
    .groups = "drop"
  )

# ---- 4. Financial impact -----------------------------------------------------

# Scenario A: observed. Scenario B: Midtown rush-hour PM2.5 cut by midtown_cut.
scenario_b = function(d) {
  d %>% mutate(pm = if_else(borough == "Manhattan", pm * (1 - midtown_cut), pm))
}

# One run: count failure days per scenario, estimate excess visits per
# failure day from the observed data, convert to dollars.
financial_once = function(d, cost) {
  excess = excess_fn(d %>% mutate(high = pm > threshold))
  fail_a = sum(d$pm > threshold)
  fail_b = sum(scenario_b(d)$pm > threshold)
  tibble(
    fail_a = fail_a,
    fail_b = fail_b,
    excess = excess,
    cost_a = fail_a * excess * cost,
    cost_b = fail_b * excess * cost,
    savings = (fail_a - fail_b) * excess * cost
  )
}

summarize_boot = function(b, label) {
  bind_rows(lapply(c("fail_a", "fail_b", "excess", "cost_a", "cost_b", "savings"), function(v) {
    tibble(cost_case = label, quantity = v,
           estimate = median(b[[v]]),
           lower = unname(quantile(b[[v]], 0.025)),
           upper = unname(quantile(b[[v]], 0.975)),
           se = sd(b[[v]]))
  }))
}

asthma_days = asthma_all %>% select(borough, date, pm, visits, tmpf, relh)

boot_fin = bind_rows(lapply(1:n_boot, function(i) {
  financial_once(boot_within(asthma_days), cost = 1)  # per $1, scaled below
}))

point_fin = financial_once(asthma_days, cost = 1)

# Scale the per-$1 results to each cost case
scale_cost = function(b, cost) {
  b %>% mutate(cost_a = cost_a * cost, cost_b = cost_b * cost, savings = savings * cost)
}

table_fin = bind_rows(
  summarize_boot(scale_cost(boot_fin, cost_low),  "low ($371)"),
  summarize_boot(scale_cost(boot_fin, cost_base), "base ($597)"),
  summarize_boot(scale_cost(boot_fin, cost_high), "high ($980)")
)

# Same bootstrap draws, cost per visit adjusted to 2026 NYC dollars (median and IQR).
# Scaling by a constant moves the dollars but not the sign or significance.
adj_label = function(x) paste0("adjusted ($", format(round(x), big.mark = ","), ", 2026 NYC)")
table_fin_adj = bind_rows(
  summarize_boot(scale_cost(boot_fin, cost_low  * adj_total), adj_label(cost_low  * adj_total)),
  summarize_boot(scale_cost(boot_fin, cost_adj),              adj_label(cost_adj)),
  summarize_boot(scale_cost(boot_fin, cost_high * adj_total), adj_label(cost_high * adj_total))
)

# The three adjustment factors, with the cost per visit after each step
table_adj = tibble(
  step   = c("Casey et al. (2022) median, Florida 2014", "x general inflation (CPI-U all items)",
             "x healthcare above inflation (CPI-U hospital services / all items)",
             "x location (BEA RPP, NYC metro / Florida)",
             "sensitivity: CPI-U medical care instead of hospital services, x location"),
  factor = c(1, adj_inflation, adj_healthcare, adj_location, (cpi_med_2026 / cpi_med_2014) * adj_location),
  cost_per_visit = c(cost_base, cost_base * adj_inflation, cost_base * adj_inflation * adj_healthcare,
                     cost_adj, cost_base * (cpi_med_2026 / cpi_med_2014) * adj_location)
)

# Point estimates (observed data, no resampling) with the bootstrap 95% CI.
# These are the dollar figures to quote; table_financial.csv 'estimate' is the bootstrap median.
point_table = function(cost, label) {
  b = scale_cost(boot_fin, cost)
  tibble(
    cost_case = label,
    quantity  = c("cost_a", "cost_b", "savings"),
    point     = c(point_fin$cost_a, point_fin$cost_b, point_fin$savings) * cost,
    lower     = c(quantile(b$cost_a, 0.025), quantile(b$cost_b, 0.025), quantile(b$savings, 0.025)),
    upper     = c(quantile(b$cost_a, 0.975), quantile(b$cost_b, 0.975), quantile(b$savings, 0.975))
  )
}
table_fin_point = bind_rows(point_table(cost_base, "base ($597, Florida 2014)"),
                            point_table(cost_adj, adj_label(cost_adj)))

# Share of bootstrap runs where high-PM days had MORE asthma visits
prob_positive = mean(boot_fin$excess > 0)

# Annualized base-case savings (study window: weekdays analyzed per borough)
window_weekdays = n_distinct(pm_daily$date)
annual_factor = weekdays_per_year / window_weekdays

# ---- 5. Save and print -------------------------------------------------------

write_csv(table_pm,       "output/table_pm_ci.csv")
write_csv(tests_midtown,  "output/tests_midtown_vs_others.csv")
write_csv(table_er,       "output/table_er_high_vs_normal.csv")
write_csv(tests_borough,  "output/tests_asthma_by_borough.csv")
write_csv(table_fin,      "output/table_financial.csv")
write_csv(table_fin_adj,  "output/table_financial_adjusted.csv")
write_csv(table_fin_point,"output/table_financial_point.csv")
write_csv(table_adj,      "output/table_cost_adjustment.csv")

# Figure: mean rush-hour PM2.5 with 95% bootstrap CI
p1 = ggplot(table_pm, aes(x = reorder(monitor, mean_pm), y = mean_pm)) +
  geom_col(fill = "grey70") +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper), width = 0.2) +
  geom_hline(yintercept = threshold, linetype = "dashed") +
  coord_flip() +
  labs(x = NULL, y = "Mean weekday rush-hour PM2.5 (ug/m3), 95% bootstrap CI",
       title = "Rush-hour PM2.5 by monitor, Aug 1 - Oct 27, 2026",
       caption = "Dashed line: 9 ug/m3 (EPA annual standard)") +
  theme_classic()
ggsave("output/fig_pm_ci.png", p1, width = 7, height = 4, dpi = 200)

# Figure: financial scenarios (base cost)
fig_fin = table_fin %>%
  filter(cost_case == "base ($597)", quantity %in% c("cost_a", "cost_b", "savings")) %>%
  mutate(quantity = recode(quantity, cost_a = "Scenario A (observed)",
                           cost_b = "Scenario B (Midtown -15%)", savings = "Savings (A - B)"),
         quantity = factor(quantity, levels = c("Scenario A (observed)",
                                                "Scenario B (Midtown -15%)", "Savings (A - B)")))
p2 = ggplot(fig_fin, aes(x = quantity, y = estimate)) +
  geom_col(fill = "grey70") +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.2) +
  geom_hline(yintercept = 0) +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(x = NULL, y = "Asthma ER cost, study window (USD), 95% bootstrap CI",
       title = "Estimated asthma ER cost tied to high-PM2.5 days",
       caption = "Cost per visit: $597 (Casey et al., 2022). 1,000 bootstrap runs.") +
  theme_classic()
ggsave("output/fig_financial.png", p2, width = 7, height = 4, dpi = 200)

# Figure: same scenarios with the cost per visit in 2026 NYC dollars (point estimates)
fig_adj = table_fin_point %>%
  filter(cost_case != "base ($597, Florida 2014)") %>%
  mutate(quantity = recode(quantity, cost_a = "Scenario A (observed)",
                           cost_b = "Scenario B (Midtown -15%)", savings = "Savings (A - B)"),
         quantity = factor(quantity, levels = c("Scenario A (observed)",
                                                "Scenario B (Midtown -15%)", "Savings (A - B)")))
p3 = ggplot(fig_adj, aes(x = quantity, y = point)) +
  geom_col(fill = "grey70") +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.2) +
  geom_hline(yintercept = 0) +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(x = NULL, y = "Asthma ER cost, study window (2026 NYC USD), 95% bootstrap CI",
       title = "Estimated asthma ER cost tied to high-PM2.5 days, adjusted cost per visit",
       caption = paste0("Cost per visit: $", format(round(cost_adj), big.mark = ","),
                        " = $597 (Casey et al., 2022) x inflation x hospital prices x NYC location. 1,000 bootstrap runs.")) +
  theme_classic()
ggsave("output/fig_financial_adjusted.png", p3, width = 7, height = 4, dpi = 200)

options(width = 140, pillar.sigfig = 4)
cat("\n=== 1. PM2.5 by monitor (compare to Table 1) ===\n"); print(as.data.frame(table_pm), digits = 3)
cat("\n=== 2. Midtown vs each other monitor (Welch t-test) ===\n"); print(as.data.frame(tests_midtown), digits = 3)
cat("\n=== 3. ER visits, high vs normal PM2.5 days (within borough) ===\n"); print(as.data.frame(table_er), digits = 3)
cat("\n=== 3b. Asthma (all ages) by borough ===\n"); print(as.data.frame(tests_borough), digits = 3)
cat("\n=== 4. Financial impact (study window) ===\n"); print(as.data.frame(table_fin), digits = 3)
cat("\n=== 4b. Cost per visit adjusted to 2026 NYC dollars ===\n"); print(as.data.frame(table_adj), digits = 5)
cat("\n=== 4c. Dollar figures to quote: point estimate with bootstrap 95% CI ===\n"); print(as.data.frame(table_fin_point), digits = 6)
cat("\nPoint estimates (no bootstrap): failure days A =", point_fin$fail_a,
    "| B =", point_fin$fail_b, "| excess visits per failure day =", round(point_fin$excess, 2), "\n")
cat("Share of bootstrap runs with excess > 0:", round(prob_positive, 3), "\n")
cat("Weekdays in window:", window_weekdays, "| annualizing factor:", round(annual_factor, 2), "\n")
base_sav = table_fin %>% filter(cost_case == "base ($597)", quantity == "savings")
cat("Annualized base-case savings: $", round(base_sav$estimate * annual_factor),
    " (95% CI $", round(base_sav$lower * annual_factor), " to $",
    round(base_sav$upper * annual_factor), ")\n", sep = "")
