# model_comparison.R
# AirX (SYSEN 5300): regression model comparison and fit checks
#
# What this script does:
#   1. Fits six models (M1-M6) of respiratory ER visits and compares them (Table 4)
#   2. Prints the fitted equation and checks the fit of the selected model, M3
#   3. Refits every outcome and age group with a time trend, M5 (Table 7, last column)
#
# Run from the repo root:  Rscript model_comparison.R
# Outputs go to output/final/

source("prelim_analysis.R")   # sets merged (one row per borough-day, outcome and age group)

dir.create("output/final", showWarnings = FALSE, recursive = TRUE)

# ---- 1. Data and model formulas ----------------------------------------------

# Add the two seasonal controls: days since the first day, and calendar month
model_data = merged %>%
  mutate(
    trend = as.numeric(date - min(date)),
    month = factor(format(date, "%m"))
  )

# high = TRUE on a defect day (mean rush-hour PM2.5 above 9 ug/m3)
# M4 swaps that yes/no indicator for the PM2.5 reading itself (pm)
formulas = list(
  M1 = visits ~ high + borough,
  M2 = visits ~ high + borough + tmpf,
  M3 = visits ~ high + borough + tmpf + relh,          # selected model
  M4 = visits ~ pm   + borough + tmpf + relh,
  M5 = visits ~ high + borough + tmpf + relh + trend,
  M6 = visits ~ high + borough + tmpf + relh + month
)

get_group = function(s, a) model_data %>% filter(syndrome == s, age == a)

# Fit one model and pull out the PM2.5 coefficient with its 95% CI and p-value
fit_one = function(d, model) {
  fit  = lm(formulas[[model]], data = d)
  s    = summary(fit)
  term = if (model == "M4") "pm" else "highTRUE"
  ci   = confint(fit)[term, ]
  tibble(
    model    = model,
    estimate = coef(fit)[[term]],
    ci_lower = ci[[1]],
    ci_upper = ci[[2]],
    p        = coef(s)[term, "Pr(>|t|)"],
    adj_r2   = s[["adj.r.squared"]],
    # R's AIC() also counts the residual variance as a parameter. Table 4 leaves
    # it out, so subtract 2. This doesn't change how the models rank.
    aic      = AIC(fit) - 2
  )
}

# ---- 2. Table 4: model comparison, respiratory ER visits ---------------------

compare_models = function(a) {
  d = get_group("Respiratory", a)
  bind_rows(lapply(names(formulas), function(m) fit_one(d, m))) %>%
    mutate(age = a, .before = 1)
}

table_models = bind_rows(
  compare_models("All age groups"),
  compare_models("Ages 0-4 years")
)
write_csv(table_models, "output/final/table_model_comparison.csv")

# ---- 3. Selected model (M3): equation and fit checks -------------------------

resp_all = get_group("Respiratory", "All age groups") %>% arrange(borough, date)
m3 = lm(formulas[["M3"]], data = resp_all)
s3 = summary(m3)
f3 = s3[["fstatistic"]]

# Normal residuals? Shapiro-Wilk (a small p means not normal)
shapiro_p = shapiro.test(resid(m3))[["p.value"]]

# Equal variance? Breusch-Pagan: regress the squared residuals on the same predictors
aux  = lm(resid(m3)^2 ~ high + borough + tmpf + relh, data = resp_all)
bp   = nobs(m3) * summary(aux)[["r.squared"]]
bp_p = pchisq(bp, df = length(coef(aux)) - 1, lower.tail = FALSE)

# Independent days? Durbin-Watson, with days in order within each borough
# (2 = no autocorrelation; below 2 = back-to-back days are alike)
dw = sum(diff(resid(m3))^2) / sum(resid(m3)^2)

# How closely temperature tracks the calendar (why season is hard to separate)
daily_weather = model_data %>% distinct(date, trend, tmpf)
temp_date_r = with(daily_weather, cor(tmpf, trend))

table_fit = tibble(
  check = c("Borough-days", "Defect days", "R-squared", "Adjusted R-squared",
            "F statistic", "Residual standard error", "Shapiro-Wilk p",
            "Breusch-Pagan p", "Durbin-Watson", "Temperature-date correlation"),
  value = c(nobs(m3), with(resp_all, sum(high)), s3[["r.squared"]], s3[["adj.r.squared"]],
            f3[["value"]], sigma(m3), shapiro_p,
            bp_p, dw, temp_date_r)
)
write_csv(table_fit, "output/final/table_m3_fit_checks.csv")

# ---- 4. Table 7, last column: every group with a time trend (M5) -------------

groups = model_data %>% distinct(syndrome, age) %>% arrange(desc(syndrome), age)

table_trend = bind_rows(lapply(seq_len(nrow(groups)), function(i) {
  s = groups[["syndrome"]][i]
  a = groups[["age"]][i]
  d = get_group(s, a)
  m3_i = fit_one(d, "M3")
  m5_i = fit_one(d, "M5")
  tibble(
    syndrome    = s,
    age         = a,
    m3_estimate = m3_i[["estimate"]], m3_p = m3_i[["p"]], m3_adj_r2 = m3_i[["adj_r2"]],
    m5_estimate = m5_i[["estimate"]], m5_p = m5_i[["p"]]
  )
}))
write_csv(table_trend, "output/final/table_time_trend.csv")

# ---- 5. Print ----------------------------------------------------------------

options(width = 140)
cat("\n=== Table 4. Model comparison, respiratory ER visits ===\n")
print(as.data.frame(table_models), digits = 4)
cat("\n=== M3 coefficients, respiratory, all ages ===\n")
print(round(coef(m3), 2))
cat("\n=== M3 fit checks ===\n")
print(as.data.frame(table_fit), digits = 4)
cat("\n=== Table 7. With and without a time trend ===\n")
print(as.data.frame(table_trend), digits = 3)
