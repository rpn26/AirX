# final_analysis.R
# AirX (SYSEN 5300): final report & poster numbers
#
# Builds on prelim_analysis.R (sourced unchanged, so every preliminary table is
# reproduced exactly) and adds:
#   1. A CI table for every ER-visit effect, in visits AND % change vs a normal day
#   2. Financial impact rebuilt on RESPIRATORY ER visits (the significant outcome),
#      replacing the asthma-based estimate (whose CI included $0)
#   3. A one-row-per-number "poster metrics" table (every quantity of interest + 95% CI)
#   4. Poster figures (ggplot): PM2.5 by monitor, and an age-group forest plot
#
# Run from the repo root:  Rscript final_analysis.R
# Outputs go to output/final/

source("prelim_analysis.R")   # sets threshold, merged, excess_fn, boot_within, table_er, table_pm, ...

library(tidyr)
dir.create("output/final", showWarnings = FALSE, recursive = TRUE)

# ---- Settings ----------------------------------------------------------------

# Cost per respiratory ER visit (USD)
# base: $597 median adult asthma ED cost (Casey et al., 2022), adjusted for CPI-U,
#       hospital-services price growth (BLS) and NYC regional prices (BEA RPP),
#       as derived in the team's Financial Impacts section -> $1,079
# low:  $530 national average cost per ED visit, 2017
#       (Moore & Liang, 2020, HCUP Statistical Brief #268), unadjusted floor
cost_resp = c("low ($530)" = 530, "base ($1,079)" = 1079)

# ---- 1. Effect table with CIs, in visits and % ------------------------------

effects = table_er %>%
  filter(model == "adjusted (borough + temp + humidity)") %>%
  mutate(
    pct_lower = 100 * boot_lower / mean_visits_normal,
    pct_upper = 100 * boot_upper / mean_visits_normal,
    ci_excludes_zero = boot_lower > 0 | boot_upper < 0,
    age = factor(age, levels = c("All age groups", "Ages 0-4 years", "Ages 5-17 years",
                                 "Ages 18-64 years", "Ages 65+ years"))
  ) %>%
  select(syndrome, age, excess_per_day, boot_lower, boot_upper, p,
         pct_change, pct_lower, pct_upper, mean_visits_normal, ci_excludes_zero) %>%
  arrange(syndrome, age)

write_csv(effects, "output/final/table_effects_ci.csv")

# ---- 2. Financial impact on respiratory visits -------------------------------

resp_days = merged %>%
  filter(syndrome == "Respiratory", age == "All age groups") %>%
  select(borough, date, pm, visits, tmpf, relh)

set.seed(5300)
point_resp = financial_once(resp_days, cost = 1)
boot_resp = bind_rows(lapply(1:n_boot, function(i) {
  financial_once(boot_within(resp_days), cost = 1)
}))

summ_resp = function(cost, label) {
  bind_rows(lapply(c("fail_a", "fail_b", "excess", "cost_a", "cost_b", "savings"), function(v) {
    m = if (v %in% c("cost_a", "cost_b", "savings")) cost else 1
    tibble(cost_case = label, quantity = v,
           point = point_resp[[v]] * m,
           lower = unname(quantile(boot_resp[[v]], 0.025)) * m,
           upper = unname(quantile(boot_resp[[v]], 0.975)) * m,
           se    = sd(boot_resp[[v]]) * m)
  }))
}
table_fin_resp = bind_rows(lapply(names(cost_resp), function(k) summ_resp(cost_resp[[k]], k)))
prob_positive_resp = mean(boot_resp$excess > 0)

write_csv(table_fin_resp, "output/final/table_financial_respiratory.csv")

# ---- 3. Poster metrics: every quantity of interest with its 95% CI ----------

get_eff = function(s, a) effects %>% filter(syndrome == s, age == a)
get_fin = function(case, q) table_fin_resp %>% filter(cost_case == case, quantity == q)
mid = table_pm %>% filter(monitor == "Midtown-DOT")
base_sav = get_fin("base ($1,079)", "savings")

metric_row = function(name, est, lo, hi, unit, note = "") {
  tibble(metric = name, estimate = est, ci_lower = lo, ci_upper = hi, unit = unit, note = note)
}
r_all = get_eff("Respiratory", "All age groups"); r_04 = get_eff("Respiratory", "Ages 0-4 years")
a_all = get_eff("Asthma", "All age groups")

poster_metrics = bind_rows(
  metric_row("Midtown mean rush-hour PM2.5", mid$mean_pm, mid$ci_lower, mid$ci_upper, "ug/m3",
             sprintf("%.0f%% of days > 9 ug/m3", mid$pct_gt_thr)),
  metric_row("Midtown minus other monitors (range of 4 Welch tests)",
             min(tests_midtown$diff), min(tests_midtown$diff_lower), max(tests_midtown$diff_upper),
             "ug/m3", "all p < 1e-6"),
  metric_row("Extra respiratory ER visits per high-PM borough-day (all ages)",
             r_all$excess_per_day, r_all$boot_lower, r_all$boot_upper, "visits",
             sprintf("p = %.3f; %+.1f%% vs normal day", r_all$p, r_all$pct_change)),
  metric_row("Extra respiratory ER visits per high-PM borough-day (ages 0-4)",
             r_04$excess_per_day, r_04$boot_lower, r_04$boot_upper, "visits",
             sprintf("p = %.3f; %+.1f%% vs normal day", r_04$p, r_04$pct_change)),
  metric_row("Extra asthma ER visits per high-PM borough-day (all ages)",
             a_all$excess_per_day, a_all$boot_lower, a_all$boot_upper, "visits",
             sprintf("p = %.2f; not significant", a_all$p)),
  metric_row("Scenario A respiratory ER cost, study window (base)",
             get_fin("base ($1,079)", "cost_a")$point, get_fin("base ($1,079)", "cost_a")$lower,
             get_fin("base ($1,079)", "cost_a")$upper, "USD", "91 failure days"),
  metric_row("Scenario B respiratory ER cost, Midtown -15% (base)",
             get_fin("base ($1,079)", "cost_b")$point, get_fin("base ($1,079)", "cost_b")$lower,
             get_fin("base ($1,079)", "cost_b")$upper, "USD", "81 failure days"),
  metric_row("Savings A - B, study window (base $1,079/visit)",
             base_sav$point, base_sav$lower, base_sav$upper, "USD",
             sprintf("%.1f%% of bootstrap runs had excess > 0", 100 * prob_positive_resp)),
  metric_row("Savings A - B, study window (low $530/visit)",
             get_fin("low ($530)", "savings")$point, get_fin("low ($530)", "savings")$lower,
             get_fin("low ($530)", "savings")$upper, "USD", ""),
  metric_row("Savings A - B, annualized (base)",
             base_sav$point * annual_factor, base_sav$lower * annual_factor,
             base_sav$upper * annual_factor, "USD per year",
             sprintf("x %.2f (250 / %d weekdays); assumes Aug-Oct pattern holds", annual_factor, window_weekdays))
)
write_csv(poster_metrics, "output/final/poster_metrics.csv")

# ---- 4. Figures --------------------------------------------------------------

red  = "#B31B1B"   # Cornell carnelian (poster template color)
grey = "#7F7F7F"
ink  = "#222222"

theme_poster = function(base = 7.5) {
  theme_minimal(base_size = base) +
    theme(panel.grid.minor = element_blank(),
          panel.grid.major.y = element_blank(),
          panel.grid.major.x = element_line(color = "#E3E3E3", linewidth = 0.3),
          axis.text = element_text(color = ink),
          axis.title = element_text(color = ink),
          strip.text = element_text(face = "bold", color = ink, size = base),
          legend.position = "bottom",
          legend.margin = margin(0, 0, 0, 0),
          legend.box.margin = margin(-4, 0, 0, 0),
          plot.margin = margin(2, 6, 2, 2),
          plot.background = element_rect(fill = "white", color = NA))
}

# Visual 1: mean rush-hour PM2.5 by monitor, 95% bootstrap CI
v1 = table_pm %>%
  mutate(label = paste0(monitor, "\n(", borough, ")"),
         is_mid = monitor == "Midtown-DOT")
fig_v1 = ggplot(v1, aes(x = mean_pm, y = reorder(label, mean_pm), fill = is_mid)) +
  geom_col(width = 0.62) +
  geom_errorbarh(aes(xmin = ci_lower, xmax = ci_upper), height = 0.25, linewidth = 0.4, color = ink) +
  geom_vline(xintercept = threshold, linetype = "dashed", linewidth = 0.4, color = ink) +
  annotate("text", x = threshold + 0.2, y = 5.55, label = "EPA standard", hjust = 0,
           vjust = 0.5, size = 2.3, color = ink) +
  geom_text(aes(x = 0.3, label = sprintf("%.1f", mean_pm)), hjust = 0, size = 2.6,
            color = "white", fontface = "bold") +
  scale_fill_manual(values = c(`TRUE` = red, `FALSE` = grey), guide = "none") +
  scale_x_continuous(limits = c(0, 15), expand = c(0, 0)) +
  scale_y_discrete(expand = expansion(add = c(0.6, 1.0))) +
  labs(x = expression(PM[2.5] * " (" * mu * "g/" * m^3 * "), mean with 95% CI"), y = NULL) +
  theme_poster()
ggsave("output/final/fig_poster_pm_by_monitor.png", fig_v1, width = 2.75, height = 1.72, dpi = 450)

# Visual 2: forest plot, % change in ER visits on high-PM days, by age group
v2 = effects %>%
  mutate(age = recode(age, "All age groups" = "All ages", "Ages 0-4 years" = "0-4",
                      "Ages 5-17 years" = "5-17", "Ages 18-64 years" = "18-64",
                      "Ages 65+ years" = "65+"),
         age = factor(age, levels = rev(c("All ages", "0-4", "5-17", "18-64", "65+"))),
         sig = if_else(ci_excludes_zero, "95% CI excludes 0", "95% CI includes 0"),
         syndrome = factor(syndrome, levels = c("Respiratory", "Asthma")))
fig_v2 = ggplot(v2, aes(x = pct_change, y = age, color = sig)) +
  geom_vline(xintercept = 0, linewidth = 0.4, color = ink) +
  geom_errorbarh(aes(xmin = pct_lower, xmax = pct_upper), height = 0, linewidth = 0.8) +
  geom_point(size = 1.8) +
  facet_wrap(~syndrome) +
  scale_color_manual(values = c("95% CI excludes 0" = red, "95% CI includes 0" = grey), name = NULL) +
  scale_x_continuous(labels = function(x) paste0(x, "%")) +
  labs(x = "Change in daily ER visits on high-PM2.5 days", y = "Age group") +
  theme_poster() +
  theme(legend.key.size = unit(6, "pt"), panel.spacing = unit(6, "pt"))
ggsave("output/final/fig_poster_er_forest.png", fig_v2, width = 2.75, height = 1.72, dpi = 450)

# Report figure: respiratory financial scenarios (base cost)
fig_fin = table_fin_resp %>%
  filter(cost_case == "base ($1,079)", quantity %in% c("cost_a", "cost_b", "savings")) %>%
  mutate(quantity = factor(recode(quantity, cost_a = "Scenario A (observed)",
                                  cost_b = "Scenario B (Midtown -15%)", savings = "Savings (A - B)"),
                           levels = c("Scenario A (observed)", "Scenario B (Midtown -15%)", "Savings (A - B)")))
p_fin = ggplot(fig_fin, aes(x = quantity, y = point)) +
  geom_col(fill = grey, width = 0.6) +
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.2) +
  geom_hline(yintercept = 0) +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(x = NULL, y = "Respiratory ER cost, study window (USD), 95% bootstrap CI",
       title = "Estimated respiratory ER cost tied to high-PM2.5 days",
       caption = "Cost per visit: $1,079 (Casey et al., 2022, inflation- and NYC-adjusted). 1,000 bootstrap runs.") +
  theme_classic()
ggsave("output/final/fig_financial_respiratory.png", p_fin, width = 7, height = 4, dpi = 200)

# ---- 5. Print ----------------------------------------------------------------

options(width = 160)
cat("\n=== FINAL: ER effects (adjusted), visits and % with 95% bootstrap CI ===\n")
print(as.data.frame(effects), digits = 3)
cat("\n=== FINAL: Respiratory financial impact ===\n"); print(as.data.frame(table_fin_resp), digits = 4)
cat("\n=== FINAL: Poster metrics ===\n"); print(as.data.frame(poster_metrics), digits = 4)
