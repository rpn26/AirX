# checks/cross_check.R
# Confirms the three AirX analyses use the same inputs and reproduces the headline numbers.
# Run from the repo root on a branch that has all three analyses:  Rscript checks/cross_check.R
# Needs R packages dplyr, readr, MASS. Reads committed files only; writes nothing.

suppressMessages({library(dplyr); library(readr); library(MASS)})
select = dplyr::select
options(width=160)
# ---- G3 (Carter) daily PM, recomputed from raw exactly as prelim_analysis.R
sites = tibble(SiteID=c("36061NY09929","36005NY12387","36047NY07974","36081NY07615","36085NY03820"),
  monitor=c("Midtown-DOT","Cross Bronx Expy","BQE","Van Wyck","SI Expwy"), borough=c("Manhattan","Bronx","Brooklyn","Queens","Staten Island"))
h = bind_rows(read_csv("August_PM2.5.csv",col_types="dccd"),read_csv("September_PM2.5.csv",col_types="dccd"),read_csv("October_PM2.5.csv",col_types="dccd")) %>% inner_join(sites,by="SiteID") %>%
 mutate(utc=as.POSIXct(ObservationTimeUTC,tz="UTC",format="%Y-%m-%d %H:%M:%OS"), local=as.POSIXct(format(utc,tz="America/New_York"),tz="America/New_York"), date=as.Date(format(local,"%Y-%m-%d")), hour=as.integer(format(local,"%H")), weekday=as.integer(format(local,"%u")))
g3 = h %>% filter(weekday<=5, hour %in% c(6:9,16:19), !is.na(Value), date>=as.Date("2026-08-01"), date<=as.Date("2026-10-27"), !date %in% as.Date(c("2026-09-07","2026-10-12"))) %>%
 group_by(monitor,borough,date) %>% summarize(n_hours=n(), pm=mean(Value), .groups="drop") %>% filter(n_hours>=6)
g1 = read_csv("results/spc_daily_values.csv", show_col_types=FALSE) %>% select(monitor,date,pm_g1=pm25)
ad = read_csv("outputs/data/analysis_data.csv", show_col_types=FALSE)
g2 = ad %>% distinct(monitor=site, borough, date, pm_g2=pm25, temp_f, rh)
j = g3 %>% full_join(g1, by=c("monitor","date")) %>% full_join(g2, by=c("monitor","borough","date"))
cat("== 1. Daily rush-hour PM2.5, three pipelines\n")
cat("rows G3/G1/G2:", nrow(g3), nrow(g1), nrow(g2), "| joined:", nrow(j), "| any missing:", sum(is.na(j$pm)|is.na(j$pm_g1)|is.na(j$pm_g2)), "\n")
cat("max |G3-G1| =", max(abs(j$pm-j$pm_g1)), " max |G3-G2| =", max(abs(j$pm-j$pm_g2)), "\n")
cat("\n== 2. Control limits with exact d2 = 1.128 vs Roman's simulated d2\n")
lim = g3 %>% arrange(monitor,date) %>% group_by(monitor) %>% summarize(n=n(), mean=mean(pm), mrbar=mean(abs(diff(pm))), ucl_exact=mean+3*mrbar/1.128, lcl_exact=mean-3*mrbar/1.128, above_exact=sum(pm>ucl_exact), .groups="drop")
r = read_csv("outputs/tables/spc_summary.csv", show_col_types=FALSE) %>% transmute(monitor=site, ucl_roman=ucl, d2_roman=mr_bar/sigma_s, above_roman=days_above_ucl)
o = read_csv("results/spc_limits.csv", show_col_types=FALSE) %>% transmute(monitor, ucl_owyn=ucl, lcl_owyn=lcl)
print(as.data.frame(lim %>% left_join(o,by="monitor") %>% left_join(r,by="monitor")), digits=5)
cat("values within 0.2 of the exact UCL:\n"); print(as.data.frame(g3 %>% left_join(lim,by="monitor") %>% filter(abs(pm-ucl_exact)<0.2) %>% select(monitor,date,pm,ucl_exact)), digits=5)
cat("\n== 3. ER visits: Roman's analysis table vs raw EpiQuery files\n")
read_er = function(file){ raw = read.delim(file, fileEncoding="UTF-16", check.names=FALSE, stringsAsFactors=FALSE); names(raw)[9]="visits"
  raw %>% as_tibble() %>% select(outcome=Ind1Name, borough=Dim1Value, age_group=Dim2Value, date=Date, visits) %>% mutate(date=as.Date(date,format="%m/%d/%y"), visits=as.numeric(gsub(",","",visits))) }
er = bind_rows(read_er("Asthma_Data.csv"), read_er("Respiratory.csv"))
cmp = ad %>% select(outcome,borough,age_group,date,visits) %>% inner_join(er, by=c("outcome","borough","age_group","date"), suffix=c("_g2","_raw"))
cat("matched rows:", nrow(cmp), "of", nrow(ad), "| max |diff| =", max(abs(cmp$visits_g2-cmp$visits_raw)), "| age groups in G2:", paste(sort(unique(ad$age_group)),collapse="; "), "\n")
allage = er %>% filter(borough!="Citywide", borough!="Unknown") %>% group_by(outcome,borough,date) %>% summarize(all=visits[age_group=="All age groups"], sum4=sum(visits[age_group!="All age groups"]), .groups="drop")
cat("All-ages count vs sum of the four age groups: equal on", sum(allage$all==allage$sum4), "of", nrow(allage), "borough-days; max gap", max(allage$all-allage$sum4), "\n")
cat("\n== 4. Weather: G2 rush-hour vs G3 daily mean (Central Park)\n")
wx = read_csv("NYC_centralpark_weather_2026-08-01_to_2026-10-27.csv", col_types="cccc") %>% mutate(date=as.Date(substr(valid,1,10)), tmpf=suppressWarnings(as.numeric(tmpf)), relh=suppressWarnings(as.numeric(relh))) %>% group_by(date) %>% summarize(tmpf=mean(tmpf,na.rm=TRUE), relh=mean(relh,na.rm=TRUE))
w = g2 %>% distinct(date,temp_f,rh) %>% inner_join(wx,by="date")
cat("days:", nrow(w), "| temp: rush mean", round(mean(w$temp_f),1), "daily mean", round(mean(w$tmpf),1), "r =", round(cor(w$temp_f,w$tmpf),3), "| RH: rush", round(mean(w$rh),1), "daily", round(mean(w$relh),1), "r =", round(cor(w$rh,w$relh),3), "\n")
cat("\n== 5. G3 headline (asthma, all ages, high vs normal) under each weather definition\n")
m = g3 %>% inner_join(er %>% filter(outcome=="Asthma", age_group=="All age groups"), by=c("borough","date")) %>% left_join(wx,by="date") %>% left_join(g2 %>% distinct(date,temp_f,rh), by="date") %>% mutate(high=pm>9)
f = function(fm){ s=summary(lm(fm,data=m))$coefficients["highTRUE",]; sprintf("%+.3f (SE %.2f, p = %.3f)", s[1], s[2], s[4]) }
cat("rows:", nrow(m), "high:", sum(m$high), "normal:", sum(!m$high), "\n")
cat("daily-mean weather (as in report):", f(visits ~ high + borough + tmpf + relh), "\n")
cat("rush-hour weather (as Research Design says):", f(visits ~ high + borough + temp_f + rh), "\n")
m$dow = factor(format(m$date,"%u"))
cat("rush-hour weather + day of week:", f(visits ~ high + borough + temp_f + rh + dow), "\n")
cat("\n== 6. Independent refit of Roman's multivariate model in R (negative binomial), % change per 10 ug/m3\n")
pc = read_csv("outputs/tables/pm25_effects.csv", show_col_types=FALSE) %>% filter(model=="Multivariate", sample=="Main") %>% select(outcome, age, roman_pct=pct_change, roman_p=p_value)
res = ad %>% group_by(outcome, age) %>% group_modify(~{ fit = suppressWarnings(glm.nb(visits ~ pm25 + temp_f + rh + borough + dow, data=.x)); b=coef(summary(fit))["pm25",]; tibble(r_pct=100*(exp(10*b[1])-1), r_p=b[4]) }) %>% ungroup()
print(as.data.frame(res %>% left_join(pc, by=c("outcome","age"))), digits=4)
