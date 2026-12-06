library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)
fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>
  filter(!is.na(y_next))
X <- fm_u |> select(-date, -y_next) |> as.matrix()
y <- fm_u$y_next
train <- fm_u$date < as.Date("1979-12-01")
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01")
X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train)
mean(y_val)
length(y_train)
length(y_val)

#2.1b
# The mean of next month's change in the unemployment rate is 0.0025 percentage 
# points over the training sample and -0.005 over the validation sample. Both
# are close to zero.
# Since the target is a monthly change, the mean times the number of months
# gives the total change in the unemployment rate over the sample. Over the
# training sample, 0.0025 * 237 = +0.6, so unemployment ended the period about
# 0.6 points higher thann it started. Over the validation sample, -0.005 * 120
# = -0.6. So unemployment ended the 1980s about 0.6 points lower than it started.
# The near zero means hide large swings within each sample, such as the rise in
# unemployment during the 1970s recessions and the peak is near 11% in 1982. Those
# increases and decreases ultimately cancel out, so the mean really only reflects 
# the net change from the start of the sample to the end.

grid <- 10^seq(2, -3, length.out = 60)
fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)
validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))
ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()
lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# 2.2
# The validation sample chooses lambda = 0.0126 for the lasso and
# lambda = 0.287 for ridge regression, with both reaching a validation RMSE
# of about 0.18. When lambda is very large, the penalty shrinks the
# parameters to (or toward) zero, so the model essentially forecasts the
# training-sample mean and ignores the predictors. This underfits, and the
# validation RMSE rises to about 0.207. The lasso's line is flat at large
# lambda because it has set every parameter to exactly zero, while ridge
# approaches the same level gradually because it shrinks parameters without
# setting them exactly to zero. When lambda is very small, there is little
# penalty, so the model is close to OLS with 121 predictors and only 237
# observations. It overfits noise in the training sample that does not carry
# over to the 1980s, and the validation RMSE rises (to about 0.22 for ridge).
# The best forecasts come from an intermediate lambda that balances these two
# problems, which is the bias-variance tradeoff.
                                            
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)
kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))
kept
nrow(kept)
"UNRATE" %in% kept$series

# 2.3
# The lasso keeps 19 of the 121 series. The five with the largest parameters
# (in absolute value) are:
#   USTPU (employment in trade, transportation & utilities; tcode 5, log growth): -0.096
#   NDMANEMP (employment in nondurable goods manufacturing; tcode 5, log growth): -0.049
#   IPMAT (industrial production: materials; tcode 5, log growth): -0.028
#   HOUSTW (housing starts in the West; tcode 4, log level): -0.024
#   CUSR0000SAS (CPI: services; tcode 6, change in inflation): +0.022
# The first four signs make economic sense. Faster growth in employment and
# industrial production this month, and more housing starts, signal a
# strengthening economy, so unemployment should fall next month (a negative
# parameter). The positive parameter on the change in services inflation is
# harder to explain. It may reflect the 1970s and early 1980s, when rising
# inflation came with rising unemployment (stagflation) and the Fed raised
# rates sharply to fight inflation. It could also be a spurious relationship
# that the lasso picked up in this sample. UNRATE itself is not among the
# series kept. Its information is largely captured by the employment growth
# series, which are highly correlated with it, and when predictors are
# correlated the lasso tends to keep one and drop the others. One caveat is
# that the parameters are in each series' original units, so their sizes are
# not directly comparable. For example, HOUSTW is a log level while the
# others are growth rates.

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]
e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}
unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
length(origins)
saveRDS(list(e_ar = e_ar, e_ridge = e_ridge, e_lasso = e_lasso,
             n_kept = n_kept, dates = fm_u$date[origins],
             unrate_results = unrate_results),
        "results/part2_race.rds")

(unrate_results$RMSE[1] - unrate_results$RMSE[3]) / unrate_results$RMSE[1] * 100

# 2.4a
# The horse race contains 360 forecasts, one for each month from January 1990
# to December 2019.
#
#   Model   RMSE   MAE
#   AR(1)   0.152  0.116
#   Ridge   0.144  0.111
#   Lasso   0.136  0.107
#
# The lasso forecasts best, with the lowest RMSE and the lowest MAE. It
# reduces the RMSE by about 11% relative to the AR(1). Ridge regression
# also beats the AR(1), but by less (about 5%). Using information from the
# full set of FRED-MD predictors improves on a model that uses only the past
# change in unemployment, and selecting a small number of predictors (lasso)
# works better here than keeping all of them with shrunken parameters (ridge).

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# 2.4b
# The Diebold-Mariano test with squared error loss gives DM = 3.80 with a
# p-value of 0.0002. We reject the null hypothesis that the AR(1) and the
# lasso are equally accurate at any conventional significance level. The
# test statistic compares the squared errors of the AR(1) with those of the
# lasso, so the positive statistic means the AR(1) has larger squared errors
# on average. The lasso's improvement in forecast accuracy over the AR(1) is
# therefore statistically significant, not just a result of chance in this
# test sample.

tibble(date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept by the Lasso, 1990-2019",
       x = "Forecast origin", y = "Series kept") +
  theme_minimal()
range(n_kept)

# 2.4c
# The number of series the lasso keeps changes over time, ranging from 15 to
# 24. It keeps about 18-20 series through most of the 1990s, rises to as many
# as 24 in the late 1990s, falls back to about 18 in the early 2000s, and
# drifts down to 15-17 after the 2008 recession. The count also jumps up and
# down from one month to the next, even though each training sample adds only
# one new observation. This shows that the lasso's choice of predictors is
# not very stable. Many of the FRED-MD series are highly correlated (for
# example, the different employment series), and small changes in the data
# can cause the lasso to swap one correlated predictor for another or to drop
# a predictor that is near the cutoff. This plot also understates the
# instability, because it only shows how many series are kept, not which
# ones: the set of selected series can change even when the count stays the
# same. The lasso is therefore useful for forecasting, but its selected
# variables should not be interpreted as the "true" drivers of unemployment.

penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}
race_unrate <- penalized_race("UNRATE")
race_houst <- penalized_race("HOUST")
race_both <- bind_rows(race_unrate, race_houst)
saveRDS(race_both, "results/part2_race_both.rds")
race_both

# 2.5
#   target  RMSE_AR  RMSE_ridge  RMSE_lasso
#   UNRATE  0.152    0.144       0.136
#   HOUST   0.0765   0.102       0.0761
#
# For housing starts, the lasso and the AR(1) forecast about equally well
# (RMSE of 0.0761 vs. 0.0765), while ridge regression does much worse, with
# an RMSE about 33% higher than the AR(1). This is the opposite of the
# unemployment results, where ridge beat the AR(1).
#
# The difference comes from whether the problem is sparse or dense. Housing
# starts enter FRED-MD as a log level and are very persistent, so this
# month's value is by far the best predictor of next month's value. The best
# forecasting model puts a parameter close to 1 on that one predictor and
# close to 0 on the rest, which makes this a sparse problem. The AR(1) is
# exactly this kind of model. The lasso can also produce it, because it
# can keep the parameter on housing starts large while setting most other
# parameters to exactly zero. Ridge cannot do this. It shrinks every
# parameter toward zero, including the parameter on this month's housing
# starts, and it spreads weight across the many correlated housing series
# (regional starts and permits) instead of putting it on the one that
# matters. Shrinking the key parameter pulls the forecasts toward the mean,
# which is costly for a series this persistent.
#
# Unemployment changes are closer to a dense problem. Many labor market
# indicators each carry a little information about next month's change in
# unemployment, and no single predictor dominates. That is the setting where
# ridge works well, which is why it beat the AR(1) there.

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,
            Temp = max(Temperature),
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),
         Lag1 = lag(Peak, 1),
         Lag7 = lag(Peak, 7),
         TempLag1 = lag(Temp, 1)) |>
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.4) +
  labs(title = "Daily Peak Electricity Demand vs. Maximum Temperature, Victoria",
       x = "Daily maximum temperature (°C)",
       y = "Peak half-hourly demand (GW)") +
  theme_minimal()

# 3.1b
# The relationship between peak demand and the daily maximum temperature is
# U-shaped (nonlinear). On cool days (maximum temperatures of 10-15°C), peak
# demand is relatively high, around 6-7 GW. Peak demand is lowest on mild
# days, around 20-25°C, where it is often 4.5-5.5 GW. Above about 25°C, peak
# demand rises steeply, reaching about 9 GW on the hottest days (above 40°C).
# The rise on the hot side is much steeper than on the cold side, and the
# points are also more spread out.
#
# The shape comes from how people use energy to heat and cool buildings. On
# cold days, households and businesses use electric heating, which raises
# demand. On mild days, little heating or cooling is needed, so demand is at
# its lowest. On hot days, air conditioners run at the same time across the
# state, especially in the late afternoon, which creates very high peaks.
# Melbourne's winter days are rarely very cold, while its summer heat waves
# can be extreme, so the cooling side of the U is much steeper than the
# heating side.

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")
fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}
tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)
xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
saveRDS(xgb_grid, "results/xgb_grid.rds")

# 3.2
# The code tries 3 x 2 x 2 = 12 combinations of tuning parameters (tree
# depth of 2, 4, or 6; learning rate of 0.05 or 0.3; and 100 or 500 rounds).
# The chosen combination is a depth of 2, a learning rate of 0.3, and 100
# rounds, which gives a validation RMSE of 0.315 GW for 2013.
#
# Shallow trees do better than deep ones. The three best combinations all use
# trees of depth 2 or 4, and all four combinations with depth 6 are among the
# worst, with validation RMSEs of 0.363-0.369. Averaged over the other
# settings, the validation RMSE rises from about 0.336 at depth 2 to 0.348 at
# depth 4 and 0.367 at depth 6. With only one year (366 days) of training
# data and five features, deeper trees have enough splits to fit noise in
# 2012 that does not carry over to 2013, so they overfit.
#
# The learning rate and the number of rounds also work together. A low
# learning rate with only 100 rounds (depth 2, 0.05, 100) does poorly
# (0.365) because the model takes too few small steps and underfits, while
# the same learning rate with 500 rounds (0.320) does almost as well as the
# best combination. These results are based on a single validation year,
# so the ranking of the close combinations may not be very reliable.

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]
elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}
elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
saveRDS(elec_fc, "results/elec_fc.rds")
elec_accuracy(elec_fc)

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]
elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}
elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
saveRDS(elec_fc, "results/elec_fc.rds")
elec_accuracy(elec_fc)

# 3.3a
#   Model       RMSE   MAE
#   Boosting    0.318  0.217
#   Quadratic   0.337  0.226
#   Forest      0.339  0.226
#   Linear      0.489  0.336
#   SRW         0.862  0.497
#
# Ranking by RMSE: (1) boosting, (2) regression with temperature squared,
# (3) random forest, (4) regression linear in temperature, (5) seasonal
# random walk. Boosting has both the lowest RMSE and the lowest MAE, about
# 6% lower RMSE than the quadratic regression. The quadratic regression and
# the forest are nearly tied. The linear regression does much worse, because
# it cannot capture the U-shaped relationship between temperature and demand,
# and the seasonal random walk is by far the worst.
#
# For total daily demand from in class, the regression with temperature squared
# forecast best (RMSE 7.90), with boosting a close second (8.07) and the
# forest a more distant third (9.67). For peak demand the top two switch
# places, and the forest closes most of its gap with the quadratic
# regression. One explanation is that peak demand depends more on
# nonlinearities and interactions (for example, how temperature affects demand
# differently on weekdays and weekends) that a single quadratic term in
# temperature does not capture but trees can. The overall pattern is the
# same in both cases where models that allow a nonlinear effect of temperature
# do far better than the linear regression and the seasonal random walk.
# The comparison is not exact, because in class the models were re-estimated
# every day and boosting used different tuning parameters, while here they
# are re-estimated every 28 days with parameters chosen in 3.2.

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |>
  filter(Actual > max(elec$Peak[year(elec$Date) <= 2013])) |>
  select(Date, Actual, quadratic, forest, boosting)

# 3.3b
# The largest peak in the 2012-2013 training data is 8.90 GW. In 2014, the
# peak was higher than this on five days: January 14-17 (a multi-day heat
# wave) and January 28, with actual peaks between 9.11 and 9.35 GW.
#
#   Date        Actual  Quadratic  Forest  Boosting
#   2014-01-14  9.11    9.72       7.67    8.68
#   2014-01-15  9.18    10.2       7.91    8.34
#   2014-01-16  9.35    10.9       7.89    8.37
#   2014-01-17  9.28    10.9       7.85    8.19
#   2014-01-28  9.22    9.22       8.08    8.52
#
# On every one of these days, the forest and boosting forecasts are below the
# actual peak, and all of their forecasts are below 8.90 GW, the highest peak
# in the training data. The forest underpredicts by about 1.2-1.5 GW and
# boosting by about 0.4-1.1 GW. In contrast, the regression with temperature
# squared forecasts peaks above the training-sample record on all five days.
# It overpredicts during the January 14-17 heat wave (by up to 1.6 GW) and
# is almost exactly right on January 28.
#
# This happens because trees cannot extrapolate. A tree's forecast is the
# average of the training observations in the leaf that the new observation
# falls into, so a forest (an average of trees) can never forecast a value
# above the largest value in its training data. Boosting adds up many small
# trees, but in practice its forecasts also stay within the range of the
# training data. When the temperature is hotter than anything seen in
# training, the trees put these days in the same leaf as the hottest training
# days and forecast a similar peak. The quadratic regression has no such
# limit: its fitted curve keeps rising with temperature, so it can forecast a
# new record.
#
# This matters to a grid operator because the days with record demand are
# exactly the days when the grid is most at risk. Underpredicting the peak
# by 1-1.5 GW on these days means the operator may not have enough
# generating capacity standing by, which can lead to blackouts. Overpredicting
# the peak is much less costly, since it only means keeping some extra
# capacity ready. So even though boosting has the lowest RMSE over the whole
# year, the quadratic regression may be the safer model for planning
# capacity, and RMSE averaged over all days hides how the models perform on
# the days that matter most.

features2 <- c(features, "TempLag1")
elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
saveRDS(elec_fc2, "results/elec_fc2.rds")
elec_accuracy(elec_fc2)

# all seven models in one table, for comparison
elec_accuracy(left_join(elec_fc, elec_fc2, by = c("Date", "Actual")))

# 3.4
#   Model                RMSE   MAE
#   quadratic_templag    0.272  0.191
#   boosting_templag     0.300  0.206
#   boosting             0.318  0.217
#   quadratic            0.337  0.226
#   forest               0.339  0.226
#   linear               0.489  0.336
#   srw                  0.862  0.497
#
# Adding yesterday's maximum temperature helps both models, but it helps the
# regression much more. The RMSE of the regression with temperature squared
# falls from 0.337 to 0.272, a reduction of about 19%. The RMSE of boosting
# falls from 0.318 to 0.300, a reduction of about 6%. The regression with
# temperature squared and yesterday's temperature (and its square) is now
# the best model overall, with both the lowest RMSE and the lowest MAE, and
# it beats boosting with the same feature by about 9%.
#
# This shows that building better features can matter more than choosing a
# fancier model. Switching from the quadratic regression to boosting (with
# the same features) lowered the RMSE by only 0.019 GW, while adding one
# well-motivated feature to the simple regression lowered it by 0.065 GW,
# more than three times as much. The new feature works because it reflects
# a real mechanism. During a heat wave, buildings heat up over several days,
# so demand on a hot day depends on how hot yesterday was. Thinking carefully
# about what drives the variable being forecast can improve forecasts more
# than adding model flexibility, and a simple model with good features can
# beat a machine learning model with weaker ones.       

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")
rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)
head(rec_raw)
range(rec_raw$date)

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,
           dunemp = UNRATE - lag(UNRATE, 3),
           rec_h = lead(USREC, h)) |>
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}
set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")
nrow(rec_fc_3)
nrow(rec_fc_12)

score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

# 4.3a
# h = 3:  logit_unemp 0.0819/0.884, logit_both 0.0853/0.823,
#         forest 0.0917/0.823, bench 0.0965/0.558, logit_term 0.0982/0.554
# h = 12: logit_term 0.0843/0.815, logit_both 0.0861/0.790,
#         bench 0.0924/0.565, forest 0.0937/0.757, logit_unemp 0.0938/0.600
# (Brier / AUC)
#
# The unemployment change is the best predictor at h = 3, and the term
# spread is the best at h = 12, with the lowest Brier score and highest AUC
# in each case. Neither beats the benchmark's Brier score at both horizons.
# The term spread loses to it at h = 3, and the unemployment change loses
# to it at h = 12.
#
# Unemployment starts rising as a recession begins, so it signals recessions
# that are starting now but says little about a year ahead. An inverted
# yield curve reflects tight monetary policy, which affects the economy with
# a long lag, so it predicts recessions about a year out. By three months
# before a recession, the Fed has often started cutting rates and the curve
# has steepened again, so the term spread is less useful at short horizons.

rec_raw |>
  filter(date >= as.Date("1954-01-01"), date <= as.Date("2024-12-01")) |>
  mutate(start = USREC == 1 & lag(USREC, default = 0) == 0) |>
  summarise(recessions = sum(start), recession_months = sum(USREC))

# 4.3b
# The random forest does worse than the logit with the same two predictors
# at both horizons (Brier 0.0917 vs. 0.0853 at h = 3, and 0.0937 vs. 0.0861
# at h = 12). At h = 12 it is even worse than the benchmark.
# The problem is that there are very few recessions to learn from: only 11
# between 1954 and 2024 (108 recession months), and only 5 before the first
# forecast in 1979. Recession months come in clusters, so the forest
# effectively has a handful of episodes to learn from. A flexible model like
# a forest fits the details of those few episodes, including noise, and
# produces probabilities that do not generalize to new recessions. The logit
# imposes a simple, smooth relationship (a higher term spread or a larger
# rise in unemployment always moves the probability in the same direction),
# which is a useful restriction when there is so little data.

rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# 4.4a
# The forecast gives little warning. Before each recession it stays around
# 0.1-0.2, no higher than in normal times. It mostly rises once a recession
# is already under way and often peaks near the end or after (in 2001 and
# 2020 it peaks after the recession ended). This is because unemployment
# only rises once firms start laying off workers.
# For a policymaker, this signal comes too late to prevent a recession,
# since policy takes months to affect the economy. It is more useful for
# confirming quickly that a recession has started than for preventing one.

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)
rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# 4.4b
# The ROC curve lies above the 45-degree line, so the forecasts rank
# recession months above normal months well (AUC 0.884). But they are not
# well calibrated. When the forecast is below 0.1 (255 months, average
# 0.069), a recession happened in only 0.4% of months, so these forecasts
# are too high. Forecasts of 0.1-0.2 are close (0.134 vs. 0.118). Forecasts
# of 0.2-0.4 are too low. They average 0.278, but 44.7% of these months
# were recessions. Forecasts above 0.4 are too high since they average 0.609,
# but only 41.7% were recessions. The top two groups contain only 47 and 24
# months, so these comparisons are noisy.

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# 4.4c
# TPR = 0.491: in 49.1% of recession months, the forecast was above 25%, so
# the manufacturer would have cut production in about half of the months
# when a recession actually came. In the other half, it would have missed
# the recession and kept production plans too high.
# FPR = 0.058: in 5.8% of non-recession months, the forecast was above 25%,
# so the manufacturer would have cut production unnecessarily (a false
# alarm) in about 1 out of every 17 normal months.
# If a missed recession is much more costly than a false alarm, the
# manufacturer should lower the threshold. A lower threshold triggers cuts
# more often, which catches more recessions (higher TPR) at the cost of
# more false alarms (higher FPR). That trade is worth making when false
# alarms are cheap relative to missed recessions.

