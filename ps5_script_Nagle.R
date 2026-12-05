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