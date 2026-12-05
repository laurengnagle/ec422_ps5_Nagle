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

