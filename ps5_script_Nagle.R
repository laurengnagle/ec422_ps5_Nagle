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
                                            
