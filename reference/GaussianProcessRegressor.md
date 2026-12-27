# Gaussian process regression

Gaussian process regression with the kernel \\c \exp(-\|\|x - x'\|\|^2 /
(2\ell^2))\\ plus optional white noise, following
`sklearn.gaussian_process.GaussianProcessRegressor` with its default
kernel, `ConstantKernel(1) * RBF(1)`. By default `constant_value`,
`length_scale` (and `noise_level`, when it is positive) start from the
values given and are chosen by maximising the log marginal likelihood
with L-BFGS-B within scikit-learn's bounds of 1e-5 to 1e5. Set
`optimizer = NULL` to keep them fixed.

## Construction

`GaussianProcessRegressor$new(length_scale = 1, constant_value = 1, noise_level = 0, alpha = 1e-10, optimizer = "fmin_l_bfgs_b", normalize_y = FALSE, n_restarts_optimizer = 0, random_state = NULL)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_std(X)`, `$score(X, y)`,
`$log_marginal_likelihood()`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`kernel_` (the fitted hyperparameters), `alpha_`, `L_`, `X_train_`,
`y_train_`, `log_marginal_likelihood_value_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
x <- matrix(seq(0, 5, length.out = 12))
gp <- GaussianProcessRegressor$new()$fit(x, sin(x[, 1]))
gp$predict(matrix(c(1.1, 2.3)))
#> [1] 0.8912076 0.7457041
gp$predict_std(matrix(c(1.1, 2.3)))
#> [1] 8.228032e-06 7.643584e-06
```
