# Generalised linear models

Poisson, gamma and Tweedie regression with an L2 penalty, following
`sklearn.linear_model.PoissonRegressor`, `GammaRegressor` and
`TweedieRegressor`. They minimise half the mean unit deviance plus
\\\frac{\alpha}{2}\|\|w\|\|^2\\, by Newton's method.

## Construction

`PoissonRegressor$new(alpha = 1, fit_intercept = TRUE, max_iter = 100, tol = 1e-8)`

`GammaRegressor$new(alpha = 1, fit_intercept = TRUE, max_iter = 100, tol = 1e-8)`

`TweedieRegressor$new(power = 0, alpha = 1, fit_intercept = TRUE, link = "auto", max_iter = 100, tol = 1e-8)`

- `power`: 0 is normal, 1 Poisson, 2 gamma, 3 inverse Gaussian; values
  between 1 and 2 give compound Poisson-gamma models.

- `link`: `"log"`, `"identity"` or `"auto"` (identity for `power` 0, log
  otherwise).

## Methods

`$fit(X, y)`, `$predict(X)` (the mean), `$score(X, y)` (the share of
deviance explained, D squared, as in scikit-learn), `$set_params(...)`
and `$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
counts <- PoissonRegressor$new(alpha = 0.1)
low <- (warpbreaks["tension"] == "L") * 1
counts$fit(low, warpbreaks$breaks)$coef_
#>   tension 
#> 0.4091235 
```
