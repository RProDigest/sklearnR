# LARS lasso with an information criterion

The lasso path fitted by LARS, with the point on the path chosen by the
Akaike or Bayes information criterion, following
`sklearn.linear_model.LassoLarsIC`. The criterion at each step is
\\n\log(2\pi\sigma^2) + RSS/\sigma^2 + k\\df\\, where \\df\\ counts the
non-zero coefficients, \\k\\ is 2 (AIC) or \\\log n\\ (BIC) and
\\\sigma^2\\ is `noise_variance`, estimated from an ordinary least
squares fit when not given (non-negative least squares when
`positive = TRUE`).

## Construction

`LassoLarsIC$new(criterion = "aic", fit_intercept = TRUE, max_iter = 500, eps = .Machine$double.eps, positive = FALSE, noise_variance = NULL)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `alpha_`, `alphas_`, `criterion_` (one value per
step of the path), `noise_variance_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
m <- LassoLarsIC$new(criterion = "bic")$fit(mtcars[-1], mtcars$mpg)
m$alpha_
#> [1] 0.3024638
```
