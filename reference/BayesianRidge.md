# Bayesian ridge regression

Ridge regression whose penalty and noise precision are estimated from
the data by evidence maximisation, following
`sklearn.linear_model.BayesianRidge` step for step.

## Construction

`BayesianRidge$new(max_iter = 300, tol = 1e-3, alpha_1 = 1e-6, alpha_2 = 1e-6, lambda_1 = 1e-6, lambda_2 = 1e-6, fit_intercept = TRUE)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_std(X)` (the standard deviation
of the predictive distribution, scikit-learn's `return_std = True`),
`$score(X, y)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `alpha_` (noise precision), `lambda_` (weight
precision), `sigma_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
m <- BayesianRidge$new()$fit(mtcars[-1], mtcars$mpg)
c(m$alpha_, m$lambda_)
#> [1]    0.10657 1214.95667
```
