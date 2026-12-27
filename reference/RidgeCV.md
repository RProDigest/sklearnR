# Ridge regression with built-in cross-validation

Chooses the penalty of
[Ridge](https://rprodigest.github.io/sklearnR/reference/ridge.md) by
efficient leave-one-out cross-validation, following
`sklearn.linear_model.RidgeCV` with its default `cv = NULL`.

## Construction

`RidgeCV$new(alphas = c(0.1, 1, 10), fit_intercept = TRUE)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`alpha_`, `best_score_` (negative mean squared leave-one-out error),
`coef_`, `intercept_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
RidgeCV$new(alphas = 10^(-2:3))$fit(mtcars[-1], mtcars$mpg)$alpha_
#> [1] 10
```
