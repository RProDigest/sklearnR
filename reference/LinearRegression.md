# Ordinary least squares

Least squares by singular value decomposition, following
`sklearn.linear_model.LinearRegression`. When columns are collinear, or
there are more columns than rows, the minimum-norm solution is returned.

## Construction

`LinearRegression$new(fit_intercept = TRUE)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)` (R squared),
`$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_`, `intercept_`, `rank_`, `singular_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
model <- LinearRegression$new()$fit(mtcars[c("wt", "hp")], mtcars$mpg)
model$coef_
#>          wt          hp 
#> -3.87783074 -0.03177295 
model$intercept_
#> [1] 37.22727
model$score(mtcars[c("wt", "hp")], mtcars$mpg)
#> [1] 0.8267855
```
