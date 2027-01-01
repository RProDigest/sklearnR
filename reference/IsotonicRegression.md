# Isotonic regression

A monotone step function fitted by pool adjacent violators, following
`sklearn.isotonic.IsotonicRegression`. Rows with the same `x` are
averaged first. Predictions interpolate linearly between the fitted
points.

## Construction

`IsotonicRegression$new(y_min = NULL, y_max = NULL, increasing = TRUE, out_of_bounds = "nan")`

- `increasing`: `TRUE`, `FALSE` or `"auto"` (the sign of the Spearman
  correlation).

- `out_of_bounds`: `"nan"`, `"clip"` or `"raise"` for `x` outside the
  training range.

## Methods

`$fit(X, y)` (`X` a vector or one-column matrix), `$predict(X)`,
`$transform(X)` (the same values), `$fit_transform(X, y)`,
`$score(X, y)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`X_thresholds_`, `y_thresholds_`, `X_min_`, `X_max_`, `increasing_`.

## Examples

``` r
iso <- IsotonicRegression$new()$fit(1:8, c(1, 3, 2, 4, 3, 5, 7, 6))
iso$predict(c(2.5, 7.5))
#> [1] 2.5 6.5
```
