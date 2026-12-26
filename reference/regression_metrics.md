# Regression metrics

Regression metrics

## Usage

``` r
mean_squared_error(y_true, y_pred)

r2_score(y_true, y_pred)
```

## Arguments

- y_true:

  Observed values.

- y_pred:

  Predicted values.

## Value

A single number. `r2_score()` is `NA` for a single observation. For a
constant `y_true` it is 1 if every prediction is exact and 0 otherwise.

## Examples

``` r
mean_squared_error(c(3, 5, 7), c(2.5, 5, 8))
#> [1] 0.4166667
r2_score(c(3, 5, 7), c(2.5, 5, 8))
#> [1] 0.84375
```
