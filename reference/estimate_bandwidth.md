# Estimate a mean shift bandwidth

The mean, over rows, of the distance to the furthest of the nearest
`quantile` share of rows (the row itself included), as
`sklearn.cluster.estimate_bandwidth()` computes it.

## Usage

``` r
estimate_bandwidth(X, quantile = 0.3)
```

## Arguments

- X:

  Numeric features.

- quantile:

  Share of rows counted as neighbours, in (0, 1\].

## Value

One positive number.

## Examples

``` r
estimate_bandwidth(iris[1:4])
#> [1] 1.202077
```
