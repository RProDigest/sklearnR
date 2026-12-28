# Nearest-neighbour graphs as transformers

Follow `sklearn.neighbors.KNeighborsTransformer` and
`RadiusNeighborsTransformer`: `$transform(X)` gives a sparse matrix with
one row per row of `X` and one column per training row, holding the
distance (`mode = "distance"`) or a 1 (`mode = "connectivity"`) for each
neighbour. They let a pipeline compute neighbours once and pass them to
an estimator that takes a precomputed graph.

## Details

As in scikit-learn, each row counts as its own neighbour, so with
`mode = "distance"` the k-neighbours graph holds `n_neighbors + 1`
entries per row (the extra one is the zero distance of a training row to
itself).

The result is a `dgCMatrix` from the 'Matrix' package, which must be
installed. Zero distances are stored, so `Matrix::summary()` lists every
neighbour.

## Construction

`KNeighborsTransformer$new(mode = "distance", n_neighbors = 5, metric = "minkowski", p = 2, n_jobs = NULL)`

`RadiusNeighborsTransformer$new(mode = "distance", radius = 1, metric = "minkowski", p = 2, n_jobs = NULL)`

`metric` is one of the metrics of
[KNeighborsClassifier](https://rprodigest.github.io/sklearnR/reference/neighbors.md).
`n_jobs` is accepted for compatibility; distances are computed in one
process.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`, `$kneighbors()`,
`$radius_neighbors()`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`n_samples_fit_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
if (requireNamespace("Matrix", quietly = TRUE)) {
  g <- KNeighborsTransformer$new(n_neighbors = 2)$fit_transform(iris[1:6, 1:4])
  g
  RadiusNeighborsTransformer$new(radius = 0.3)$fit_transform(iris[1:6, 1:4])
}
#> 6 x 6 sparse Matrix of class "dgCMatrix"
#>                                               
#> [1,] 0.0000000 . .        .        0.1414214 .
#> [2,] .         0 .        .        .         .
#> [3,] .         . 0.000000 0.244949 .         .
#> [4,] .         . 0.244949 0.000000 .         .
#> [5,] 0.1414214 . .        .        0.0000000 .
#> [6,] .         . .        .        .         0
```
