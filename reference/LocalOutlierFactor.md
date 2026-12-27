# Local outlier factor

`sklearn.neighbors.LocalOutlierFactor`: compares the local density of
each row, measured by reachability distances to its `n_neighbors`
nearest neighbours, with the densities of those neighbours. Distances
are computed exactly by brute force; ties in distance go to the earlier
training row. Outliers get -1 and inliers 1.

## Details

With `novelty = FALSE` (outlier detection) the model scores its own
training rows: use `$fit_predict()` and `negative_outlier_factor_`. With
`novelty = TRUE` (novelty detection) it scores new rows through
`$predict()`, `$decision_function()` and `$score_samples()`; as in
scikit-learn, each mode refuses the other mode's methods.

## Construction

`LocalOutlierFactor$new(n_neighbors = 20, algorithm = "auto", leaf_size = 30, metric = "minkowski", p = 2, metric_params = NULL, contamination = "auto", novelty = FALSE, n_jobs = NULL)`

- `metric`: `"minkowski"` (with power `p`), `"euclidean"`,
  `"manhattan"`, `"chebyshev"`, `"cosine"` or `"sqeuclidean"`.

- `contamination`: `"auto"` (offset -1.5) or the expected share of
  outliers in (0, 0.5\].

- `algorithm`, `leaf_size` and `n_jobs` are accepted for compatibility;
  `metric_params` must be `NULL`.

## Methods

`$fit(X)`, `$fit_predict(X)` (outlier detection), `$predict(X)`,
`$decision_function(X)` and `$score_samples(X)` (novelty detection),
`$kneighbors(X = NULL, n_neighbors = NULL)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`negative_outlier_factor_` (minus the LOF of each training row; lower is
more abnormal), `offset_`, `n_neighbors_`, `n_samples_fit_`, `fit_X_`,
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- rbind(as.matrix(iris[1:50, 1:2]), c(7, 2))
lof <- LocalOutlierFactor$new(n_neighbors = 10)
tail(lof$fit_predict(X))
#> [1]  1  1  1  1  1 -1
tail(lof$negative_outlier_factor_)
#> [1] -0.9970319 -1.2330320 -1.0745204 -1.0981197 -0.9486788 -7.5941084
novel <- LocalOutlierFactor$new(novelty = TRUE)$fit(iris[1:50, 1:2])
novel$predict(data.frame(Sepal.Length = c(5, 7), Sepal.Width = c(3.4, 2)))
#> [1]  1 -1
```
