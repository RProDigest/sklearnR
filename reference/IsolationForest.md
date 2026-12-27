# Isolation forest

`sklearn.ensemble.IsolationForest`: an ensemble of random isolation
trees. Each tree splits a subsample of rows on random features at random
thresholds until every row is alone or the depth reaches
`ceiling(log2(max_samples))`; rows that are isolated in few splits are
anomalies. The score of a row is `-2^(-E[h] / c(max_samples))`, where
`h` is its path length (plus `c(n)` for a leaf holding `n` rows) and
`c(n)` is the average path length of an unsuccessful binary search, as
in scikit-learn. `$predict()` gives 1 for inliers and -1 for outliers.

## Details

Trees are grown with R's generator, so scores agree with scikit-learn's
statistically (their ranking of rows), not tree by tree. `warm_start`,
`n_jobs`, `verbose` and sample weights are not provided.

## Construction

`IsolationForest$new(n_estimators = 100, max_samples = "auto", contamination = "auto", max_features = 1, bootstrap = FALSE, random_state = NULL)`

- `max_samples`: `"auto"` (256 rows or all of them, whichever is fewer),
  a whole number of rows or a fraction of the rows.

- `contamination`: `"auto"` (offset -0.5, as in the original paper) or
  the expected share of outliers in (0, 0.5\], which sets `offset_` to
  that quantile of the training scores.

- `max_features`: a whole number of features, or a fraction of them,
  drawn without replacement for each tree.

## Methods

`$fit(X)`, `$predict(X)`, `$fit_predict(X)`, `$decision_function(X)`
(`score_samples` minus `offset_`; negative for outliers),
`$score_samples(X)` (the opposite of the anomaly score: lower is more
abnormal), `$set_params(...)` and `$clone()`.

## Fitted attributes

`estimators_` (the trees), `estimators_features_` and
`estimators_samples_` (1-based columns and rows used by each tree),
`max_samples_`, `offset_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- rbind(as.matrix(iris[1:50, 1:2]), c(7, 2), c(3, 5))
forest <- IsolationForest$new(n_estimators = 50, random_state = 1)$fit(X)
tail(forest$score_samples(X))
#> [1] -0.4105928 -0.4063088 -0.4432920 -0.3919689 -0.7946508 -0.8152069
tail(forest$predict(X))
#> [1]  1  1  1  1 -1 -1
```
