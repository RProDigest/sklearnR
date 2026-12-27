# Ordering points to identify the clustering structure (OPTICS)

OPTICS orders the rows so that rows in the same dense region follow each
other, and records the reachability distance at which each row is
reached, following `sklearn.cluster.OPTICS`. Clusters are then read from
the reachability plot, either by scikit-learn's steepness (`"xi"`)
method or as DBSCAN would find them at one `eps`. Neighbours are found
by brute force, with distances rounded to 15 decimals as scikit-learn
rounds them, so the ordering, distances, predecessors, cluster hierarchy
and labels are scikit-learn's.

## Construction

`OPTICS$new(min_samples = 5, max_eps = Inf, metric = "minkowski", p = 2, cluster_method = "xi", eps = NULL, xi = 0.05, predecessor_correction = TRUE, min_cluster_size = NULL)`

- `min_samples`: rows in a neighbourhood (the row itself included) for a
  row to be a core row; a number in (0, 1) is a share of the rows (at
  least 2).

- `max_eps`: the largest neighbourhood radius considered.

- `metric`: `"minkowski"` (with `p`), `"euclidean"`, `"manhattan"`,
  `"chebyshev"`, `"cosine"` or `"precomputed"` (X is a distance matrix).

- `cluster_method`: `"xi"` or `"dbscan"`; `eps` (default `max_eps`) is
  the DBSCAN radius.

- `xi`, `predecessor_correction`, `min_cluster_size` (rows, or a share
  of the rows; default `min_samples`): settings of the `"xi"` method.

## Methods

`$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`labels_` (from 0, -1 for noise), `reachability_` and `core_distances_`
(by row, `Inf` where undefined), `ordering_` (row numbers from 1 in
cluster order), `predecessor_` (the row each row was reached from, from
1, `NA` for none; scikit-learn counts from 0 and uses -1),
`cluster_hierarchy_` (with `"xi"`: one row per cluster giving its first
and last position in `ordering_`, from 1), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
op <- OPTICS$new(min_samples = 10)$fit(iris[1:4])
table(op$labels_, iris$Species)
#>     
#>      setosa versicolor virginica
#>   -1     33         32        50
#>   0      17          0         0
#>   1       0         18         0
```
