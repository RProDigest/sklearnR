# Balanced iterative reducing and clustering using hierarchies (Birch)

Birch as in `sklearn.cluster.Birch`: rows are read one at a time into a
tree of clustering features (count, linear sum and squared sum of the
rows a subcluster holds); a row joins its nearest leaf subcluster if the
merged radius stays within `threshold`, and nodes with more than
`branching_factor` subclusters split in two. The leaf subcluster centres
are then grouped by a final clustering. The tree, the centres and the
labels are scikit-learn's, since rows are read in the same order.

## Construction

`Birch$new(threshold = 0.5, branching_factor = 50, n_clusters = 3, compute_labels = TRUE)`

- `n_clusters`: the final clustering of the subcluster centres. A whole
  number runs Ward agglomerative clustering (labels numbered as
  scikit-learn numbers them); `NULL` keeps every subcluster as its own
  cluster; a clusterer of this package (such as `KMeans$new(3)`) is
  fitted to the centres (a copy is fitted, so the one given stays
  unfitted).

- `compute_labels`: whether to label the training rows.

## Methods

`$fit(X)`, `$fit_predict(X)`, `$partial_fit(X = NULL)` (add rows to the
tree; with no rows, only redo the final clustering, for instance after
`$set_params(n_clusters = ...)`), `$predict(X)` (the label of the
nearest subcluster centre), `$transform(X)` (distances to the subcluster
centres), `$fit_transform(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`subcluster_centers_`, `subcluster_labels_` (from 0), `labels_` (from
0), `root_` and `dummy_leaf_` (the CF tree, as environments),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
bi <- Birch$new(n_clusters = 3)$fit(iris[1:4])
table(bi$labels_, iris$Species)
#>    
#>     setosa versicolor virginica
#>   0      0         27        49
#>   1      0         23         1
#>   2     50          0         0
nrow(bi$subcluster_centers_)
#> [1] 13
```
