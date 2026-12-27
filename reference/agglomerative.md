# Hierarchical clustering

Agglomerative clustering of rows, and feature agglomeration of columns,
following `sklearn.cluster.AgglomerativeClustering` and
`FeatureAgglomeration`. The merge tree comes from
[`stats::hclust()`](https://rdrr.io/r/stats/hclust.html) (`"ward"` is
Ward's minimum variance method, `"ward.D2"` in R), so the clusters are
scikit-learn's; only the numbers given to them can differ.

## Construction

`AgglomerativeClustering$new(n_clusters = 2, metric = "euclidean", linkage = "ward", distance_threshold = NULL)`

`FeatureAgglomeration$new(n_clusters = 2, metric = "euclidean", linkage = "ward", pooling_func = mean, distance_threshold = NULL)`

- `linkage`: `"ward"`, `"complete"`, `"average"` or `"single"`. Ward
  needs Euclidean distances.

- `metric`: `"euclidean"`, `"manhattan"`, `"cosine"` or the other
  metrics of
  [NearestNeighbors](https://rprodigest.github.io/sklearnR/reference/neighbors.md).

- `distance_threshold`: cut the tree at this merge height instead of at
  a number of clusters; set `n_clusters = NULL` with it.

## Methods

`$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`;
`FeatureAgglomeration` has `$transform(X)` (pooled features) and
`$fit_transform(X)` instead of `$fit_predict()`.

## Fitted attributes

`labels_`, `n_clusters_`, `n_leaves_`, `hclust_` (the
[`stats::hclust()`](https://rdrr.io/r/stats/hclust.html) tree),
`distances_` (merge heights), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
hc <- AgglomerativeClustering$new(n_clusters = 3)$fit(iris[1:4])
table(hc$labels_, iris$Species)
#>    
#>     setosa versicolor virginica
#>   0     50          0         0
#>   1      0         49        15
#>   2      0          1        35
```
