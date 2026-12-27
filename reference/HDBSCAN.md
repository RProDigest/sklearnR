# Hierarchical density-based clustering (HDBSCAN)

HDBSCAN as in `sklearn.cluster.HDBSCAN`: mutual reachability distances
(the larger of two rows' core distances and their own distance) give a
minimum spanning tree, hence a single-linkage tree; the tree is
condensed to clusters of at least `min_cluster_size` rows, and the most
stable clusters (`"eom"`) or the leaves (`"leaf"`) are kept. Rows in no
kept cluster are noise (-1). The spanning tree is built by Prim's
algorithm for the metrics scikit-learn handles with a neighbour tree,
and from the full mutual reachability matrix otherwise (or with
`algorithm = "brute"`), as scikit-learn does, so `alpha` acts in the
same way. Labels and probabilities are scikit-learn's. Where several
tree edges have exactly the same weight, they are merged in row order;
scikit-learn's sort can order such ties differently on different
processors, which on rare data changes the clusters.

## Details

Rows with missing or infinite values are left out of the clustering and
labelled -3 (missing) or -2 (infinite), with probability `NaN` or 0, as
in scikit-learn.

## Construction

`HDBSCAN$new(min_cluster_size = 5, min_samples = NULL, cluster_selection_epsilon = 0, max_cluster_size = NULL, metric = "euclidean", metric_params = NULL, alpha = 1, algorithm = "auto", cluster_selection_method = "eom", allow_single_cluster = FALSE, store_centers = NULL)`

- `min_samples`: neighbours (the row itself included) that define a
  row's core distance; default `min_cluster_size`.

- `cluster_selection_epsilon`: clusters closer than this are merged.

- `max_cluster_size`: with `"eom"`, clusters larger than this are split.

- `metric`: `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"minkowski"`
  (give `metric_params = list(p = ...)`), `"cosine"` or `"precomputed"`.

- `alpha`: distances are divided by `alpha`.

- `algorithm`: `"auto"`, `"kd_tree"` and `"ball_tree"` use Prim's
  algorithm (neighbour trees are not needed in R); `"brute"` uses the
  mutual reachability matrix.

- `store_centers`: `"centroid"`, `"medoid"` or `"both"` to keep
  probability-weighted cluster centres.

## Methods

`$fit(X)`, `$fit_predict(X)`,
`$dbscan_clustering(cut_distance, min_cluster_size = 5)` (DBSCAN labels
at one cut of the single-linkage tree), `$set_params(...)` and
`$clone()`.

## Fitted attributes

`labels_` (from 0), `probabilities_`, `centroids_` and `medoids_` (with
`store_centers`), `single_linkage_tree_` (one row per merge: the two
nodes joined, numbered from 0 with merges numbered from the row count
up, their distance and the merged size), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
hd <- HDBSCAN$new(min_cluster_size = 10)$fit(iris[1:4])
table(hd$labels_, iris$Species)
#>    
#>     setosa versicolor virginica
#>   0     50          0         0
#>   1      0         50        50
```
