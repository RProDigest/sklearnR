# K-means clustering

K-means by Lloyd's algorithm with k-means++ seeding, following
`sklearn.cluster.KMeans`, and its variants `MiniBatchKMeans` (updates
from random batches) and `BisectingKMeans` (repeatedly splits the
cluster with the largest inertia in two). Seeding and batches use R's
generator, so clusterings match scikit-learn's up to the numbering of
clusters on well-separated data, and exactly when `init` is a matrix of
starting centres.

## Construction

`KMeans$new(n_clusters = 8, init = "k-means++", n_init = "auto", max_iter = 300, tol = 1e-4, random_state = NULL)`

`MiniBatchKMeans$new(n_clusters = 8, init = "k-means++", max_iter = 100, batch_size = 1024, n_init = "auto", random_state = NULL, tol = 0, max_no_improvement = 10)`

`BisectingKMeans$new(n_clusters = 8, init = "random", n_init = 1, random_state = NULL, max_iter = 300, tol = 1e-4)`

- `init`: `"k-means++"`, `"random"` (rows chosen at random) or a matrix
  with one starting centre per row.

- `n_init`: runs from different seeds, keeping the lowest inertia.
  `"auto"` means 1 for k-means++ or a matrix and 10 for `"random"`.

- `tol`: convergence threshold on the squared shift of the centres,
  relative to the mean feature variance, as in scikit-learn.

## Methods

`$fit(X)`, `$fit_predict(X)`, `$predict(X)`, `$transform(X)` (distances
to each centre), `$fit_transform(X)`, `$score(X)` (minus the inertia),
`$set_params(...)` and `$clone()`.

## Fitted attributes

`cluster_centers_`, `labels_` (from 0), `inertia_`, `n_iter_`,
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
km <- KMeans$new(n_clusters = 3, random_state = 0)$fit(iris[1:4])
table(km$labels_, iris$Species)
#>    
#>     setosa versicolor virginica
#>   0      0          2        36
#>   1     50          0         0
#>   2      0         48        14
```
