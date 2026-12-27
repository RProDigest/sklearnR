# Spectral co-clustering and biclustering

Clusters the rows and columns of a data matrix at the same time,
following `sklearn.cluster.SpectralCoclustering` (Dhillon's method: each
row cluster goes with one column cluster) and
`sklearn.cluster.SpectralBiclustering` (Kluger's method: a checkerboard
of row clusters by column clusters). The matrix is normalised, its
leading singular vectors are found, and k-means groups the rows and
columns of the resulting embedding. Singular vectors come from R's exact
[`svd()`](https://rdrr.io/r/base/svd.html) for both `svd_method` values;
`"arpack"` keeps scikit-learn's ordering of its vectors (ascending, so
the vector it drops is the smallest of those it computed). The final
k-means steps use R's generator, so the labels can be numbered
differently from scikit-learn's, but planted biclusters are recovered as
scikit-learn recovers them.

## Construction

`SpectralCoclustering$new(n_clusters = 3, svd_method = "randomized", n_svd_vecs = NULL, mini_batch = FALSE, init = "k-means++", n_init = 10, random_state = NULL)`

`SpectralBiclustering$new(n_clusters = 3, method = "bistochastic", n_components = 6, n_best = 3, svd_method = "randomized", n_svd_vecs = NULL, mini_batch = FALSE, init = "k-means++", n_init = 10, random_state = NULL)`

- `n_clusters`: biclusters for co-clustering; for biclustering one
  number for both rows and columns, or two numbers (row clusters, column
  clusters).

- `method`: normalisation, `"bistochastic"`, `"scale"` or `"log"`.

- `n_components`, `n_best`: singular vectors computed, and the number of
  those best approximated by a piecewise-constant vector that are kept.

- `svd_method`: `"randomized"` or `"arpack"`, see above; `n_svd_vecs` is
  accepted for compatibility and not needed by the exact decomposition.

- `mini_batch`, `init`, `n_init`, `random_state`: settings of the
  k-means steps
  ([MiniBatchKMeans](https://rprodigest.github.io/sklearnR/reference/kmeans.md)
  when `mini_batch = TRUE`, else
  [KMeans](https://rprodigest.github.io/sklearnR/reference/kmeans.md)).

## Methods

`$fit(X)`, `$get_indices(i)` (row and column numbers, from 1, of
bicluster `i`, counted from 0), `$get_shape(i)`,
`$get_submatrix(i, data)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`rows_` and `columns_` (logical matrices with one row per bicluster),
`biclusters_` (both, as a list), `row_labels_` and `column_labels_`
(from 0), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- matrix(stats::rnorm(40 * 30), 40, 30) + 10
X[1:20, 1:15] <- X[1:20, 1:15] + 8
X[21:40, 16:30] <- X[21:40, 16:30] + 8
co <- SpectralCoclustering$new(n_clusters = 2, random_state = 0)$fit(X)
table(co$row_labels_, rep(1:2, each = 20))
#>    
#>      1  2
#>   0 20  0
#>   1  0 20
co$get_shape(0)
#> [1] 20 15
```
