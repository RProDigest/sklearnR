# Spectral clustering

Clusters the rows of a spectral embedding of an affinity graph,
following `sklearn.cluster.SpectralClustering` with
`assign_labels = "kmeans"`: the eigenvectors of the normalised graph
Laplacian with the smallest eigenvalues, scaled by the inverse square
root of the degrees, are clustered by
[KMeans](https://rprodigest.github.io/sklearnR/reference/kmeans.md) with
10 starts. Eigenvectors come from a full eigendecomposition, which suits
up to a few thousand rows.

## Construction

`SpectralClustering$new(n_clusters = 8, affinity = "rbf", gamma = 1, n_neighbors = 10, n_init = 10, random_state = NULL)`

- `affinity`: `"rbf"` (\\\exp(-\gamma\|\|x - x'\|\|^2)\\),
  `"nearest_neighbors"` (a symmetrised k-nearest-neighbour graph) or
  `"precomputed"` (X is the affinity matrix).

## Methods

`$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`labels_`, `affinity_matrix_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
sc <- SpectralClustering$new(n_clusters = 3, random_state = 0)
table(sc$fit_predict(iris[1:4]), iris$Species)
#>    
#>     setosa versicolor virginica
#>   0      0          0        35
#>   1      0         50        15
#>   2     50          0         0
```
