# Isomap embedding

Non-linear dimensionality reduction by isometric mapping, following
`sklearn.manifold.Isomap`: a neighbour graph is built, geodesic
distances are the shortest paths through it, and kernel PCA of
\\-\frac12 D^2\\ gives the embedding. Distances are computed by brute
force, shortest paths by the Floyd-Warshall algorithm, and the kernel is
decomposed with a full (dense) eigendecomposition, which suits up to a
few thousand rows. When the neighbour graph falls apart, the closest
pair of rows between every two pieces is joined with a warning, as in
scikit-learn.

## Construction

`Isomap$new(n_neighbors = 5, radius = NULL, n_components = 2, eigen_solver = "auto", path_method = "auto", metric = "minkowski", p = 2)`

- `n_neighbors` or `radius` (give exactly one; set the other to `NULL`):
  each row is joined to its `n_neighbors` nearest rows, or to every row
  within `radius`.

- `eigen_solver`: `"auto"`, `"dense"` or `"arpack"`. Every value uses a
  dense eigendecomposition; scikit-learn's `"arpack"` (chosen by
  `"auto"` above 200 rows) converges to the same components.

- `path_method`: `"auto"`, `"FW"` or `"D"`; every value gives the exact
  shortest paths (computed by Floyd-Warshall).

- `metric`: `"minkowski"` (with power `p`), `"euclidean"`,
  `"manhattan"`, `"chebyshev"`, `"cosine"`, `"sqeuclidean"` or
  `"precomputed"` (X is a square distance matrix, and `$transform()`
  takes distances from new rows to the training rows).

## Methods

`$fit(X)`, `$transform(X)` (places new rows by linking them into the
geodesic graph of the training rows), `$fit_transform(X)`,
`$reconstruction_error()`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`embedding_`, `dist_matrix_` (geodesic distances between training rows),
`kernel_pca_` (a list with `eigenvalues_` and `eigenvectors_` of the
centred kernel, as scikit-learn's KernelPCA stores them, and the
centring terms `K_fit_rows_` and `K_fit_all_`), `nbrs_` (a fitted
[NearestNeighbors](https://rprodigest.github.io/sklearnR/reference/neighbors.md)
on the training rows; `NULL` for a precomputed metric), `n_features_in_`
and `feature_names_in_`.

## Examples

``` r
cars <- scale(mtcars)
iso <- Isomap$new(n_neighbors = 6)$fit(cars[-(1:3), ])
head(iso$embedding_)
#>         isomap1    isomap2
#> [1,]  0.3328148 -2.6720909
#> [2,] -3.6621087 -0.8173007
#> [3,] -0.1580278 -2.7238993
#> [4,] -4.8831024  1.2615007
#> [5,]  2.7744060 -2.2199480
#> [6,]  3.0529886 -2.6898244
iso$reconstruction_error()
#> [1] 3.075833
iso$transform(cars[1:3, ])
#>       isomap1   isomap2
#> [1,] 4.624907  3.631585
#> [2,] 4.654768  3.262793
#> [3,] 5.135352 -1.139000
```
