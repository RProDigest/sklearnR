# Spectral embedding

Laplacian eigenmaps, following `sklearn.manifold.SpectralEmbedding`: the
rows are placed by the eigenvectors of the normalised graph Laplacian of
an affinity matrix with the smallest eigenvalues (after the trivial
one), scaled by the inverse square root of the degrees. Eigenvectors
come from a full (dense) eigendecomposition, which suits up to a few
thousand rows, and each is signed so that its entry of largest absolute
value is positive, as in scikit-learn.

## Construction

`SpectralEmbedding$new(n_components = 2, affinity = "nearest_neighbors", gamma = NULL, eigen_solver = NULL, n_neighbors = NULL)`

- `affinity`: `"nearest_neighbors"` (a symmetrised graph joining each
  row to its `n_neighbors` nearest rows, itself included; `NULL` takes
  `max(floor(n / 10), 1)`), `"rbf"` (\\\exp(-\gamma\|\|x - x'\|\|^2)\\,
  `gamma = NULL` meaning one over the number of features),
  `"precomputed"` (X is the affinity matrix),
  `"precomputed_nearest_neighbors"` (X is a distance matrix, turned into
  a nearest-neighbour graph) or a function of X returning an affinity
  matrix.

- `eigen_solver`: `NULL`, `"arpack"` or `"lobpcg"`; every value uses a
  dense eigendecomposition, which gives scikit-learn's ARPACK result
  (`"amg"` is not available).

## Methods

`$fit(X)`, `$fit_transform(X)`, `$set_params(...)` and `$clone()`. As in
scikit-learn there is no `$transform()` for new rows.

## Fitted attributes

`embedding_`, `affinity_matrix_`, `n_neighbors_` (nearest-neighbour
affinity), `gamma_` (rbf affinity), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
se <- SpectralEmbedding$new(n_neighbors = 6)
head(se$fit_transform(scale(mtcars)))
#>          spectral1    spectral2
#> [1,] -0.0462192827 -0.024593959
#> [2,] -0.0513046556 -0.009344186
#> [3,] -0.0923498122 -0.067936932
#> [4,] -0.0213967744  0.156751483
#> [5,]  0.0972448838 -0.003049759
#> [6,] -0.0008765366  0.141432642
```
