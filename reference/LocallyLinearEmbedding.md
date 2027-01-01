# Locally linear embedding

Embeds rows so that each stays the same combination of its neighbours,
following `sklearn.manifold.LocallyLinearEmbedding`. Four methods are
available: `"standard"` LLE, Hessian eigenmapping (`"hessian"`),
modified LLE with several weight vectors per neighbourhood
(`"modified"`) and local tangent space alignment (`"ltsa"`). Neighbours
are found by brute-force Euclidean distance, and the embedding is the
bottom of the spectrum of the alignment matrix, computed by a full
(dense) eigendecomposition, which suits up to a few thousand rows. As in
scikit-learn, the sign of each embedding coordinate is arbitrary.

## Construction

`LocallyLinearEmbedding$new(n_neighbors = 5, n_components = 2, reg = 0.001, eigen_solver = "auto", method = "standard", hessian_tol = 1e-4, modified_tol = 1e-12)`

- `reg`: regularisation of the local Gram matrices, relative to their
  trace.

- `eigen_solver`: `"auto"`, `"dense"` or `"arpack"`. Every value uses a
  dense eigendecomposition; scikit-learn's `"arpack"` (chosen by
  `"auto"` above 200 rows) finds the same null space up to its
  tolerance.

- `hessian_tol`, `modified_tol`: tolerances of the Hessian and modified
  methods. Hessian eigenmapping needs `n_neighbors` greater than
  `n_components * (n_components + 3) / 2`.

## Methods

`$fit(X)`, `$transform(X)` (rebuilds new rows from their training
neighbours with barycentre weights, as scikit-learn does for every
method), `$fit_transform(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`embedding_`, `reconstruction_error_` (sum of the eigenvalues kept),
`nbrs_` (a fitted
[NearestNeighbors](https://rprodigest.github.io/sklearnR/reference/neighbors.md)),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
lle <- LocallyLinearEmbedding$new(n_neighbors = 12)$fit(scale(mtcars))
head(lle$embedding_)
#>            lle1        lle2
#> [1,] -0.1285058 -0.08158555
#> [2,] -0.1086401 -0.06639819
#> [3,] -0.1347309  0.13851046
#> [4,]  0.1256321  0.17966422
#> [5,]  0.1647779  0.01414174
#> [6,]  0.1567406  0.20600672
lle$reconstruction_error_
#> [1] 4.132094e-05
ltsa <- LocallyLinearEmbedding$new(n_neighbors = 12, method = "ltsa")
head(ltsa$fit_transform(scale(mtcars)))
#>              lle1        lle2
#> [1,] -0.067862180 -0.19206458
#> [2,] -0.062963561 -0.17217722
#> [3,] -0.193719009  0.02368011
#> [4,] -0.008608957  0.25040842
#> [5,]  0.116422376  0.07930481
#> [6,]  0.008800982  0.28868485
```
