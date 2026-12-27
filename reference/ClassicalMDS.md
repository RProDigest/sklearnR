# Classical multidimensional scaling

Torgerson's classical scaling, following
`sklearn.manifold.ClassicalMDS`: the doubly centred matrix of squared
dissimilarities is decomposed and the rows are placed by its leading
eigenvectors, each scaled by the square root of its eigenvalue and
signed so that its entry of largest absolute value is positive. With
Euclidean distances the result equals
[PCA](https://rprodigest.github.io/sklearnR/reference/PCA.md) scores up
to sign.

## Construction

`ClassicalMDS$new(n_components = 2, metric = "euclidean")`

- `metric`: `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`,
  `"sqeuclidean"`, `"minkowski"` (power 2) or `"precomputed"` (X is a
  symmetric dissimilarity matrix).

## Methods

`$fit(X)`, `$fit_transform(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`embedding_`, `eigenvalues_`, `dissimilarity_matrix_`, `n_features_in_`
and `feature_names_in_`.

## Examples

``` r
cmds <- ClassicalMDS$new(metric = "precomputed")$fit(as.matrix(eurodist))
head(cmds$embedding_)
#>            mds1       mds2
#> [1,] 2290.27468 -1798.8029
#> [2,] -825.38279  -546.8115
#> [3,]   59.18334   367.0814
#> [4,]  -82.84597   429.9147
#> [5,] -352.49943   290.9084
#> [6,]  293.68963   405.3119
```
