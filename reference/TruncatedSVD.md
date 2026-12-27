# Truncated singular value decomposition

Linear dimensionality reduction by a truncated SVD of the uncentred data
(latent semantic analysis), following
`sklearn.decomposition.TruncatedSVD`. `algorithm = "arpack"` computes
the exact leading singular triplets and matches scikit-learn;
`"randomized"` (the default) uses Halko's randomised SVD with R's
generator, so it agrees with scikit-learn to the accuracy of the method
rather than digit for digit. Components are signed as scikit-learn signs
them.

## Construction

`TruncatedSVD$new(n_components = 2, algorithm = "randomized", n_iter = 5, n_oversamples = 10, power_iteration_normalizer = "auto", random_state = NULL, tol = 0)`

`power_iteration_normalizer` may be `"auto"`, `"QR"`, `"LU"` (treated as
`"QR"`, which spans the same range) or `"none"`. `tol` is accepted for
`"arpack"`, whose exact solution needs none.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`components_`, `explained_variance_`, `explained_variance_ratio_`,
`singular_values_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
svd <- TruncatedSVD$new(n_components = 2, algorithm = "arpack")
head(svd$fit_transform(mtcars), 3)
#>          [,1]     [,2]
#> [1,] 195.4586 12.82442
#> [2,] 195.4900 12.85837
#> [3,] 142.4803 25.93604
svd$explained_variance_ratio_
#> [1] 0.90829936 0.08086004
```
