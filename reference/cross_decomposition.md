# Canonical PLS, CCA and PLS-SVD

Cross decomposition of two blocks of variables, following
`sklearn.cross_decomposition`. Both `X` and `Y` are centred and, with
`scale = TRUE`, scaled to unit variance.

## Details

- `PLSCanonical` finds pairs of directions of greatest covariance
  between `X` and `Y`, deflating both blocks symmetrically ("canonical"
  mode A), by the NIPALS power method or by the singular value
  decomposition of \\X^T Y\\.

- `CCA` finds directions of greatest correlation (NIPALS mode B).

- `PLSSVD` takes the leading singular vectors of \\X^T Y\\ once, without
  deflation.

Signs follow scikit-learn: each pair of weight vectors is flipped so
that the largest entry of the `X` weights is positive (`svd_flip`), so
results match scikit-learn's directly.
[PLSRegression](https://rprodigest.github.io/sklearnR/reference/PLSRegression.md)
is the regression variant.

## Construction

`PLSCanonical$new(n_components = 2, scale = TRUE, algorithm = "nipals", max_iter = 500, tol = 1e-6)`

`CCA$new(n_components = 2, scale = TRUE, max_iter = 500, tol = 1e-6)`

`PLSSVD$new(n_components = 2, scale = TRUE)`

- `algorithm`: `"nipals"` or `"svd"`.

- `n_components`: at most the smallest of the number of rows, features
  and responses.

## Methods

`$fit(X, Y)` (`Y` a vector or matrix), `$transform(X, Y = NULL)` (the
`X` scores, or with `Y` a list of `x_scores` and `y_scores`),
`$fit_transform(X, Y)`, `$set_params(...)` and `$clone()`.
`PLSCanonical` and `CCA` also have `$inverse_transform(X, Y = NULL)`
(from scores back to the original space; with `Y`, a list of `X` and
`Y`), `$predict(X)` and `$score(X, Y)` (R squared, averaged over
responses).

## Fitted attributes

`x_weights_`, `y_weights_` and, for `PLSCanonical` and `CCA`,
`x_loadings_`, `y_loadings_`, `x_rotations_`, `y_rotations_`, `coef_`
(responses by features), `intercept_` and `n_iter_` (NIPALS only). Also
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
X <- as.matrix(mtcars[c("disp", "hp", "wt")])
Y <- as.matrix(mtcars[c("mpg", "qsec")])
pls <- PLSCanonical$new()$fit(X, Y)
pls$x_weights_
#>           [,1]        [,2]
#> disp 0.5832683  0.06695121
#> hp   0.6260683 -0.67201830
#> wt   0.5175293  0.73750182
cca <- CCA$new(n_components = 1)$fit(X, Y)
head(cca$transform(X, Y)$y_scores)
#>                          [,1]
#> Mazda RX4         -0.04740923
#> Mazda RX4 Wag     -0.08860673
#> Datsun 710        -0.50164493
#> Hornet 4 Drive    -0.33243142
#> Hornet Sportabout  0.28970072
#> Valiant            0.15297530
head(PLSSVD$new()$fit(X, Y)$transform(X))
#>                         [,1]        [,2]
#> Mazda RX4         -0.9837269 -0.12856102
#> Mazda RX4 Wag     -0.8488542  0.06190460
#> Datsun 710        -1.5423522 -0.21779478
#> Hornet 4 Drive    -0.2078267  0.37852237
#> Hornet Sportabout  0.9847444 -0.03090894
#> Valiant           -0.2792014  0.58985701
```
