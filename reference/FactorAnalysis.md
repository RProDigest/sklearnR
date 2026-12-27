# Factor analysis

Maximum-likelihood factor analysis by the SVD-based EM of Barber (2012),
following `sklearn.decomposition.FactorAnalysis`, with optional varimax
or quartimax rotation of the loadings.

## Details

`svd_method = "lapack"` is deterministic and matches scikit-learn up to
the sign of each factor, which LAPACK chooses. `"randomized"`
(scikit-learn's default) draws its test matrix from R's generator; when
the number of features is at most `n_components + 10` its range finder
is exact and the fit agrees with `"lapack"` to rounding.

## Construction

`FactorAnalysis$new(n_components = NULL, tol = 0.01, max_iter = 1000, noise_variance_init = NULL, svd_method = "randomized", iterated_power = 3, rotation = NULL, random_state = 0)`

- `rotation`: `NULL`, `"varimax"` or `"quartimax"`.

- `noise_variance_init`: starting noise variance of each feature
  (default all ones).

## Methods

`$fit(X)`, `$transform(X)` (posterior means of the factors),
`$fit_transform(X)`, `$get_covariance()`, `$get_precision()`,
`$score_samples(X)` (log-likelihood of each row), `$score(X)` (their
mean), `$set_params(...)` and `$clone()`.

## Fitted attributes

`components_` (one row per factor), `noise_variance_`, `loglike_`,
`n_iter_`, `mean_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
fa <- FactorAnalysis$new(n_components = 2, rotation = "varimax",
                         svd_method = "lapack")$fit(scale(mtcars))
round(fa$components_, 2)
#>      mpg   cyl  disp    hp  drat    wt  qsec    vs   am gear carb
#> F1 -0.61  0.73  0.62  0.86 -0.24  0.44 -0.88 -0.80 0.06 0.11 0.78
#> F2  0.66 -0.60 -0.71 -0.31  0.79 -0.78 -0.18  0.27 0.89 0.85 0.05
fa$score(scale(mtcars))
#> [1] -9.098386
```
