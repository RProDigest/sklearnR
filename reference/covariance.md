# Covariance estimators

Estimators of a covariance matrix and its inverse (the precision
matrix), following `sklearn.covariance`. Each one stores `location_`,
`covariance_` and `precision_`, and has scikit-learn's `$mahalanobis()`,
`$score()` and `$error_norm()`.

## Details

- `EmpiricalCovariance` is the maximum likelihood estimate.

- `ShrunkCovariance` shrinks it towards a multiple of the identity by a
  fixed `shrinkage`; `LedoitWolf` and `OAS` choose the shrinkage from
  the data.

- `GraphicalLasso` estimates a sparse precision matrix with an L1
  penalty `alpha`, by the same cyclic coordinate descent (with gap safe
  screening) that scikit-learn's `mode = "cd"` runs. `mode = "lars"` is
  not provided. `covariance = "precomputed"` takes a covariance matrix
  in place of `X`.

- `GraphicalLassoCV` chooses `alpha` by cross-validated log-likelihood
  over a grid that it refines `n_refinements` times, warm-starting along
  the path exactly as scikit-learn does.

- `MinCovDet` is the robust minimum covariance determinant estimate,
  found by the FastMCD algorithm and then corrected and reweighted.

FastMCD starts from random subsets. With a whole-number `random_state`
the subsets are drawn from NumPy's legacy `RandomState(random_state)`
stream, so `MinCovDet` and
[EllipticEnvelope](https://rprodigest.github.io/sklearnR/reference/EllipticEnvelope.md)
reproduce scikit-learn's fit for the same seed; with `NULL` they come
from R's generator.

## Construction

`EmpiricalCovariance$new(store_precision = TRUE, assume_centered = FALSE)`

`ShrunkCovariance$new(store_precision = TRUE, assume_centered = FALSE, shrinkage = 0.1)`

`LedoitWolf$new(store_precision = TRUE, assume_centered = FALSE, block_size = 1000)`

`OAS$new(store_precision = TRUE, assume_centered = FALSE)`

`GraphicalLasso$new(alpha = 0.01, mode = "cd", covariance = NULL, tol = 1e-4, enet_tol = 1e-4, max_iter = 100, verbose = FALSE, eps = .Machine$double.eps, assume_centered = FALSE)`

`GraphicalLassoCV$new(alphas = 4, n_refinements = 4, cv = NULL, tol = 1e-4, enet_tol = 1e-4, max_iter = 100, mode = "cd", n_jobs = NULL, verbose = FALSE, eps = .Machine$double.eps, assume_centered = FALSE)`

`MinCovDet$new(store_precision = TRUE, assume_centered = FALSE, support_fraction = NULL, random_state = NULL)`

- `alphas`: the number of grid points, or a vector of penalties to try
  (then no refinement is done).

- `cv`: `NULL` (five unshuffled folds), a number of folds or a splitter
  such as
  [KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md).

- `support_fraction`: share of rows in the raw MCD support; `NULL` uses
  `(n + p + 1) / 2` rows.

- `block_size`, `n_jobs` and `verbose` are accepted for compatibility
  and do not change the result.

## Methods

`$fit(X)`, `$mahalanobis(X)` (squared distances), `$score(X_test)`
(Gaussian log-likelihood of `X_test` under the fitted model),
`$error_norm(comp_cov, norm = "frobenius", scaling = TRUE, squared = TRUE)`
(`norm` may also be `"spectral"`), `$get_precision()`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`location_`, `covariance_`, `precision_` (`NULL` when
`store_precision = FALSE`), `n_features_in_` and `feature_names_in_`;
`shrinkage_` (`LedoitWolf`, `OAS`); `costs_` (one row of objective and
dual gap per iteration) and `n_iter_` (graphical lasso); `alpha_` and
`cv_results_` (a data frame of `alphas`, `split0_test_score`, ...,
`mean_test_score` and `std_test_score`) for `GraphicalLassoCV`;
`raw_location_`, `raw_covariance_`, `raw_support_`, `support_` (logical
vectors) and `dist_` for `MinCovDet`.

## Examples

``` r
X <- scale(mtcars[c("mpg", "disp", "hp", "wt")])
lw <- LedoitWolf$new()$fit(X)
lw$shrinkage_
#> [1] 0.07308647
head(lw$mahalanobis(X))
#> [1] 1.0571383 0.7102254 1.6629230 1.2603847 2.7760032 1.6514632
GraphicalLasso$new(alpha = 0.2)$fit(X)$precision_
#>            mpg       disp         hp         wt
#> mpg  2.2757135  0.5273206  0.5755906  0.8732897
#> disp 0.5273206  2.4322277 -0.6471498 -1.0031511
#> hp   0.5755906 -0.6471498  1.7384471  0.0000000
#> wt   0.8732897 -1.0031511  0.0000000  2.2933598
mcd <- MinCovDet$new(random_state = 0)$fit(X)
mcd$location_
#>         mpg        disp          hp          wt 
#> -0.05877956 -0.10440692 -0.29576372  0.02390126 
```
