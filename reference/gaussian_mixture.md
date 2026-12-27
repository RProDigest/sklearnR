# Gaussian mixture models

`GaussianMixture` fits a mixture of Gaussians by
expectation-maximisation, following `sklearn.mixture.GaussianMixture`;
`BayesianGaussianMixture` fits one by variational inference with a
Dirichlet process or Dirichlet distribution prior on the weights and
Gaussian-Wishart priors on the components, following
`sklearn.mixture.BayesianGaussianMixture`, so that surplus components
get weights near zero. Each EM step is scikit-learn's, so from the same
start the fitted weights, means, covariances, precisions, bounds and
iteration counts are scikit-learn's. The random starts (`"kmeans"`,
`"k-means++"`, `"random"`, `"random_from_data"`) use R's generator, so
they give scikit-learn's solution only when EM reaches the same optimum.

## Construction

`GaussianMixture$new(n_components = 1, covariance_type = "full", tol = 1e-3, reg_covar = 1e-6, max_iter = 100, n_init = 1, init_params = "kmeans", weights_init = NULL, means_init = NULL, precisions_init = NULL, random_state = NULL, warm_start = FALSE)`

`BayesianGaussianMixture$new(n_components = 1, covariance_type = "full", tol = 1e-3, reg_covar = 1e-6, max_iter = 100, n_init = 1, init_params = "kmeans", weight_concentration_prior_type = "dirichlet_process", weight_concentration_prior = NULL, mean_precision_prior = NULL, mean_prior = NULL, degrees_of_freedom_prior = NULL, covariance_prior = NULL, random_state = NULL, warm_start = FALSE)`

- `covariance_type`: `"full"` (one matrix per component), `"tied"` (one
  shared matrix), `"diag"` (one variance per component and feature) or
  `"spherical"` (one variance per component).

- `init_params`: how the first responsibilities are set: `"kmeans"`,
  `"k-means++"`, `"random"` or `"random_from_data"`. As an addition to
  scikit-learn, it may also be a matrix with one row per training row
  and one column per component holding starting responsibilities, which
  makes the fit deterministic.

- `weights_init`, `means_init`, `precisions_init`: starting values (the
  precisions as an array of `n_components` matrices for `"full"`, a
  matrix for `"tied"`, a component-by-feature matrix for `"diag"` and a
  vector for `"spherical"`). Given all three, no responsibilities are
  needed and the fit is deterministic.

- `warm_start`: refit from the previous solution, with one start.

- The `*_prior` settings default as in scikit-learn: weight
  concentration `1 / n_components`, mean precision 1, the feature means,
  `n_features` degrees of freedom and the sample covariance of the
  features.

## Methods

`$fit(X)`, `$fit_predict(X)`, `$predict(X)` (the most probable
component, from 0), `$predict_proba(X)`, `$score_samples(X)` (log
density of each row), `$score(X)` (mean log density),
`$sample(n_samples = 1)` (a list of a matrix `X` and its components `y`,
drawn with `random_state`), `$set_params(...)` and `$clone()`.
`GaussianMixture` also has `$aic(X)` and `$bic(X)`.

## Fitted attributes

`weights_`, `means_`, `covariances_`, `precisions_` and
`precisions_cholesky_` (arrays of dimension `n_components` by
`n_features` by `n_features` for `"full"`, laid out as scikit-learn lays
them out), `converged_`, `n_iter_`, `lower_bound_`, `lower_bounds_`,
`n_features_in_` and `feature_names_in_`. `BayesianGaussianMixture` adds
`weight_concentration_` (a list of two vectors for a Dirichlet process),
`mean_precision_`, `degrees_of_freedom_` and the priors used:
`weight_concentration_prior_`, `mean_precision_prior_`, `mean_prior_`,
`degrees_of_freedom_prior_` and `covariance_prior_`.

## Examples

``` r
gm <- GaussianMixture$new(n_components = 3, random_state = 0)$fit(iris[1:4])
table(gm$predict(iris[1:4]), iris$Species)
#>    
#>     setosa versicolor virginica
#>   0      0          5        50
#>   1     50          0         0
#>   2      0         45         0
gm$bic(iris[1:4])
#> [1] 580.8594
bg <- BayesianGaussianMixture$new(n_components = 5, max_iter = 500,
                                 random_state = 0)
round(bg$fit(iris[1:4])$weights_, 3)
#> [1] 0.166 0.007 0.347 0.165 0.316
```
