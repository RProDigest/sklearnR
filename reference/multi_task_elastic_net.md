# Multi-task lasso and elastic net

Linear models for several responses at once whose coefficients are zero
for a feature in every task or in none, following
`sklearn.linear_model.MultiTaskLasso`, `MultiTaskElasticNet`,
`MultiTaskLassoCV` and `MultiTaskElasticNetCV`. With \\W\\ the matrix of
coefficients (tasks by features) the objective is
\$\$\frac{1}{2n}\|\|Y - XW^\top\|\|\_F^2 + \alpha\rho\sum_j
\|\|W\_{\cdot j}\|\|\_2 + \frac{\alpha(1-\rho)}{2}\|\|W\|\|\_F^2\$\$
with \\\rho\\ = `l1_ratio` (1 for the lasso). It is minimised by block
coordinate descent, one feature (all tasks) at a time, until the duality
gap falls below `tol` times \\\|\|Y - \bar Y\|\|\_F^2\\, as in
scikit-learn.

## Details

The CV versions choose alpha (and `l1_ratio`) as
[LassoCV](https://rprodigest.github.io/sklearnR/reference/elastic_net_cv.md)
does: an automatic grid from the smallest alpha that sets every
coefficient to zero, \\\max_j \|\|x_j^\top (Y - \bar Y)\|\|\_2 /
(n\rho)\\, the mean squared error averaged over tasks and folds, and a
final refit on all the rows. Use a small `tol` when comparing with
scikit-learn. `warm_start`, `selection = "random"` and sample weights
are not supported.

## Construction

`MultiTaskLasso$new(alpha = 1, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4)`

`MultiTaskElasticNet$new(alpha = 1, l1_ratio = 0.5, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4)`

`MultiTaskLassoCV$new(eps = 1e-3, alphas = 100, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4, cv = NULL)`

`MultiTaskElasticNetCV$new(l1_ratio = 0.5, eps = 1e-3, alphas = 100, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4, cv = NULL)`

The CV arguments are those of
[LassoCV](https://rprodigest.github.io/sklearnR/reference/elastic_net_cv.md)
and
[ElasticNetCV](https://rprodigest.github.io/sklearnR/reference/elastic_net_cv.md).

## Methods

`$fit(X, Y)` with `Y` a numeric matrix, one column per task;
`$predict(X)` (a matrix, one column per task), `$score(X, Y)` (R squared
averaged over tasks), `$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_` (tasks by features, as in scikit-learn), `intercept_` (one per
task), `dual_gap_`, `n_iter_`, `n_features_in_`, `feature_names_in_`
and, for the CV versions, `alpha_`, `alphas_`, `mse_path_` and (elastic
net) `l1_ratio_`.

## Examples

``` r
Y <- as.matrix(mtcars[c("mpg", "qsec")])
X <- scale(mtcars[c("wt", "hp", "disp", "drat")])
MultiTaskLasso$new(alpha = 0.5)$fit(X, Y)$coef_
#>             wt        hp disp        drat
#> mpg  -2.990703 -2.024931    0  0.55282385
#> qsec  0.425451 -1.294536    0 -0.05956109
MultiTaskElasticNetCV$new(alphas = 10, cv = 3)$fit(X, Y)$alpha_
#> [1] 0.1014988
```
