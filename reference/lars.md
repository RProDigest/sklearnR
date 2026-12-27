# Least angle regression and LARS lasso

Linear models fitted by least angle regression, following
`sklearn.linear_model.Lars` and `LassoLars` step for step (see
[`lars_path()`](https://rprodigest.github.io/sklearnR/reference/lars_path.md)).
`Lars` adds one feature per step and stops after `n_nonzero_coefs`
steps. `LassoLars` follows the lasso path, on which features can also
leave the model, down to the penalty `alpha` of the objective
\\\frac{1}{2n}\|\|y - Xw\|\|^2 + \alpha\|\|w\|\|\_1\\.

## Construction

`Lars$new(fit_intercept = TRUE, n_nonzero_coefs = 500, eps = .Machine$double.eps, fit_path = TRUE, jitter = NULL, random_state = NULL)`

`LassoLars$new(alpha = 1, fit_intercept = TRUE, max_iter = 500, eps = .Machine$double.eps, fit_path = TRUE, positive = FALSE, jitter = NULL, random_state = NULL)`

- `jitter`: upper bound of uniform noise added to `y` before fitting,
  drawn with R's generator under `random_state`, so the noise differs
  from scikit-learn's.

- `positive`: restrict coefficients to be non-negative.

scikit-learn's `precompute`, `copy_X` and `verbose` are not needed: the
Gram matrix is always used, which gives the same path.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`. Both accept a matrix of responses, fitting one path per
column.

## Fitted attributes

`coef_`, `intercept_`, `alphas_` (the path's alphas, or only the last
one when `fit_path = FALSE`), `active_` (active features as column
numbers counted from 1; scikit-learn counts from 0), `coef_path_`
(features by steps), `n_iter_`, `n_features_in_` and
`feature_names_in_`. With several responses, `alphas_`, `active_` and
`coef_path_` are lists with one entry per response. `active_` and
`coef_path_` are only kept when `fit_path = TRUE`. For a single response
`coef_` is a named vector, also with `fit_path = FALSE`, where
scikit-learn keeps a one-row matrix.

## Examples

``` r
Lars$new(n_nonzero_coefs = 3)$fit(mtcars[-1], mtcars$mpg)$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#>  0.00000000 -0.03205588 -0.01800095  0.00000000  0.00000000  0.00000000 
#>          vs          am        gear        carb 
#>  0.00000000  0.00000000  0.00000000 -0.24028564 
LassoLars$new(alpha = 0.1)$fit(mtcars[-1], mtcars$mpg)$active_
#> [1]  3 10  5  1  8  9  6  4  2
```
