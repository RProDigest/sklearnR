# Orthogonal matching pursuit with built-in cross-validation

Chooses the number of non-zero coefficients of
[OrthogonalMatchingPursuit](https://rprodigest.github.io/sklearnR/reference/OrthogonalMatchingPursuit.md)
by cross-validation, following
`sklearn.linear_model.OrthogonalMatchingPursuitCV`. On each fold the
greedy path is run for up to `max_iter` steps; the number of steps with
the smallest mean squared test error over the folds (paths cut to the
shortest fold's) is refitted on all the rows.

## Construction

`OrthogonalMatchingPursuitCV$new(fit_intercept = TRUE, max_iter = NULL, cv = NULL)`

- `max_iter`: the longest path; `NULL` for 10% of the features, at least
  5 and at most all of them.

- `cv`: `NULL` for five unshuffled folds
  ([KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)),
  a number of folds or a splitter.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`n_nonzero_coefs_`, `coef_`, `intercept_`, `n_iter_`, `n_features_in_`
and `feature_names_in_`.

## Examples

``` r
m <- OrthogonalMatchingPursuitCV$new()$fit(mtcars[-1], mtcars$mpg)
m$n_nonzero_coefs_
#> [1] 1
m$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#>  0.00000000 -0.04121512  0.00000000  0.00000000  0.00000000  0.00000000 
#>          vs          am        gear        carb 
#>  0.00000000  0.00000000  0.00000000  0.00000000 
```
