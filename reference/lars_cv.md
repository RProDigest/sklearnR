# Cross-validated least angle regression

`Lars` and `LassoLars` with the stopping point chosen by
cross-validation, following `sklearn.linear_model.LarsCV` and
`LassoLarsCV`. A path is fitted on each training fold; the held-out
squared error is interpolated onto the union of all folds' alphas (at
most `max_n_alphas` of them), and the alpha with the smallest mean error
is used to refit on all rows.

## Construction

`LarsCV$new(fit_intercept = TRUE, max_iter = 500, cv = NULL, max_n_alphas = 1000, eps = .Machine$double.eps)`

`LassoLarsCV$new(fit_intercept = TRUE, max_iter = 500, cv = NULL, max_n_alphas = 1000, eps = .Machine$double.eps, positive = FALSE)`

- `cv`: `NULL` for 5 unshuffled folds
  ([KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md))
  as in scikit-learn, a number of folds, or a splitter.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`alpha_`, `cv_alphas_`, `mse_path_` (alphas by folds), and those of
[Lars](https://rprodigest.github.io/sklearnR/reference/lars.md) for the
refitted model: `coef_`, `intercept_`, `alphas_`, `active_`,
`coef_path_`, `n_iter_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
LassoLarsCV$new()$fit(mtcars[-1], mtcars$mpg)$alpha_
#> [1] 0.2607311
```
