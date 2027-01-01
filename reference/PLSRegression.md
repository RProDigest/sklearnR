# Partial least squares regression

PLS regression by the NIPALS algorithm of
`sklearn.cross_decomposition.PLSRegression`, including its sign
convention and its scaling of features and responses to unit variance.

## Construction

`PLSRegression$new(n_components = 2, scale = TRUE, max_iter = 500, tol = 1e-6)`

## Methods

`$fit(X, y)` (`y` a vector or a matrix of responses), `$predict(X)`,
`$transform(X, Y = NULL)` (the X scores or, with `Y`, a list of
`x_scores` and `y_scores`), `$fit_transform(X, Y)` (that list),
`$score(X, y)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_` (responses by features), `intercept_`, `x_weights_`,
`y_weights_`, `x_loadings_`, `y_loadings_`, `x_scores_`, `y_scores_`,
`x_rotations_`, `y_rotations_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
pls <- PLSRegression$new(n_components = 2)$fit(mtcars[-1], mtcars$mpg)
pls$score(mtcars[-1], mtcars$mpg)
#> [1] 0.853944
```
