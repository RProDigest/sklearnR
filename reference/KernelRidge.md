# Kernel ridge regression

Ridge regression in a kernel feature space, following
`sklearn.kernel_ridge.KernelRidge`. The dual coefficients solve \\(K +
\alpha I)a = y\\. There is no intercept, as in scikit-learn.

## Construction

`KernelRidge$new(alpha = 1, kernel = "linear", gamma = NULL, degree = 3, coef0 = 1)`

- `kernel`: `"linear"`, `"poly"`, `"rbf"`, `"laplacian"`, `"sigmoid"`,
  `"cosine"` or a function of two matrices returning their kernel
  matrix.

- `gamma`: kernel scale; by default one over the number of features.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`dual_coef_`, `X_fit_`, `n_features_in_` and `feature_names_in_`.

## Examples

``` r
m <- KernelRidge$new(kernel = "rbf", alpha = 0.1)$fit(scale(mtcars[-1]), mtcars$mpg)
m$score(scale(mtcars[-1]), mtcars$mpg)
#> [1] 0.9467194
```
