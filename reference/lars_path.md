# Least angle regression path

Computes the least angle regression (`method = "lar"`) or lasso
(`method = "lasso"`) path with the LARS algorithm, following
`sklearn.linear_model.lars_path()` step for step. For the lasso the
objective is \\\frac{1}{2n}\|\|y - Xw\|\|^2 + \alpha\|\|w\|\|\_1\\. No
intercept is fitted: centre `X` and `y` first if you want one.

## Usage

``` r
lars_path(
  X,
  y,
  Xy = NULL,
  Gram = NULL,
  max_iter = 500,
  alpha_min = 0,
  method = "lar",
  eps = .Machine$double.eps,
  return_path = TRUE,
  return_n_iter = FALSE,
  positive = FALSE
)
```

## Arguments

- X:

  Numeric matrix of features.

- y:

  Numeric response.

- Xy:

  Optional precomputed `crossprod(X, y)`.

- Gram:

  Optional precomputed `crossprod(X)`. `NULL`, `"auto"`, `TRUE` or
  `FALSE` compute it from `X`; the result is the same either way.

- max_iter:

  Maximum number of steps.

- alpha_min:

  Smallest value of alpha to reach; the path is interpolated to stop
  there exactly.

- method:

  `"lar"` or `"lasso"`.

- eps:

  Floor for the Cholesky pivots.

- return_path:

  Return the whole path (`TRUE`) or only its last point.

- return_n_iter:

  Also return the number of steps.

- positive:

  Restrict coefficients to be non-negative (lasso only).

## Value

A list with `alphas` (the largest absolute correlation divided by the
number of rows, at each step), `active` (active columns at the end of
the path, as column numbers counted from 1; scikit-learn counts from 0),
`coefs` (one column per step, or a vector when `return_path = FALSE`)
and, if asked for, `n_iter`. With `return_path = FALSE`, `alphas` is the
final alpha alone.

## Examples

``` r
X <- scale(as.matrix(mtcars[-1]), scale = FALSE)
path <- lars_path(X, mtcars$mpg - mean(mtcars$mpg), method = "lasso")
path$alphas
#>  [1] 613.31291992  75.30035720   0.89126150   0.68478985   0.55771595
#>  [6]   0.30246385   0.25922798   0.14975580   0.13722425   0.13616750
#> [11]   0.13220391   0.02083883   0.00000000
```
