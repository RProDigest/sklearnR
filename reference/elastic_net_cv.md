# Lasso and elastic net with built-in cross-validation

Chooses the penalty of
[Lasso](https://rprodigest.github.io/sklearnR/reference/elastic_net.md)
or
[ElasticNet](https://rprodigest.github.io/sklearnR/reference/elastic_net.md)
by cross-validation along a path of alphas, following
`sklearn.linear_model.LassoCV` and `ElasticNetCV`. For each fold the
models are fitted by coordinate descent from the largest alpha down,
each starting from the previous solution; the alpha (and, for
`ElasticNetCV`, the `l1_ratio`) with the smallest mean test error over
the folds is then refitted on all the rows.

## Details

With `alphas` a whole number, the grid is built as scikit-learn builds
it: from the smallest alpha that sets every coefficient to zero,
\\\max_j \|x_j^\top (y - \bar y)\| / (n \rho)\\, down to `eps` times
that, evenly spaced on a log scale. Results match scikit-learn once both
stop at the optimum, so use a small `tol` in both when comparing; at the
default `tol` the two solvers may stop at slightly different points.
Sample weights, `positive = TRUE` and `selection = "random"` are not
supported.

## Construction

`LassoCV$new(eps = 1e-3, alphas = 100, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4, cv = NULL)`

`ElasticNetCV$new(l1_ratio = 0.5, eps = 1e-3, alphas = 100, fit_intercept = TRUE, max_iter = 1000, tol = 1e-4, cv = NULL)`

- `alphas`: a whole number gives the size of the automatic grid;
  otherwise the alphas to try, in any order (they are sorted from
  largest down).

- `eps`: ratio of the smallest to the largest alpha of the automatic
  grid.

- `l1_ratio`: one value, or several to choose from, between 0 and 1. An
  automatic grid needs values above 0.

- `cv`: `NULL` for five unshuffled folds
  ([KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)),
  a number of folds or a splitter.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`alpha_`, `alphas_` (the grid, largest first; one row per `l1_ratio`
when an automatic grid is built for several), `mse_path_` (mean squared
test error, alphas by folds; an array of l1 ratios by alphas by folds
when there are several), `coef_`, `intercept_`, `dual_gap_`, `n_iter_`
(of the final fit), `n_features_in_`, `feature_names_in_` and, for
`ElasticNetCV`, `l1_ratio_`.

## Examples

``` r
m <- LassoCV$new(alphas = 20)$fit(scale(mtcars[-1]), mtcars$mpg)
m$alpha_
#> [1] 0.5718604
m$coef_
#>         cyl        disp          hp        drat          wt        qsec 
#> -1.56792311  0.00000000 -0.94384715  0.00000000 -2.68107623  0.00000000 
#>          vs          am        gear        carb 
#>  0.00000000  0.12253438  0.00000000 -0.05670964 
```
