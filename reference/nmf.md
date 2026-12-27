# Non-negative matrix factorisation

Factorise non-negative data as \\X \approx WH\\ with non-negative `W`
(the transformed data) and `H` (`components_`), following
`sklearn.decomposition.NMF` and `MiniBatchNMF`. `NMF` minimises the
Frobenius loss by coordinate descent (`"cd"`) or a beta-divergence by
multiplicative updates (`"mu"`); `MiniBatchNMF` runs multiplicative
updates on mini-batches. Both take scikit-learn's elementwise L1 and L2
penalties, scaled by the data dimensions.

## Details

The `"nndsvd"` and `"nndsvda"` starts (`"nndsvda"` is the default when
`n_components` is at most the smaller dimension) come from an SVD and
the fits match scikit-learn whenever that SVD is exact, which is when
the smaller dimension is at most `n_components + 10`. `MiniBatchNMF`
does not shuffle, so the same holds for it. `"random"` and `"nndsvdar"`
starts, and `shuffle = TRUE`, draw from R's generator.

## Construction

`NMF$new(n_components = "auto", init = NULL, solver = "cd", beta_loss = "frobenius", tol = 1e-4, max_iter = 200, random_state = NULL, alpha_W = 0, alpha_H = "same", l1_ratio = 0, shuffle = FALSE)`

`MiniBatchNMF$new(n_components = "auto", init = NULL, batch_size = 1024, beta_loss = "frobenius", tol = 1e-4, max_no_improvement = 10, max_iter = 200, alpha_W = 0, alpha_H = "same", l1_ratio = 0, forget_factor = 0.7, fresh_restarts = FALSE, fresh_restarts_max_iter = 30, transform_max_iter = NULL, random_state = NULL)`

- `n_components`: `"auto"` (from `H` with a custom start, otherwise the
  number of features), `NULL` (the number of features) or a whole
  number.

- `init`: `NULL`, `"nndsvd"`, `"nndsvda"`, `"nndsvdar"`, `"random"` or
  `"custom"` (give `W` and `H` to `$fit()`).

- `beta_loss`: `"frobenius"`, `"kullback-leibler"`, `"itakura-saito"` or
  a number (only `"frobenius"` with `solver = "cd"`).

- `alpha_W`, `alpha_H`, `l1_ratio`: penalty strengths and their L1
  share; `alpha_H = "same"` uses `alpha_W`.

- `shuffle`: visit the coordinates in random order (`"cd"`).

- `forget_factor`, `fresh_restarts`, `max_no_improvement`: the
  mini-batch schedule, as in scikit-learn.

## Methods

`$fit(X, W = NULL, H = NULL)`, `$fit_transform(X, W = NULL, H = NULL)`
(returns `W`), `$transform(X)` (solves for `W` with `components_`
fixed), `$inverse_transform(W)`, `$set_params(...)`, `$clone()` and, for
`MiniBatchNMF`, `$partial_fit(X, W = NULL, H = NULL)`.

## Fitted attributes

`components_`, `n_components_`, `reconstruction_err_`, `n_iter_`,
`n_steps_` (`MiniBatchNMF`), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
nmf <- NMF$new(n_components = 2, init = "nndsvda", max_iter = 500)
W <- nmf$fit_transform(iris[1:4])
nmf$reconstruction_err_
#> [1] 3.942844
round(nmf$components_, 2)
#>      Sepal.Length Sepal.Width Petal.Length Petal.Width
#> NMF1        11.06        7.97         2.22        0.07
#> NMF2         5.00        2.01         4.59        1.65
```
