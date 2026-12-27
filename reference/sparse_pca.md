# Sparse principal component analysis

Principal components with sparse loadings, following
`sklearn.decomposition.SparsePCA` and `MiniBatchSparsePCA`: dictionary
learning on the transposed, centred data, so that the sparse codes
become the loadings, each scaled to unit length. Scores come from ridge
regression on the loadings.

## Details

`SparsePCA` starts from an SVD (or from `U_init` and `V_init`, used only
together) and matches scikit-learn. `MiniBatchSparsePCA` is
deterministic with `shuffle = FALSE` when its randomised SVD start is
exact (when the number of features is at most `n_components + 10`);
otherwise it uses R's generator and agrees statistically.

## Construction

`SparsePCA$new(n_components = NULL, alpha = 1, ridge_alpha = 0.01, max_iter = 1000, tol = 1e-8, method = "lars", U_init = NULL, V_init = NULL, random_state = NULL)`

`MiniBatchSparsePCA$new(n_components = NULL, alpha = 1, ridge_alpha = 0.01, max_iter = 1000, batch_size = 3, shuffle = TRUE, method = "lars", random_state = NULL, tol = 1e-3, max_no_improvement = 10)`

- `alpha`: the L1 penalty on the loadings.

- `ridge_alpha`: the ridge penalty used by `$transform()`.

- `method`: `"lars"` or `"cd"`.

- `U_init` (samples by components), `V_init` (components by features):
  starting scores and loadings.

## Methods

`$fit(X)`, `$transform(X)`, `$fit_transform(X)`,
`$inverse_transform(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`components_`, `n_components_`, `mean_`, `n_iter_`, `error_`
(`SparsePCA`), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
spca <- SparsePCA$new(n_components = 2, alpha = 2)$fit(scale(mtcars))
round(spca$components_, 2)
#>        mpg  cyl disp   hp  drat   wt  qsec    vs    am  gear carb
#> SPC1 -0.20 0.33 0.17 0.51  0.00 0.00 -0.44 -0.46  0.00  0.00  0.4
#> SPC2 -0.31 0.22 0.35 0.00 -0.44 0.46  0.00  0.00 -0.43 -0.39  0.0
```
