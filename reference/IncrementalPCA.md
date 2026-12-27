# Incremental principal component analysis

Principal component analysis fitted one mini-batch at a time, following
`sklearn.decomposition.IncrementalPCA`: each batch updates the running
mean and variance (Chan, Golub and LeVeque) and an SVD of the previous
components stacked on the centred batch. The result is deterministic and
matches scikit-learn, including the signs of the components.

## Construction

`IncrementalPCA$new(n_components = NULL, whiten = FALSE, batch_size = NULL)`

- `n_components`: components to keep; `NULL` keeps the smaller of the
  batch size and the number of features.

- `whiten`: scale the scores to unit variance.

- `batch_size`: rows per batch in `$fit()`; `NULL` means five times the
  number of features.

## Methods

`$fit(X)`, `$partial_fit(X)` (one more batch; the first call starts a
new model), `$transform(X)`, `$fit_transform(X)`,
`$inverse_transform(X)`, `$get_covariance()`, `$get_precision()`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`components_`, `explained_variance_`, `explained_variance_ratio_`,
`singular_values_`, `mean_`, `var_`, `noise_variance_`, `n_components_`,
`n_samples_seen_`, `batch_size_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
ipca <- IncrementalPCA$new(n_components = 2, batch_size = 50)$fit(iris[1:4])
ipca$explained_variance_ratio_
#> [1] 0.92390534 0.05293663
ipca$partial_fit(iris[1:20, 1:4])$n_samples_seen_
#> [1] 170
```
