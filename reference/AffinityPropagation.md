# Affinity propagation

Clustering by passing responsibility and availability messages between
rows, following `sklearn.cluster.AffinityPropagation`. Similarities are
negative squared Euclidean distances and the default preference is their
median. scikit-learn adds tiny random noise to the similarities to break
ties; here the noise comes from R's generator, which changes nothing
unless rows tie exactly.

## Construction

`AffinityPropagation$new(damping = 0.5, max_iter = 200, convergence_iter = 15, preference = NULL, random_state = NULL)`

## Methods

`$fit(X)`, `$fit_predict(X)`, `$predict(X)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`cluster_centers_indices_` (1-based rows), `cluster_centers_`,
`labels_`, `affinity_matrix_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
ap <- AffinityPropagation$new(random_state = 0)$fit(scale(mtcars))
ap$labels_
#>  [1] 0 0 3 1 2 1 2 1 1 1 1 2 2 2 2 2 2 3 3 3 1 2 2 2 2 3 0 3 4 0 4 3
```
