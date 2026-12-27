# Density-based clustering with DBSCAN

DBSCAN as in `sklearn.cluster.DBSCAN`: core rows have at least
`min_samples` rows (themselves included) within `eps`, clusters grow
from core rows in row order, and rows reached by no cluster are noise
(-1). The labels are the same as scikit-learn's.

## Construction

`DBSCAN$new(eps = 0.5, min_samples = 5, metric = "euclidean", p = NULL)`

## Methods

`$fit(X)`, `$fit_predict(X)`, `$set_params(...)` and `$clone()`.

## Fitted attributes

`labels_`, `core_sample_indices_` (1-based rows), `components_` (the
core rows), `n_features_in_` and `feature_names_in_`.

## Examples

``` r
db <- DBSCAN$new(eps = 0.5, min_samples = 5)$fit(iris[1:4])
table(db$labels_)
#> 
#> -1  0  1 
#> 17 49 84 
```
