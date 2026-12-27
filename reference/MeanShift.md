# Mean shift clustering

Mean shift with a flat kernel, following `sklearn.cluster.MeanShift`:
every row starts a climb to the mean of its neighbours within
`bandwidth`, centres closer than `bandwidth` to a denser one are merged,
and rows join the nearest centre. With `bandwidth = NULL` it is
estimated as `sklearn.cluster.estimate_bandwidth()` does, from the 30%
quantile of neighbour distances.

## Construction

`MeanShift$new(bandwidth = NULL, cluster_all = TRUE, max_iter = 300)`

## Methods

`$fit(X)`, `$fit_predict(X)`, `$predict(X)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`cluster_centers_`, `labels_`, `bandwidth_`, `n_iter_`, `n_features_in_`
and `feature_names_in_`.

## Examples

``` r
ms <- MeanShift$new()$fit(iris[1:4])
table(ms$labels_, iris$Species)
#>    
#>     setosa versicolor virginica
#>   0      0         49        50
#>   1     50          1         0
```
