# Nearest-neighbour models

Classification and regression from nearby training rows, following
`sklearn.neighbors`. Distances are computed by brute force, which suits
the moderate data sizes R users usually fit in memory. Ties in distance
are broken by training row order.

## Details

- `KNeighborsClassifier` and `KNeighborsRegressor` use the `n_neighbors`
  closest rows.

- `RadiusNeighborsClassifier` and `RadiusNeighborsRegressor` use every
  row within `radius`. A classifier row with no neighbours is an error
  unless `outlier_label` is given; a regressor returns `NaN` for it.

- `NearestCentroid` assigns each row to the class with the closest mean.

- `NearestNeighbors` only finds neighbours, through `$kneighbors()` and
  `$radius_neighbors()`.

## Construction

`KNeighborsClassifier$new(n_neighbors = 5, weights = "uniform", p = 2, metric = "minkowski")`

`KNeighborsRegressor$new(n_neighbors = 5, weights = "uniform", p = 2, metric = "minkowski")`

`RadiusNeighborsClassifier$new(radius = 1, weights = "uniform", p = 2, metric = "minkowski", outlier_label = NULL)`

`RadiusNeighborsRegressor$new(radius = 1, weights = "uniform", p = 2, metric = "minkowski")`

`NearestCentroid$new(metric = "euclidean")`

`NearestNeighbors$new(n_neighbors = 5, radius = 1, p = 2, metric = "minkowski")`

- `weights`: `"uniform"`, `"distance"` (inverse distance; rows at
  distance zero take all the weight) or a function of a distance matrix.

- `metric`: `"minkowski"` (with power `p`), `"euclidean"`,
  `"manhattan"`, `"chebyshev"`, `"cosine"` or `"sqeuclidean"`.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()`; `$predict_proba(X)` for the neighbour classifiers and, with
the Euclidean metric, `NearestCentroid`, which then also has
`$decision_function(X)`. These two scale each feature by its spread
within the classes and `$predict(X)` does not, as in scikit-learn, so
they can favour different classes;
`$kneighbors(X = NULL, n_neighbors = NULL)` (a list of `distances` and
1-based `indices`; with no `X` each training row's own neighbours,
excluding itself) for the k-neighbour models and `NearestNeighbors`,
which also has `$radius_neighbors(X = NULL, radius = NULL)`.

## Fitted attributes

`n_samples_fit_`, `classes_` (classifiers), `centroids_` and
`within_class_std_dev_` (`NearestCentroid`), `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
knn <- KNeighborsClassifier$new(n_neighbors = 3)$fit(iris[1:4], iris$Species)
knn$predict(iris[c(1, 51, 101), 1:4])
#> [1] "setosa"     "versicolor" "virginica" 
knn$kneighbors(iris[1, 1:4], 2)
#> $distances
#>      [,1] [,2]
#> [1,]    0  0.1
#> 
#> $indices
#>   [,1] [,2]
#> 1    1   18
#> 
```
