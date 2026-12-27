# Extremely randomised trees

Ensembles of extra trees, following
`sklearn.ensemble.ExtraTreesClassifier` and `ExtraTreesRegressor`: each
tree sees every row (no bootstrap) and splits at random thresholds. They
agree with scikit-learn statistically.

## Construction

`ExtraTreesClassifier$new(n_estimators = 100, criterion = "gini", max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1, max_features = "sqrt", bootstrap = FALSE, random_state = NULL)`

`ExtraTreesRegressor$new(n_estimators = 100, criterion = "squared_error", max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1, max_features = 1, bootstrap = FALSE, random_state = NULL)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()` and, for the classifier, `$predict_proba(X)`.

## Fitted attributes

`estimators_`, `feature_importances_`, `n_features_in_`,
`feature_names_in_` and, for the classifier, `classes_`.

## Examples

``` r
m <- ExtraTreesClassifier$new(n_estimators = 50, random_state = 1)
m$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#> [1] 1
```
