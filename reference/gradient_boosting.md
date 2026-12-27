# Gradient boosting

Gradient-boosted regression trees, following
`sklearn.ensemble.GradientBoostingRegressor` (squared error) and
`GradientBoostingClassifier` (log loss, one tree per class and stage for
more than two classes). Each stage fits a tree to the negative gradient
and, for classification, replaces the leaf values by a Newton step, as
scikit-learn does. With `subsample = 1` the only randomness is the order
in which features are examined, so results match scikit-learn whenever
no two splits tie exactly.

## Construction

`GradientBoostingRegressor$new(learning_rate = 0.1, n_estimators = 100, subsample = 1, criterion = "friedman_mse", min_samples_split = 2, min_samples_leaf = 1, max_depth = 3, max_features = NULL, random_state = NULL)`

`GradientBoostingClassifier$new(...)` with the same arguments.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()`; the classifier also has `$predict_proba(X)` and
`$decision_function(X)`.

## Fitted attributes

`estimators_` (a list of stages, each a list of trees), `init_`,
`feature_importances_`, `train_score_`, `n_estimators_`,
`n_features_in_`, `feature_names_in_` and, for the classifier,
`classes_`.

## Examples

``` r
gb <- GradientBoostingRegressor$new(n_estimators = 50)$fit(mtcars[-1], mtcars$mpg)
gb$score(mtcars[-1], mtcars$mpg)
#> [1] 0.9982129
```
