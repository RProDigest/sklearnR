# AdaBoost

The SAMME boosting algorithm of `sklearn.ensemble.AdaBoostClassifier`,
on decision trees (stumps by default). Rows are reweighted after each
round, and trees are grown on the weighted rows, so the ensemble matches
scikit-learn's whenever the trees do.

## Construction

`AdaBoostClassifier$new(estimator = NULL, n_estimators = 50, learning_rate = 1, random_state = NULL)`

`estimator` is `NULL` (a tree of depth 1) or a
[DecisionTreeClassifier](https://rprodigest.github.io/sklearnR/reference/decision_tree.md).

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`,
`$decision_function(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`estimators_`, `estimator_weights_`, `estimator_errors_`,
`feature_importances_`, `classes_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
ada <- AdaBoostClassifier$new(n_estimators = 20)$fit(iris[1:4], iris$Species)
ada$score(iris[1:4], iris$Species)
#> [1] 0.98
```
