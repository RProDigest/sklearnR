# Bagging

Bootstrap aggregation of any estimator, following
`sklearn.ensemble.BaggingClassifier` and `BaggingRegressor`. Each copy
is fitted on a resample of the rows. The classifier averages the copies'
probabilities when they have `$predict_proba()` and their votes
otherwise. Results agree with scikit-learn statistically.

## Construction

`BaggingClassifier$new(estimator = NULL, n_estimators = 10, max_samples = 1, bootstrap = TRUE, random_state = NULL)`

`BaggingRegressor$new(...)` with the same arguments. `estimator = NULL`
means a decision tree.

- `max_samples`: rows drawn for each copy, as a fraction of the rows in
  (0, 1\] or a whole number from 2 up.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()` and, for the classifier, `$predict_proba(X)` and, when the
copies have it, `$decision_function(X)` (the average of theirs).

## Fitted attributes

`estimators_`, `estimators_samples_`, `n_features_in_`,
`feature_names_in_` and, for the classifier, `classes_`.

## Examples

``` r
bag <- BaggingRegressor$new(random_state = 3)$fit(mtcars[-1], mtcars$mpg)
bag$score(mtcars[-1], mtcars$mpg)
#> [1] 0.9574174
```
