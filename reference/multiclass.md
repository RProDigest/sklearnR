# Multiclass and multi-output strategies

Build multiclass or multi-output models from simpler ones, following
`sklearn.multiclass` and `sklearn.multioutput`.

## Details

- `OneVsRestClassifier` fits one binary model per class against all
  others. Probabilities are the positive-class probabilities normalised
  to sum to 1; prediction picks the largest decision value or
  probability.

- `OneVsOneClassifier` fits one model per pair of classes and predicts
  by votes, with ties broken by summed confidences as in scikit-learn.

- `MultiOutputRegressor` and `MultiOutputClassifier` fit one model per
  column of a target matrix or data frame.

## Construction

`OneVsRestClassifier$new(estimator)`,
`OneVsOneClassifier$new(estimator)`,
`MultiOutputRegressor$new(estimator)`,
`MultiOutputClassifier$new(estimator)`

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)`,
`$clone()`; `$decision_function(X)` for the one-versus models, and
`$predict_proba(X)` for `OneVsRestClassifier` (when its model has one)
and `MultiOutputClassifier` (a list, one matrix per output).

## Fitted attributes

`estimators_`, `n_features_in_`, `feature_names_in_` and, for the
one-versus models, `classes_`.

## Examples

``` r
ovr <- OneVsRestClassifier$new(LogisticRegression$new())
ovr$fit(iris[1:4], iris$Species)$score(iris[1:4], iris$Species)
#> [1] 0.9533333
multi <- MultiOutputRegressor$new(Ridge$new())
multi$fit(mtcars[c("wt", "hp")], as.matrix(mtcars[c("mpg", "qsec")]))
```
