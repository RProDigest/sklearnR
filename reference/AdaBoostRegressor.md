# AdaBoost regression

The AdaBoost.R2 algorithm of `sklearn.ensemble.AdaBoostRegressor`. Each
round fits a copy of the base regressor to a bootstrap sample drawn with
the current row weights, measures every row's error relative to the
largest (linearly, squared or exponentially), weights the copy by
\\\log(1 / \beta)\\ with \\\beta = \bar{L} / (1 - \bar{L})\\, and
shrinks the weights of the rows it predicts well. Predictions are the
weighted median of the copies' predictions. Stopping rules (a perfect
copy, or an average loss of 0.5 or more) are scikit-learn's.

## Details

The bootstrap samples come from R's random numbers, so results agree
with scikit-learn's statistically rather than draw for draw.

## Construction

`AdaBoostRegressor$new(estimator = NULL, n_estimators = 50, learning_rate = 1, loss = "linear", random_state = NULL)`

- `estimator`: any regressor of this package; `NULL` means
  `DecisionTreeRegressor$new(max_depth = 3)`, as in scikit-learn. Copies
  that take a `random_state` get one drawn from `random_state`.

- `loss`: `"linear"`, `"square"` or `"exponential"`.

## Methods

`$fit(X, y)`, `$predict(X)`, `$staged_predict(X)` (a list with the
predictions after each round), `$score(X, y)`, `$set_params(...)` and
`$clone()`.

## Fitted attributes

`estimators_`, `estimator_weights_` and `estimator_errors_` (one value
per requested round; rounds not run keep weight 0 and error 1, as in
scikit-learn), `feature_importances_` (when the copies have them),
`n_features_in_` and `feature_names_in_`.

## Examples

``` r
ada <- AdaBoostRegressor$new(n_estimators = 20, random_state = 0)
ada$fit(mtcars[-1], mtcars$mpg)$score(mtcars[-1], mtcars$mpg)
#> [1] 0.9820964
```
