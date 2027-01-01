# Logistic regression

Binary and multinomial logistic regression with an L2 penalty, following
`sklearn.linear_model.LogisticRegression`. The penalty is on by default
and never applies to the intercept, so scale features to a common range
first.

## Details

The model minimises the same objective as scikit-learn, by Newton's
method. The optimum is found to a tighter tolerance than scikit-learn's
default solver uses, so expect small differences from a default Python
fit; they vanish as `tol` is reduced in Python.

## Construction

`LogisticRegression$new(C = 1, fit_intercept = TRUE, max_iter = 100, tol = 1e-8)`

- `C`: inverse penalty strength. Smaller values shrink more; `Inf`
  removes the penalty.

- `fit_intercept`: whether to estimate an intercept.

- `max_iter`: maximum number of Newton steps.

- `tol`: stop when no gradient entry exceeds this.

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`,
`$decision_function(X)` (the linear scores: a vector for two classes,
otherwise one column per class), `$score(X, y)` (accuracy),
`$set_params(...)` and `$clone()`.

## Fitted attributes

`coef_` (one row for two classes, otherwise one row per class),
`intercept_`, `classes_`, `n_iter_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
model <- LogisticRegression$new(C = 1)$fit(iris[, 1:4], iris$Species)
model$coef_
#>            Sepal.Length Sepal.Width Petal.Length Petal.Width
#> setosa       -0.4235099   0.9673506   -2.5171524  -1.0793366
#> versicolor    0.5344615  -0.3215879   -0.2063921  -0.9442985
#> virginica    -0.1109516  -0.6457627    2.7235444   2.0236351
model$score(iris[, 1:4], iris$Species)
#> [1] 0.9733333
```
