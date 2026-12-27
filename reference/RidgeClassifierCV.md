# Ridge classification with built-in cross-validation

Chooses the penalty of
[RidgeClassifier](https://rprodigest.github.io/sklearnR/reference/ridge.md),
following `sklearn.linear_model.RidgeClassifierCV`. By default
(`cv = NULL`) every alpha is scored by efficient leave-one-out
cross-validation: the mean squared leave-one-out error of the regression
on targets of -1 and 1, over all rows and target columns, worked out in
closed form from one singular value decomposition. With `cv` set, each
alpha is scored by the mean accuracy (or `scoring`) of
[RidgeClassifier](https://rprodigest.github.io/sklearnR/reference/ridge.md)
over the folds, as scikit-learn's grid search does. The best alpha is
the first with the best score; the model is then refitted on all the
rows.

## Construction

`RidgeClassifierCV$new(alphas = c(0.1, 1, 10), fit_intercept = TRUE, scoring = NULL, cv = NULL)`

- `alphas`: the penalties to try, positive for leave-one-out and
  non-negative with `cv`.

- `scoring`: only with `cv`; `NULL` for accuracy, or any scoring that
  [`cross_val_score()`](https://rprodigest.github.io/sklearnR/reference/cross_val_score.md)
  accepts. Leave-one-out scoring by another metric, class weights and
  `store_cv_results` are not supported.

- `cv`: `NULL` for leave-one-out, a number of folds
  ([StratifiedKFold](https://rprodigest.github.io/sklearnR/reference/splitters.md))
  or a splitter.

## Methods

`$fit(X, y)`, `$predict(X)`, `$decision_function(X)`, `$score(X, y)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`alpha_`, `best_score_` (the negative mean squared leave-one-out error,
or the mean fold score with `cv`), `coef_` (one row for two classes,
otherwise one per class), `intercept_`, `classes_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
m <- RidgeClassifierCV$new(alphas = 10^(-2:2))$fit(iris[1:4], iris$Species)
m$alpha_
#> [1] 1
m$score(iris[1:4], iris$Species)
#> [1] 0.8533333
```
