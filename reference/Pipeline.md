# Chain transformers and a final model

Fits each transformer on the output of the previous one, then fits the
final model. Prediction applies the fitted transformers without
refitting them, so nothing learned from held-out rows leaks into the
model.

## Construction

`Pipeline$new(steps)`

`steps` is a list of estimators, optionally named, that ends with a
classifier or regressor. The objects you pass in are cloned, never
modified.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$clone()` and, when the
last step is a classifier, `$predict_proba(X)`.

## Fitted attributes

`steps_` (the fitted steps, with any names you gave) and, for
classifiers, `classes_`.

## Examples

``` r
model <- Pipeline$new(list(
  scale = StandardScaler$new(),
  pca = PCA$new(n_components = 2),
  classify = LogisticRegression$new()
))
model$fit(iris[, 1:4], iris$Species)
model$score(iris[, 1:4], iris$Species)
#> [1] 0.9333333
model$steps_$pca$explained_variance_ratio_
#> [1] 0.7296245 0.2285076
```
