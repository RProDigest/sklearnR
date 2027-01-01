# Chain transformers and a final model

Fits each transformer on the output of the previous one, then fits the
final model. Prediction applies the fitted transformers without
refitting them, so nothing learned from held-out rows leaks into the
model.

## Construction

`Pipeline$new(steps)`

`steps` is a list of estimators that ends with a classifier or
regressor, or a list of transformers only, which makes the pipeline a
transformer with `$transform(X)` and `$fit_transform(X, y = NULL)` (for
example to impute and then encode inside a
[ColumnTransformer](https://rprodigest.github.io/sklearnR/reference/ColumnTransformer.md)).
Steps without a name are called after their class in lower case, for
example `standardscaler`. The objects you pass in are cloned, never
modified.

## Methods

`$fit(X, y)`, `$clone()` and, when the last step has them,
`$predict(X)`, `$score(X, y)`, `$predict_proba(X)`,
`$predict_log_proba(X)`, `$decision_function(X)`, `$score_samples(X)`,
`$transform(X)`, `$fit_transform(X, y)` and `$fit_predict(X, y)`. When
every step can be undone there is `$inverse_transform(X)`.

`$get_feature_names_out()` follows the feature names through the steps.
It is an error if a step, such as a final classifier, has no output
names.

`$set_params(...)` changes settings for the next fit. Join a step and
its parameter with two underscores, as in
`$set_params(pca__n_components = 3)`, or replace a whole step by name.

## Fitted attributes

`steps_` (the fitted steps, by name) and, for classifiers, `classes_`.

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
