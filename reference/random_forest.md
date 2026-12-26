# Random forests

Random forest classifier and regressor with the defaults of
`sklearn.ensemble`. Trees are grown by the 'randomForest' package until
leaves are pure. The regressor considers every feature at each split and
the classifier considers the square root of the number of features.

## Details

Forests agree with scikit-learn statistically, not tree by tree, because
the two libraries draw bootstrap samples and split candidates
differently. `predict_proba()` returns the share of trees voting for
each class.

## Construction

`RandomForestClassifier$new(n_estimators = 100, random_state = NULL, max_features = "sqrt")`

`RandomForestRegressor$new(n_estimators = 100, random_state = NULL, max_features = 1.0)`

- `n_estimators`: number of trees.

- `max_features`: features tried at each split. `"sqrt"`, `"log2"`, a
  fraction of the features in (0, 1\], or a whole number from 2 up. R
  does not distinguish `1` from `1.0`, so `1` means all features; write
  `1L` for a single feature.

- `random_state`: optional seed. Your own random stream is left
  untouched.

## Methods

`$fit(X, y)`, `$predict(X)`, `$score(X, y)`, `$set_params(...)` and
`$clone()`. The classifier also has `$predict_proba(X)`.

## Fitted attributes

`forest_` (the underlying 'randomForest' object), `n_features_in_`,
`feature_names_in_` and, for the classifier, `classes_`.

## Examples

``` r
model <- RandomForestClassifier$new(n_estimators = 50, random_state = 42)
model$fit(iris[, 1:4], iris$Species)
head(model$predict_proba(iris[, 1:4]))
#>   setosa versicolor virginica
#> 1      1          0         0
#> 2      1          0         0
#> 3      1          0         0
#> 4      1          0         0
#> 5      1          0         0
#> 6      1          0         0
```
