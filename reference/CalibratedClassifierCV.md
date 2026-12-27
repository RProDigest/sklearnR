# Probability calibration

Calibrates a classifier's scores by cross-validation, following
`sklearn.calibration.CalibratedClassifierCV` with `ensemble = TRUE`: in
each fold a copy is fitted on the training part and a calibrator on the
held-out part, and predictions average over folds. `method = "sigmoid"`
fits Platt's logistic curve (with his smoothed targets) and `"isotonic"`
a monotone step function, per class; probabilities are then normalised.
The model's probabilities are used when it has them (as logits for the
sigmoid, as scikit-learn 1.10 does), otherwise its decision values.

## Construction

`CalibratedClassifierCV$new(estimator = NULL, method = "sigmoid", cv = 5)`

`estimator = NULL` means
[LinearSVC](https://rprodigest.github.io/sklearnR/reference/svm.md).

## Methods

`$fit(X, y)`, `$predict(X)`, `$predict_proba(X)`, `$score(X, y)`,
`$set_params(...)` and `$clone()`.

## Fitted attributes

`calibrated_classifiers_`, `classes_`, `n_features_in_` and
`feature_names_in_`.

## Examples

``` r
cal <- CalibratedClassifierCV$new(GaussianNB$new(), cv = 3)
head(cal$fit(iris[1:4], iris$Species)$predict_proba(iris[1:4]))
#>         setosa  versicolor   virginica
#> [1,] 0.9973990 0.001406407 0.001194544
#> [2,] 0.9973990 0.001406407 0.001194544
#> [3,] 0.9973990 0.001406407 0.001194544
#> [4,] 0.9973990 0.001406407 0.001194544
#> [5,] 0.9973990 0.001406407 0.001194544
#> [6,] 0.9961378 0.002648951 0.001213298
```
