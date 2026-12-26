# Score a model by cross-validation

Fits a fresh clone of the estimator on each training fold and scores it
on the matching held-out fold, as
`sklearn.model_selection.cross_val_score()` does.

## Usage

``` r
cross_val_score(estimator, X, y, cv = 5)
```

## Arguments

- estimator:

  A classifier, regressor or
  [Pipeline](https://rprodigest.github.io/sklearnR/reference/Pipeline.md).
  It is not modified.

- X:

  Numeric matrix or data frame of features.

- y:

  Target vector with one value per row.

- cv:

  Number of folds, or a splitter such as
  `KFold$new(5, shuffle = TRUE, random_state = 42)`.

## Value

A numeric vector with one score per fold: accuracy for classifiers, R
squared for regressors.

## Details

A whole-number `cv` uses unshuffled
[StratifiedKFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
for classifiers and unshuffled
[KFold](https://rprodigest.github.io/sklearnR/reference/splitters.md)
for regressors. If your rows are sorted, pass a splitter with
`shuffle = TRUE` instead.

## Examples

``` r
cross_val_score(LogisticRegression$new(), iris[, 1:4], iris$Species)
#> [1] 0.9666667 1.0000000 0.9333333 0.9666667 1.0000000

cv <- KFold$new(4, shuffle = TRUE, random_state = 7)
cross_val_score(LinearRegression$new(), mtcars[c("wt", "hp")], mtcars$mpg,
                cv = cv)
#> [1] 0.1471895 0.7708885 0.7289526 0.8457141
```
